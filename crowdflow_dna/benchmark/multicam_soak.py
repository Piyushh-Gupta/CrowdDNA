"""Reproducible M9.9E Multi-Camera Benchmark, Timed Soak, and Failure-Probe Harness.

Targets the real CrowdDNA FastAPI HTTP and WebSocket stack over loopback
(``http://127.0.0.1:<port>``) with isolated sandbox state, MediaMTX loopback RTSP
relay, and FFmpeg RTSP publishing.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import websockets
from websockets.exceptions import WebSocketException

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SANDBOX_DIR = REPO_ROOT / "data" / "m99e" / "sandbox"
MEDIAMTX_BIN = REPO_ROOT / "data" / "m8" / "integration" / "rtsp" / "mediamtx.exe"
RTSP_SOURCE_CLIP = REPO_ROOT / "data" / "raw" / "mot20" / "mot20_01_sample_60f.mp4"

REPLAY_PETS2009 = "pets2009/pets09_s2l1_real_sample.mp4"
REPLAY_MOT20_01 = "mot20/mot20_01_sample_60f.mp4"
REPLAY_MOT20_05 = "m8_replays/mot20_05_native_sample.mp4"
RTSP_SOURCE_ID = "rtsp_mot01"
RTSP_RELAY_SOURCE_ID = "rtsp_mot01_relay"

DRIFT_METRIC_KEYS = ("tree_rss_mib", "process_rss_mib", "vram_allocated_mib")


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile over a pre-sorted non-empty sequence."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (q / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def summarize_series(values: Sequence[float | int | None]) -> dict[str, float | int | None]:
    """Summarize a numeric series into count, min, mean, p50, p95, and max.

    Non-finite and ``None`` entries are filtered out. Empty results return
    ``count=0`` with ``None`` statistics rather than fabricating zeros.
    """
    cleaned: list[float] = []
    for raw in values:
        if raw is None:
            continue
        val = float(raw)
        if math.isfinite(val):
            cleaned.append(val)
    if not cleaned:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "max": None,
        }
    cleaned.sort()
    return {
        "count": len(cleaned),
        "min": round(cleaned[0], 3),
        "mean": round(sum(cleaned) / len(cleaned), 3),
        "p50": round(_percentile(cleaned, 50.0), 3),
        "p95": round(_percentile(cleaned, 95.0), 3),
        "max": round(cleaned[-1], 3),
    }


def compute_drift(
    samples: Sequence[Mapping[str, Any]],
    warmup_s: float = 120.0,
) -> dict[str, Any]:
    """Compute deterministic post-warmup RSS and VRAM drift across soak samples.

    Compares the first and median post-warmup values against the final value
    for ``tree_rss_mib``, ``process_rss_mib``, and ``vram_allocated_mib``. If no
    samples reach ``warmup_s``, falls back cleanly to all available samples with
    ``used_warmup_fallback=True``.
    """
    post_warmup = [
        sample for sample in samples if float(sample.get("elapsed_s", 0.0)) >= warmup_s
    ]
    warmup_applied = len(post_warmup) > 0
    effective_window = post_warmup if warmup_applied else list(samples)

    metrics: dict[str, dict[str, float | int | None]] = {}
    for key in DRIFT_METRIC_KEYS:
        series: list[float] = []
        for sample in effective_window:
            raw = sample.get(key)
            if raw is None:
                continue
            val = float(raw)
            if math.isfinite(val):
                series.append(val)
        if not series:
            metrics[key] = {
                "count": 0,
                "first": None,
                "median": None,
                "last": None,
                "delta_first_to_last": None,
                "delta_median_to_last": None,
            }
            continue
        first = round(series[0], 3)
        median = round(statistics.median(series), 3)
        last = round(series[-1], 3)
        metrics[key] = {
            "count": len(series),
            "first": first,
            "median": median,
            "last": last,
            "delta_first_to_last": round(last - first, 3),
            "delta_median_to_last": round(last - median, 3),
        }

    return {
        "warmup_s": float(warmup_s),
        "warmup_applied": warmup_applied,
        "used_warmup_fallback": (not warmup_applied) and len(samples) > 0,
        "sample_count": len(samples),
        "post_warmup_sample_count": len(effective_window),
        "metrics": metrics,
    }


def process_tree_stats(root_pid: int | None) -> dict[str, Any]:
    """Measure process RSS, recursive tree RSS, and FFmpeg child count via psutil.

    Returns ``None`` telemetry fields cleanly when ``psutil`` is unavailable or
    the target process does not exist.
    """
    empty: dict[str, Any] = {
        "root_pid": root_pid,
        "process_rss_mib": None,
        "tree_rss_mib": None,
        "child_count": None,
        "ffmpeg_child_count": None,
    }
    if root_pid is None or root_pid <= 0:
        return empty
    try:
        import psutil
    except ImportError:
        return empty

    try:
        proc = psutil.Process(root_pid)
        proc_rss = proc.memory_info().rss
        children = proc.children(recursive=True)
    except (psutil.Error, OSError):
        return empty

    tree_rss = proc_rss
    ffmpeg_count = 0
    alive_children = 0
    for child in children:
        try:
            name = (child.name() or "").lower()
            mem = child.memory_info().rss
        except (psutil.Error, OSError):
            continue
        alive_children += 1
        tree_rss += mem
        if "ffmpeg" in name:
            ffmpeg_count += 1

    mib = 1024.0 * 1024.0
    return {
        "root_pid": root_pid,
        "process_rss_mib": round(proc_rss / mib, 2),
        "tree_rss_mib": round(tree_rss / mib, 2),
        "child_count": alive_children,
        "ffmpeg_child_count": ffmpeg_count,
    }


def _parse_optional_float(token: str) -> float | None:
    cleaned = token.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"}:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return round(value, 2) if math.isfinite(value) else None


def query_nvidia_smi(timeout_s: float = 3.0) -> dict[str, float | None]:
    """Query GPU memory used (MiB) and utilization (%) from ``nvidia-smi``.

    Returns ``None`` fields without raising if ``nvidia-smi`` is absent, times
    out, or exits with a non-zero status.
    """
    empty: dict[str, float | None] = {
        "nvidia_smi_memory_used_mib": None,
        "nvidia_smi_gpu_util_pct": None,
    }
    binary = shutil.which("nvidia-smi")
    if not binary:
        return empty
    try:
        proc = subprocess.run(
            [
                binary,
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return empty

    if proc.returncode != 0 or not proc.stdout:
        return empty

    first_line = proc.stdout.strip().splitlines()[0]
    parts = first_line.split(",")
    if len(parts) < 2:
        return empty
    return {
        "nvidia_smi_memory_used_mib": _parse_optional_float(parts[0]),
        "nvidia_smi_gpu_util_pct": _parse_optional_float(parts[1]),
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_tcp(host: str, port: int, *, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            try:
                sock.connect((host, port))
                return
            except OSError:
                time.sleep(0.1)
    raise TimeoutError(f"TCP endpoint {host}:{port} did not become reachable within {timeout_s}s.")


def _stop_process(proc: subprocess.Popen[Any] | None, *, timeout_s: float = 6.0) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _ws_header_kwarg(headers: list[tuple[str, str]]) -> dict[str, Any]:
    params = inspect.signature(websockets.connect).parameters
    if "additional_headers" in params:
        return {"additional_headers": headers}
    return {"extra_headers": headers}


def _bootstrap_qa_admin(
    python_exe: str,
    env: Mapping[str, str],
    username: str,
    password: str,
) -> None:
    script = (
        "import os; from pathlib import Path; "
        "from crowdflow_dna.api.security import SecurityStore; "
        "store = SecurityStore(Path(os.environ['CROWDDNA_SECURITY_DB'])); "
        "store.create_user(os.environ['_QA_USER'], 'admin', os.environ['_QA_PASS'], bootstrap=True)"
    )
    run_env = dict(env)
    run_env["_QA_USER"] = username
    run_env["_QA_PASS"] = password
    proc = subprocess.run(
        [python_exe, "-c", script],
        cwd=str(REPO_ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to bootstrap QA admin account: {proc.stderr.strip()}")


@dataclass
class _RtspRig:
    """Manages an isolated MediaMTX server and FFmpeg RTSP publisher."""

    port: int
    sandbox_dir: Path
    mediamtx_proc: subprocess.Popen[Any] | None = None
    ffmpeg_proc: subprocess.Popen[Any] | None = None
    _log_files: list[Any] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"rtsp://127.0.0.1:{self.port}/crowd"

    def start(self) -> None:
        if not MEDIAMTX_BIN.is_file():
            raise FileNotFoundError(f"MediaMTX binary not found at {MEDIAMTX_BIN}")
        if not RTSP_SOURCE_CLIP.is_file():
            raise FileNotFoundError(f"RTSP sample clip not found at {RTSP_SOURCE_CLIP}")

        rtsp_dir = self.sandbox_dir / "rtsp"
        shutil.rmtree(rtsp_dir, ignore_errors=True)
        rtsp_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = rtsp_dir / "mediamtx.yml"
        cfg_path.write_text(
            "\n".join(
                [
                    "logLevel: warn",
                    "rtsp: true",
                    "rtspTransports: [tcp]",
                    f"rtspAddress: 127.0.0.1:{self.port}",
                    "rtmp: false",
                    "hls: false",
                    "webrtc: false",
                    "srt: false",
                    "moq: false",
                    "paths:",
                    "  crowd:",
                    "    source: publisher",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        mtx_log = (rtsp_dir / "mediamtx.log").open("w", encoding="utf-8")
        self._log_files.append(mtx_log)
        self.mediamtx_proc = subprocess.Popen(
            [str(MEDIAMTX_BIN), str(cfg_path)],
            cwd=str(rtsp_dir),
            stdout=mtx_log,
            stderr=subprocess.STDOUT,
        )
        _wait_tcp("127.0.0.1", self.port, timeout_s=15.0)
        self.start_publisher()

    def start_publisher(self) -> None:
        self.stop_publisher()
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise FileNotFoundError("ffmpeg executable was not found on PATH.")
        rtsp_dir = self.sandbox_dir / "rtsp"
        pub_log = (rtsp_dir / "ffmpeg_publisher.log").open("a", encoding="utf-8")
        self._log_files.append(pub_log)
        self.ffmpeg_proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-re",
                "-stream_loop",
                "-1",
                "-i",
                str(RTSP_SOURCE_CLIP),
                "-an",
                "-c:v",
                "copy",
                "-f",
                "rtsp",
                "-rtsp_transport",
                "tcp",
                self.url,
            ],
            cwd=str(REPO_ROOT),
            stdout=pub_log,
            stderr=subprocess.STDOUT,
        )
        time.sleep(1.2)
        if self.ffmpeg_proc.poll() is not None:
            raise RuntimeError(f"FFmpeg RTSP publisher exited early with code {self.ffmpeg_proc.returncode}.")

    def kill_publisher(self) -> None:
        if self.ffmpeg_proc is not None:
            if self.ffmpeg_proc.poll() is None:
                self.ffmpeg_proc.kill()
                self.ffmpeg_proc.wait(timeout=5.0)
            self.ffmpeg_proc = None

    def stop_publisher(self) -> None:
        _stop_process(self.ffmpeg_proc, timeout_s=5.0)
        self.ffmpeg_proc = None

    def close(self) -> None:
        self.stop_publisher()
        _stop_process(self.mediamtx_proc, timeout_s=5.0)
        self.mediamtx_proc = None
        for handle in self._log_files:
            try:
                handle.close()
            except OSError:
                pass
        self._log_files.clear()


@dataclass
class _ServerRig:
    """Manages an isolated CrowdDNA FastAPI uvicorn process + authenticated HTTP client."""

    sandbox_dir: Path
    python_exe: str
    max_live_sessions: int
    rtsp_url: str
    rtsp_relay_url: str | None = None
    http_port: int = field(default_factory=_free_port)
    proc: subprocess.Popen[Any] | None = None
    client: httpx.AsyncClient | None = None
    csrf_token: str = ""
    session_cookie: str = ""
    _log_handle: Any = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.http_port}"

    @property
    def ws_base_url(self) -> str:
        return f"ws://127.0.0.1:{self.http_port}"

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    def _spawn_server(self, env: Mapping[str, str], username: str, password: str) -> None:
        _bootstrap_qa_admin(self.python_exe, env, username, password)
        log_path = self.sandbox_dir / "logs" / "uvicorn.log"
        self._log_handle = log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                self.python_exe,
                "-m",
                "uvicorn",
                "crowdflow_dna.api.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.http_port),
                "--log-level",
                "warning",
            ],
            cwd=str(REPO_ROOT),
            env=dict(env),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
        )

    async def start(self) -> None:
        if self.sandbox_dir.exists():
            shutil.rmtree(self.sandbox_dir, ignore_errors=True)
        (self.sandbox_dir / "security").mkdir(parents=True, exist_ok=True)
        (self.sandbox_dir / "recordings").mkdir(parents=True, exist_ok=True)
        (self.sandbox_dir / "jobs").mkdir(parents=True, exist_ok=True)
        (self.sandbox_dir / "logs").mkdir(parents=True, exist_ok=True)

        username = "qa_admin"
        password = secrets.token_urlsafe(24)

        env = dict(os.environ)
        env.update(
            {
                "CROWDDNA_SECURITY_DB": str((self.sandbox_dir / "security" / "state.sqlite3").resolve()),
                "CROWDDNA_LIVE_RECORDING_ROOT": str((self.sandbox_dir / "recordings").resolve()),
                "CROWDDNA_JOBS_DIR": str((self.sandbox_dir / "jobs").resolve()),
                "CROWDDNA_SERVE_STATIC": "1",
                "CROWDDNA_LIVE_NETWORKS": "127.0.0.1/32",
                "CROWDDNA_LIVE_REPLAY_ROOT": str((REPO_ROOT / "data" / "raw").resolve()),
                "CROWDDNA_MAX_LIVE_SESSIONS": str(self.max_live_sessions),
                "CROWDDNA_TRUSTED_HOSTS": "127.0.0.1,localhost",
                "CROWDDNA_LIVE_SOURCES": json.dumps(
                    {
                        RTSP_SOURCE_ID: {
                            "kind": "rtsp",
                            "input": self.rtsp_url,
                            "width": 1920,
                            "height": 1080,
                            "fps": 25,
                        },
                        **(
                            {
                                RTSP_RELAY_SOURCE_ID: {
                                    "kind": "rtsp",
                                    "input": self.rtsp_relay_url,
                                    "width": 1920,
                                    "height": 1080,
                                    "fps": 25,
                                }
                            }
                            if self.rtsp_relay_url
                            else {}
                        ),
                    }
                ),
            }
        )
        await asyncio.to_thread(self._spawn_server, env, username, password)
        assert self.proc is not None

        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=15.0)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Uvicorn server exited prematurely (code {self.proc.returncode}).")
            try:
                resp = await self.client.get("/health/live")
                if resp.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
        else:
            raise TimeoutError("CrowdDNA FastAPI server did not become healthy within 30s.")

        login_resp = await self.client.post(
            "/api/auth/login",
            json={"username": username, "password": password},
        )
        if login_resp.status_code != 200:
            raise RuntimeError(f"QA admin login failed: {login_resp.status_code} {login_resp.text}")
        self.csrf_token = str(login_resp.json()["csrf"])
        cookie_val = self.client.cookies.get("crowddna_session")
        if not cookie_val:
            raise RuntimeError("Session cookie crowddna_session missing after login.")
        self.session_cookie = cookie_val

    def _headers(self) -> dict[str, str]:
        return {"X-CrowdDNA-CSRF": self.csrf_token}

    def ws_headers(self) -> list[tuple[str, str]]:
        return [("Cookie", f"crowddna_session={self.session_cookie}")]

    async def create_camera(
        self,
        *,
        display_name: str,
        source_id: str,
        replay_loop: bool = True,
        recording: bool = False,
        stale_after_s: float = 1.0,
        timeout_s: float = 8.0,
        retries: int = 3,
        interval: int = 3,
    ) -> dict[str, Any]:
        assert self.client is not None
        payload = {
            "display_name": display_name,
            "source_id": source_id,
            "location": "M9.9E QA Harness",
            "tags": ["m99e", "benchmark"],
            "enabled": True,
            "config": {
                "counting_mode": "discrete_tracking",
                "sampling": "fixed",
                "interval": interval,
                "stale_after_s": stale_after_s,
                "gap_reset_s": 2.0,
                "timeout_s": timeout_s,
                "retries": retries,
                "replay_loop": replay_loop,
                "recording": recording,
                "record_seconds": 600 if recording else 60,
            },
        }
        res = await self.client.post("/api/cameras", json=payload, headers=self._headers())
        res.raise_for_status()
        return res.json()

    async def start_camera(self, camera_id: str) -> httpx.Response:
        assert self.client is not None
        return await self.client.post(f"/api/cameras/{camera_id}/start", headers=self._headers())

    async def stop_camera(self, camera_id: str) -> dict[str, Any] | None:
        assert self.client is not None
        res = await self.client.post(f"/api/cameras/{camera_id}/stop", headers=self._headers())
        if res.status_code == 409:
            return None
        res.raise_for_status()
        return res.json()

    async def delete_camera(self, camera_id: str) -> None:
        assert self.client is not None
        res = await self.client.delete(f"/api/cameras/{camera_id}", headers=self._headers())
        if res.status_code not in (204, 404, 409):
            res.raise_for_status()

    async def get_camera(self, camera_id: str) -> dict[str, Any]:
        assert self.client is not None
        res = await self.client.get(f"/api/cameras/{camera_id}")
        res.raise_for_status()
        return res.json()

    async def get_cameras(self) -> dict[str, Any]:
        assert self.client is not None
        res = await self.client.get("/api/cameras")
        res.raise_for_status()
        return res.json()

    async def get_session(self, session_id: str) -> dict[str, Any]:
        assert self.client is not None
        res = await self.client.get(f"/api/live/sessions/{session_id}")
        res.raise_for_status()
        return res.json()

    async def get_diagnostics(self) -> dict[str, Any]:
        assert self.client is not None
        res = await self.client.get("/api/live/diagnostics")
        res.raise_for_status()
        return res.json()

    async def get_coverage(self, camera_ids: Sequence[str] | None = None) -> dict[str, Any]:
        assert self.client is not None
        params: dict[str, Any] = {}
        if camera_ids:
            params["camera_ids"] = ",".join(camera_ids)
        res = await self.client.get("/api/cross-camera/coverage", params=params)
        res.raise_for_status()
        return res.json()

    async def wait_admission_zero(self, *, timeout_s: float = 15.0) -> int:
        deadline = time.monotonic() + timeout_s
        last_active = -1
        while time.monotonic() < deadline:
            diag = await self.get_diagnostics()
            last_active = int(diag["admission"]["active_live_sessions"])
            if last_active == 0:
                return 0
            await asyncio.sleep(0.25)
        return last_active

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        _stop_process(self.proc, timeout_s=8.0)
        self.proc = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None


class _PausableTcpRelay:
    """Loopback TCP relay that can pause server-to-client forwarding to induce real stream stalls."""

    def __init__(self, target_host: str, target_port: int) -> None:
        self.target_host = target_host
        self.target_port = target_port
        self.port = _free_port()
        self.paused = False
        self._server: asyncio.AbstractServer | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._writers: set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        return f"rtsp://127.0.0.1:{self.port}/crowd"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", self.port)

    async def _pump(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        respect_pause: bool,
    ) -> None:
        try:
            while True:
                chunk = await reader.read(8192)
                if not chunk:
                    break
                while respect_pause and self.paused:
                    await asyncio.sleep(0.05)
                writer.write(chunk)
                await writer.drain()
        except (asyncio.CancelledError, OSError):
            pass

    async def _handle_client(self, c_reader: asyncio.StreamReader, c_writer: asyncio.StreamWriter) -> None:
        self._writers.add(c_writer)
        u_writer: asyncio.StreamWriter | None = None
        try:
            u_reader, u_writer = await asyncio.open_connection(self.target_host, self.target_port)
            self._writers.add(u_writer)
            t1 = asyncio.create_task(self._pump(c_reader, u_writer, respect_pause=False))
            t2 = asyncio.create_task(self._pump(u_reader, c_writer, respect_pause=True))
            self._tasks.update((t1, t2))
            await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for t in (t1, t2):
                t.cancel()
        except OSError:
            pass
        finally:
            for w in (c_writer, u_writer):
                if w is not None:
                    self._writers.discard(w)
                    w.close()

    async def close(self) -> None:
        self.paused = False
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        for w in list(self._writers):
            w.close()
        self._writers.clear()


@asynccontextmanager
async def _managed_stack(
    *,
    sandbox_dir: Path,
    python_exe: str,
    max_live_sessions: int,
    with_relay: bool = False,
    keep_sandbox: bool = False,
) -> AsyncIterator[tuple[_RtspRig, _ServerRig] | tuple[_RtspRig, _ServerRig, _PausableTcpRelay]]:
    rtsp_port = _free_port()
    rtsp_rig = _RtspRig(port=rtsp_port, sandbox_dir=sandbox_dir)
    relay = _PausableTcpRelay("127.0.0.1", rtsp_port) if with_relay else None
    server_rig = _ServerRig(
        sandbox_dir=sandbox_dir / "server",
        python_exe=python_exe,
        max_live_sessions=max_live_sessions,
        rtsp_url=rtsp_rig.url,
        rtsp_relay_url=relay.url if relay is not None else None,
    )
    try:
        rtsp_rig.start()
        if relay is not None:
            await relay.start()
        await server_rig.start()
        if relay is not None:
            yield rtsp_rig, server_rig, relay
        else:
            yield rtsp_rig, server_rig
    finally:
        await server_rig.close()
        if relay is not None:
            await relay.close()
        rtsp_rig.close()
        if not keep_sandbox and sandbox_dir.exists():
            shutil.rmtree(sandbox_dir, ignore_errors=True)


@dataclass
class _WsStreamStats:
    """Collects per-stream WebSocket telemetry during warmup and measured windows."""

    camera_id: str
    session_id: str
    source_id: str
    started_at_mono: float
    measured_after_mono: float
    first_result_latency_s: float | None = None
    snapshots_total: int = 0
    heartbeats_total: int = 0
    disconnects: int = 0
    last_message_mono: float | None = None
    last_fresh: bool | None = None
    clean_closed: bool = False
    errors: list[str] = field(default_factory=list)
    e2e_latency_ms: list[float] = field(default_factory=list)
    inference_ms: list[float] = field(default_factory=list)
    scheduler_wait_ms: list[float] = field(default_factory=list)
    analyzed_fps: list[float] = field(default_factory=list)
    receipt_fps: list[float] = field(default_factory=list)


async def _consume_ws(
    server: _ServerRig,
    stats: _WsStreamStats,
    stop_event: asyncio.Event,
) -> None:
    ws_url = f"{server.ws_base_url}/api/live/sessions/{stats.session_id}/ws"
    connect_kwargs = _ws_header_kwarg(server.ws_headers())
    while not stop_event.is_set():
        try:
            async with websockets.connect(ws_url, open_timeout=10.0, **connect_kwargs) as socket_conn:
                while not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(socket_conn.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    now_mono = time.monotonic()
                    stats.last_message_mono = now_mono
                    packet = json.loads(raw)
                    pkt_type = packet.get("type")
                    if pkt_type == "snapshot":
                        stats.snapshots_total += 1
                        obs = packet.get("observation")
                        metrics = packet.get("metrics") or {}
                        if obs is not None and stats.first_result_latency_s is None:
                            stats.first_result_latency_s = round(
                                now_mono - stats.started_at_mono, 3
                            )
                        if obs is not None:
                            stats.last_fresh = bool(obs.get("fresh"))
                        if now_mono >= stats.measured_after_mono:
                            if obs is not None and obs.get("latency_ms") is not None:
                                stats.e2e_latency_ms.append(float(obs["latency_ms"]))
                            if metrics.get("inference_ms") is not None:
                                stats.inference_ms.append(float(metrics["inference_ms"]))
                            if metrics.get("scheduler_wait_ms") is not None:
                                stats.scheduler_wait_ms.append(float(metrics["scheduler_wait_ms"]))
                            if metrics.get("analyzed_fps") is not None:
                                stats.analyzed_fps.append(float(metrics["analyzed_fps"]))
                            if metrics.get("receipt_fps") is not None:
                                stats.receipt_fps.append(float(metrics["receipt_fps"]))
                    elif pkt_type == "heartbeat":
                        stats.heartbeats_total += 1
                        if "fresh" in packet:
                            stats.last_fresh = bool(packet["fresh"])
                stats.clean_closed = True
                return
        except asyncio.CancelledError:
            stats.clean_closed = True
            raise
        except (WebSocketException, OSError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            if stop_event.is_set():
                stats.clean_closed = True
                return
            stats.disconnects += 1
            stats.errors.append(f"{type(exc).__name__}: {exc}")
            await asyncio.sleep(0.4)


async def _warm_pipeline(server: _ServerRig) -> None:
    """Trigger one quick warm-up cycle so benchmark first-result latencies reflect warm models."""
    cam = await server.create_camera(
        display_name="Warmup Cam",
        source_id=REPLAY_PETS2009,
        replay_loop=True,
        recording=False,
    )
    cam_id = cam["id"]
    try:
        resp = await server.start_camera(cam_id)
        resp.raise_for_status()
        started = resp.json()
        session_id = started["diagnostics"]["active_session_id"] or started["last_session_id"]
        if not session_id:
            raise RuntimeError(f"Live session id missing after warmup camera start: {started}")
        stop_event = asyncio.Event()
        stats = _WsStreamStats(
            camera_id=cam_id,
            session_id=session_id,
            source_id=REPLAY_PETS2009,
            started_at_mono=time.monotonic(),
            measured_after_mono=time.monotonic() + 999.0,
        )
        task = asyncio.create_task(_consume_ws(server, stats, stop_event))
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline and stats.first_result_latency_s is None:
            await asyncio.sleep(0.2)
        stop_event.set()
        await asyncio.gather(task, return_exceptions=True)
    finally:
        await server.stop_camera(cam_id)
        await server.wait_admission_zero(timeout_s=10.0)
        await server.delete_camera(cam_id)


async def _execute_benchmark_run(
    server: _ServerRig,
    *,
    run_id: str,
    sources: list[str],
    warmup_s: float,
    duration_s: float,
    sample_interval_s: float,
    recording: bool,
) -> dict[str, Any]:
    created_cams: list[dict[str, Any]] = []
    ws_stats: dict[str, _WsStreamStats] = {}
    ws_tasks: list[asyncio.Task[Any]] = []
    stop_event = asyncio.Event()
    host_samples: list[dict[str, Any]] = []

    try:
        for idx, src in enumerate(sources):
            cam = await server.create_camera(
                display_name=f"{run_id}-cam-{idx + 1}",
                source_id=src,
                replay_loop=True,
                recording=recording,
            )
            created_cams.append(cam)

        run_start_mono = time.monotonic()
        measured_after_mono = run_start_mono + warmup_s
        run_end_mono = measured_after_mono + duration_s

        for cam in created_cams:
            cam_id = cam["id"]
            start_mono = time.monotonic()
            resp = await server.start_camera(cam_id)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Failed to start {cam['source_id']} in {run_id}: {resp.status_code} {resp.text}"
                )
            started = resp.json()
            sid = started["diagnostics"]["active_session_id"] or started["last_session_id"]
            if not sid:
                raise RuntimeError(f"Camera {cam_id} started without session ID.")
            st = _WsStreamStats(
                camera_id=cam_id,
                session_id=sid,
                source_id=cam["source_id"],
                started_at_mono=start_mono,
                measured_after_mono=measured_after_mono,
            )
            ws_stats[cam_id] = st
            ws_tasks.append(asyncio.create_task(_consume_ws(server, st, stop_event)))

        cam_ids = [c["id"] for c in created_cams]
        while time.monotonic() < run_end_mono:
            now_mono = time.monotonic()
            diag = await server.get_diagnostics()
            await server.get_coverage(cam_ids)
            if now_mono >= measured_after_mono:
                res_info = diag.get("resources") or {}
                tree = process_tree_stats(server.pid)
                smi = query_nvidia_smi()
                host_samples.append(
                    {
                        "elapsed_s": round(now_mono - run_start_mono, 2),
                        "tree_rss_mib": tree["tree_rss_mib"],
                        "process_rss_mib": tree["process_rss_mib"] or res_info.get("process_rss_mib"),
                        "cuda_allocated_mib": res_info.get("vram_allocated_mib"),
                        "cuda_reserved_mib": res_info.get("vram_reserved_mib"),
                        "nvidia_smi_memory_used_mib": smi["nvidia_smi_memory_used_mib"],
                        "nvidia_smi_gpu_util_pct": smi["nvidia_smi_gpu_util_pct"],
                    }
                )
            sleep_for = min(sample_interval_s, max(0.05, run_end_mono - time.monotonic()))
            await asyncio.sleep(sleep_for)

        stop_event.set()
        await asyncio.gather(*ws_tasks, return_exceptions=True)

        coverage_payload = await server.get_coverage(cam_ids)
        coverage_by_cam = {
            item["camera_id"]: item for item in coverage_payload.get("cameras", [])
        }
        diag_end = await server.get_diagnostics()
        sessions_by_id = {row["id"]: row for row in diag_end.get("sessions", [])}
    finally:
        stop_event.set()
        for task in ws_tasks:
            if not task.done():
                task.cancel()
        if ws_tasks:
            await asyncio.gather(*ws_tasks, return_exceptions=True)
        for cam in created_cams:
            await server.stop_camera(cam["id"])
        remaining_active = await server.wait_admission_zero(timeout_s=12.0)

    tree_after = process_tree_stats(server.pid)
    for cam in created_cams:
        await server.delete_camera(cam["id"])

    per_camera_out: list[dict[str, Any]] = []
    for cam in created_cams:
        cid = cam["id"]
        st = ws_stats[cid]
        cov = coverage_by_cam.get(cid, {})
        diag_sess = sessions_by_id.get(st.session_id, {})
        per_camera_out.append(
            {
                "camera_id": cid,
                "source_id": st.source_id,
                "session_id": st.session_id,
                "first_result_latency_s": st.first_result_latency_s,
                "ws_snapshots": st.snapshots_total,
                "ws_heartbeats": st.heartbeats_total,
                "ws_disconnects": st.disconnects,
                "e2e_latency_ms": summarize_series(st.e2e_latency_ms),
                "inference_ms": summarize_series(st.inference_ms),
                "scheduler_wait_ms": summarize_series(st.scheduler_wait_ms),
                "analyzed_fps": summarize_series(st.analyzed_fps),
                "receipt_fps": summarize_series(st.receipt_fps),
                "counters": {
                    "captured_frames": cov.get("captured_frames", diag_sess.get("captured_frames")),
                    "analyzed_frames": cov.get("analyzed_frames", diag_sess.get("analyzed_frames")),
                    "dropped_frames": cov.get("dropped_frames", diag_sess.get("dropped_frames")),
                    "overwritten_before_analysis": cov.get(
                        "overwritten_before_analysis",
                        diag_sess.get("overwritten_before_analysis"),
                    ),
                    "expired_before_analysis": cov.get(
                        "expired_before_analysis",
                        diag_sess.get("expired_before_analysis"),
                    ),
                },
                "coverage": {
                    "availability_pct": cov.get("availability_pct"),
                    "freshness_pct": cov.get("freshness_pct"),
                    "freshness_basis": cov.get("freshness_basis"),
                    "observation_gaps": cov.get("observation_gaps"),
                    "reconnect_events": cov.get("reconnect_events"),
                },
            }
        )

    return {
        "run_id": run_id,
        "sources": sources,
        "warmup_s": warmup_s,
        "duration_s": duration_s,
        "cameras": per_camera_out,
        "host_telemetry": {
            "tree_rss_mib": summarize_series([s["tree_rss_mib"] for s in host_samples]),
            "process_rss_mib": summarize_series([s["process_rss_mib"] for s in host_samples]),
            "cuda_allocated_mib": summarize_series([s["cuda_allocated_mib"] for s in host_samples]),
            "cuda_reserved_mib": summarize_series([s["cuda_reserved_mib"] for s in host_samples]),
            "nvidia_smi_memory_used_mib": summarize_series(
                [s["nvidia_smi_memory_used_mib"] for s in host_samples]
            ),
            "nvidia_smi_gpu_util_pct": summarize_series(
                [s["nvidia_smi_gpu_util_pct"] for s in host_samples]
            ),
        },
        "post_stop": {
            "remaining_active_slots": remaining_active,
            "orphan_ffmpeg_processes": tree_after["ffmpeg_child_count"],
        },
    }


async def run_benchmark_suite(
    *,
    output_path: Path,
    duration_s: float = 35.0,
    warmup_s: float = 10.0,
    sample_interval_s: float = 1.5,
    recording: bool = False,
    python_exe: str = sys.executable,
    sandbox_dir: Path = DEFAULT_SANDBOX_DIR,
) -> dict[str, Any]:
    """Run Single-stream (cap=1) and Dual-stream (cap=2) live benchmarks and save JSON."""
    single_cases = [
        ("single_pets2009", [REPLAY_PETS2009]),
        ("single_mot20_01", [REPLAY_MOT20_01]),
        ("single_rtsp_mot01", [RTSP_SOURCE_ID]),
    ]
    dual_cases = [
        ("pair_a_pets2009_mot20_01", [REPLAY_PETS2009, REPLAY_MOT20_01]),
        ("pair_b_rtsp_mot01_mot20_01", [RTSP_SOURCE_ID, REPLAY_MOT20_01]),
        ("pair_c_rtsp_mot01_mot20_05", [RTSP_SOURCE_ID, REPLAY_MOT20_05]),
    ]

    single_runs: list[dict[str, Any]] = []
    async with _managed_stack(
        sandbox_dir=sandbox_dir / "bench_single",
        python_exe=python_exe,
        max_live_sessions=1,
    ) as (_, server):
        await _warm_pipeline(server)
        for run_id, srcs in single_cases:
            single_runs.append(
                await _execute_benchmark_run(
                    server,
                    run_id=run_id,
                    sources=srcs,
                    warmup_s=warmup_s,
                    duration_s=duration_s,
                    sample_interval_s=sample_interval_s,
                    recording=recording,
                )
            )

    dual_runs: list[dict[str, Any]] = []
    async with _managed_stack(
        sandbox_dir=sandbox_dir / "bench_dual",
        python_exe=python_exe,
        max_live_sessions=2,
    ) as (_, server):
        await _warm_pipeline(server)
        for run_id, srcs in dual_cases:
            dual_runs.append(
                await _execute_benchmark_run(
                    server,
                    run_id=run_id,
                    sources=srcs,
                    warmup_s=warmup_s,
                    duration_s=duration_s,
                    sample_interval_s=sample_interval_s,
                    recording=recording,
                )
            )

    report: dict[str, Any] = {
        "benchmark": "m99e_multicam_benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_exe": python_exe,
        "warmup_s": warmup_s,
        "duration_s": duration_s,
        "sample_interval_s": sample_interval_s,
        "recording": recording,
        "single_stream": {
            "max_live_sessions": 1,
            "runs": single_runs,
        },
        "dual_stream": {
            "max_live_sessions": 2,
            "runs": dual_runs,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def run_soak(
    *,
    output_path: Path,
    soak_seconds: float = 900.0,
    warmup_seconds: float = 120.0,
    sample_interval_s: float = 15.0,
    recording: bool = False,
    python_exe: str = sys.executable,
    sandbox_dir: Path = DEFAULT_SANDBOX_DIR,
) -> dict[str, Any]:
    """Run a continuous dual-stream soak test and record stability and leak metrics."""
    samples: list[dict[str, Any]] = []
    ws_stats: dict[str, _WsStreamStats] = {}
    ws_tasks: list[asyncio.Task[Any]] = []
    stop_event = asyncio.Event()
    cams: list[dict[str, Any]] = []

    async with _managed_stack(
        sandbox_dir=sandbox_dir / "soak",
        python_exe=python_exe,
        max_live_sessions=2,
    ) as (_, server):
        try:
            for name, src in (("Soak RTSP MOT01", RTSP_SOURCE_ID), ("Soak Replay MOT01", REPLAY_MOT20_01)):
                cams.append(
                    await server.create_camera(
                        display_name=name,
                        source_id=src,
                        replay_loop=True,
                        recording=recording,
                    )
                )

            soak_start_mono = time.monotonic()
            measured_after = soak_start_mono + min(warmup_seconds, soak_seconds)
            soak_end_mono = soak_start_mono + soak_seconds

            for cam in cams:
                cid = cam["id"]
                t0 = time.monotonic()
                resp = await server.start_camera(cid)
                resp.raise_for_status()
                started = resp.json()
                sid = started["diagnostics"]["active_session_id"] or started["last_session_id"]
                if not sid:
                    raise RuntimeError(f"Live session id missing after soak camera start: {started}")
                st = _WsStreamStats(
                    camera_id=cid,
                    session_id=sid,
                    source_id=cam["source_id"],
                    started_at_mono=t0,
                    measured_after_mono=measured_after,
                )
                ws_stats[cid] = st
                ws_tasks.append(asyncio.create_task(_consume_ws(server, st, stop_event)))

            cam_ids = [c["id"] for c in cams]
            liveness_window = max(30.0, sample_interval_s * 2.5)
            while time.monotonic() < soak_end_mono:
                now_mono = time.monotonic()
                elapsed = round(now_mono - soak_start_mono, 2)
                diag = await server.get_diagnostics()
                cam_list = await server.get_cameras()
                cov = await server.get_coverage(cam_ids)

                res_info = diag.get("resources") or {}
                tree = process_tree_stats(server.pid)
                smi = query_nvidia_smi()
                cam_states = {
                    c["source_id"]: c["status"]
                    for c in cam_list.get("cameras", [])
                    if c["id"] in cam_ids
                }
                ws_alive = {
                    st.source_id: (
                        st.last_message_mono is not None
                        and (now_mono - st.last_message_mono) <= liveness_window
                    )
                    for st in ws_stats.values()
                }
                cov_avail = {
                    c["camera_id"]: c.get("availability_pct")
                    for c in cov.get("cameras", [])
                }
                samples.append(
                    {
                        "elapsed_s": elapsed,
                        "tree_rss_mib": tree["tree_rss_mib"],
                        "process_rss_mib": tree["process_rss_mib"] or res_info.get("process_rss_mib"),
                        "vram_allocated_mib": res_info.get("vram_allocated_mib"),
                        "vram_reserved_mib": res_info.get("vram_reserved_mib"),
                        "nvidia_smi_memory_used_mib": smi["nvidia_smi_memory_used_mib"],
                        "nvidia_smi_gpu_util_pct": smi["nvidia_smi_gpu_util_pct"],
                        "active_live_sessions": diag["admission"]["active_live_sessions"],
                        "camera_states": cam_states,
                        "ws_alive": ws_alive,
                        "coverage_availability_pct": cov_avail,
                    }
                )
                sleep_for = min(sample_interval_s, max(0.1, soak_end_mono - time.monotonic()))
                await asyncio.sleep(sleep_for)

            final_coverage = await server.get_coverage(cam_ids)
        finally:
            stop_event.set()
            await asyncio.gather(*ws_tasks, return_exceptions=True)
            for cam in cams:
                await server.stop_camera(cam["id"])
            remaining_active = await server.wait_admission_zero(timeout_s=15.0)
            for cam in cams:
                await server.delete_camera(cam["id"])
            await asyncio.sleep(1.0)
            post_tree = process_tree_stats(server.pid)
            post_diag = await server.get_diagnostics()

        leaked_ws = sum(0 if st.clean_closed else 1 for st in ws_stats.values())
        diag_ws = post_diag.get("active_ws_connections")
        if isinstance(diag_ws, int):
            leaked_ws = max(leaked_ws, diag_ws)

        ws_summary = {
            st.source_id: {
                "camera_id": st.camera_id,
                "session_id": st.session_id,
                "first_result_latency_s": st.first_result_latency_s,
                "snapshots_total": st.snapshots_total,
                "heartbeats_total": st.heartbeats_total,
                "disconnects": st.disconnects,
                "clean_closed": st.clean_closed,
                "e2e_latency_ms": summarize_series(st.e2e_latency_ms),
                "inference_ms": summarize_series(st.inference_ms),
                "analyzed_fps": summarize_series(st.analyzed_fps),
                "errors": st.errors[-10:],
            }
            for st in ws_stats.values()
        }

        final_sample = samples[-1] if samples else None
        all_final_streaming = bool(
            final_sample is not None
            and final_sample["active_live_sessions"] == len(cams)
            and all(state == "streaming" for state in final_sample["camera_states"].values())
            and all(bool(alive) for alive in final_sample["ws_alive"].values())
        )
        drift = compute_drift(samples, warmup_s=warmup_seconds)
        orphan_ffmpeg = post_tree["ffmpeg_child_count"]
        passed = (
            remaining_active == 0
            and leaked_ws == 0
            and (orphan_ffmpeg == 0 or orphan_ffmpeg is None)
            and all(st.snapshots_total > 0 for st in ws_stats.values())
            and all_final_streaming
        )

        report: dict[str, Any] = {
            "benchmark": "m99e_multicam_soak",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_exe": python_exe,
            "soak_seconds": soak_seconds,
            "warmup_seconds": warmup_seconds,
            "sample_interval_s": sample_interval_s,
            "recording": recording,
            "cameras": [{"id": c["id"], "source_id": c["source_id"]} for c in cams],
            "samples": samples,
            "drift": drift,
            "ws_summary": ws_summary,
            "coverage": final_coverage,
            "post_stop": {
                "remaining_active_slots": remaining_active,
                "leaked_ws_connections": leaked_ws,
                "orphan_ffmpeg_processes": orphan_ffmpeg,
            },
            "passed": passed,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def _wait_camera_state(
    server: _ServerRig,
    camera_id: str,
    target_states: set[str],
    *,
    timeout_s: float = 20.0,
    poll_s: float = 0.35,
) -> tuple[bool, list[str]]:
    seen: list[str] = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        view = await server.get_camera(camera_id)
        status = str(view["status"])
        if not seen or seen[-1] != status:
            seen.append(status)
        if status in target_states:
            return True, seen
        await asyncio.sleep(poll_s)
    return False, seen


async def run_failure_probes(
    *,
    output_path: Path,
    python_exe: str = sys.executable,
    sandbox_dir: Path = DEFAULT_SANDBOX_DIR,
) -> dict[str, Any]:
    """Execute live failure-recovery and isolation probes against the real API/WS stack."""
    probes: dict[str, dict[str, Any]] = {}

    async with _managed_stack(
        sandbox_dir=sandbox_dir / "failure_probes",
        python_exe=python_exe,
        max_live_sessions=2,
        with_relay=True,
    ) as stack:
        rtsp_rig, server, relay = stack  # type: ignore[misc]
        # 1. RTSP publisher kill & restart recovery
        cam_rtsp = await server.create_camera(
            display_name="Probe RTSP Recovery",
            source_id=RTSP_SOURCE_ID,
            replay_loop=False,
            timeout_s=2.5,
            retries=6,
            stale_after_s=1.0,
        )
        try:
            start_res = await server.start_camera(cam_rtsp["id"])
            start_res.raise_for_status()
            sess_id = start_res.json()["diagnostics"]["active_session_id"]
            streaming_ok, initial_seen = await _wait_camera_state(
                server, cam_rtsp["id"], {"streaming"}, timeout_s=25.0
            )
            observed_states = list(initial_seen)
            rtsp_rig.kill_publisher()
            reconn_ok, reconn_seen = await _wait_camera_state(
                server, cam_rtsp["id"], {"reconnecting"}, timeout_s=15.0
            )
            observed_states.extend(reconn_seen)
            t_restart = time.monotonic()
            rtsp_rig.start_publisher()
            recov_ok, recov_seen = await _wait_camera_state(
                server, cam_rtsp["id"], {"streaming"}, timeout_s=25.0
            )
            recovery_time_s = round(time.monotonic() - t_restart, 2)
            observed_states.extend(recov_seen)
            sess_snap = await server.get_session(sess_id)
            reconn_events = [
                ev for ev in sess_snap.get("events", []) if ev.get("state") == "reconnecting"
            ]
            cov = await server.get_coverage([cam_rtsp["id"]])
            cov_reconn = (
                cov["cameras"][0]["reconnect_events"] if cov.get("cameras") else 0
            )
            reconnect_count = max(len(reconn_events), int(cov_reconn or 0))
            probes["rtsp_publisher_kill_and_restart"] = {
                "passed": bool(streaming_ok and reconn_ok and recov_ok and reconnect_count >= 1),
                "observed_states": observed_states,
                "recovered_to_streaming": recov_ok,
                "reconnect_count": reconnect_count,
                "recovery_time_s": recovery_time_s,
            }
        finally:
            await server.stop_camera(cam_rtsp["id"])
            await server.wait_admission_zero(timeout_s=12.0)
            await server.delete_camera(cam_rtsp["id"])
            rtsp_rig.start_publisher()

        # 2. Stale timeout when stream stalls silently (TCP kept open, RTP paused)
        cam_stale = await server.create_camera(
            display_name="Probe Stale Timeout",
            source_id=RTSP_RELAY_SOURCE_ID,
            replay_loop=False,
            stale_after_s=0.5,
            timeout_s=6.0,
            retries=1,
        )
        try:
            start_res = await server.start_camera(cam_stale["id"])
            start_res.raise_for_status()
            sess_id = start_res.json()["diagnostics"]["active_session_id"]
            streaming_ok, _ = await _wait_camera_state(
                server, cam_stale["id"], {"streaming"}, timeout_s=25.0
            )
            ws_unfresh = False
            connect_kwargs = _ws_header_kwarg(server.ws_headers())
            ws_url = f"{server.ws_base_url}/api/live/sessions/{sess_id}/ws"
            observed_stale = False
            elapsed_to_stale: float | None = None
            async with websockets.connect(ws_url, open_timeout=8.0, **connect_kwargs) as sock:
                relay.paused = True
                t_drop = time.monotonic()
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline and not (observed_stale and ws_unfresh):
                    view = await server.get_camera(cam_stale["id"])
                    if view["status"] == "stale" and not observed_stale:
                        observed_stale = True
                        elapsed_to_stale = round(time.monotonic() - t_drop, 2)
                    try:
                        pkt = json.loads(await asyncio.wait_for(sock.recv(), timeout=0.35))
                        if pkt.get("type") == "heartbeat" and pkt.get("fresh") is False:
                            ws_unfresh = True
                    except asyncio.TimeoutError:
                        pass
                    await asyncio.sleep(0.25)
            probes["stale_timeout_on_stream_drop"] = {
                "passed": bool(streaming_ok and observed_stale and ws_unfresh),
                "observed_stale_status": observed_stale,
                "observed_ws_unfresh": ws_unfresh,
                "elapsed_to_stale_s": elapsed_to_stale,
            }
        finally:
            relay.paused = False
            await server.stop_camera(cam_stale["id"])
            await server.wait_admission_zero(timeout_s=12.0)
            await server.delete_camera(cam_stale["id"])
            rtsp_rig.start_publisher()

        # 3. Failure isolation between 2 running cameras
        await asyncio.sleep(1.5)
        cam_healthy = await server.create_camera(
            display_name="Probe Healthy Replay",
            source_id=REPLAY_MOT20_01,
            replay_loop=True,
        )
        cam_failing = await server.create_camera(
            display_name="Probe Failing RTSP",
            source_id=RTSP_SOURCE_ID,
            replay_loop=False,
            timeout_s=2.0,
            retries=1,
        )
        try:
            r_a = await server.start_camera(cam_healthy["id"])
            r_a.raise_for_status()
            r_b = await server.start_camera(cam_failing["id"])
            r_b.raise_for_status()
            (ok_a, _), (ok_b, init_b_states) = await asyncio.gather(
                _wait_camera_state(server, cam_healthy["id"], {"streaming"}, timeout_s=25.0),
                _wait_camera_state(server, cam_failing["id"], {"streaming"}, timeout_s=25.0),
            )
            before_a = await server.get_camera(cam_healthy["id"])
            frames_before = int(before_a["diagnostics"]["analyzed_frames"])
            rtsp_rig.kill_publisher()
            fail_ok, fail_states = await _wait_camera_state(
                server, cam_failing["id"], {"failed", "reconnecting"}, timeout_s=15.0
            )
            await asyncio.sleep(2.5)
            after_a = await server.get_camera(cam_healthy["id"])
            frames_after = int(after_a["diagnostics"]["analyzed_frames"])
            probes["dual_camera_failure_isolation"] = {
                "passed": bool(
                    ok_a
                    and ok_b
                    and fail_ok
                    and after_a["status"] == "streaming"
                    and frames_after > frames_before
                ),
                "healthy_initial_streaming": ok_a,
                "failing_initial_streaming": ok_b,
                "failing_initial_states": init_b_states,
                "healthy_camera_state": after_a["status"],
                "healthy_analyzed_frames_before": frames_before,
                "healthy_analyzed_frames_after": frames_after,
                "failing_camera_states": fail_states,
            }
        finally:
            await server.stop_camera(cam_healthy["id"])
            await server.stop_camera(cam_failing["id"])
            await server.wait_admission_zero(timeout_s=12.0)
            await server.delete_camera(cam_healthy["id"])
            await server.delete_camera(cam_failing["id"])
            rtsp_rig.start_publisher()

        # 4. 3rd camera admission conflict (409)
        cam_1 = await server.create_camera(display_name="Probe Slot 1", source_id=REPLAY_MOT20_01, replay_loop=True)
        cam_2 = await server.create_camera(display_name="Probe Slot 2", source_id=REPLAY_PETS2009, replay_loop=True)
        cam_3 = await server.create_camera(display_name="Probe Slot 3", source_id=REPLAY_MOT20_05, replay_loop=True)
        try:
            (await server.start_camera(cam_1["id"])).raise_for_status()
            (await server.start_camera(cam_2["id"])).raise_for_status()
            await _wait_camera_state(server, cam_1["id"], {"streaming"}, timeout_s=20.0)
            await _wait_camera_state(server, cam_2["id"], {"streaming"}, timeout_s=20.0)
            third_res = await server.start_camera(cam_3["id"])
            diag = await server.get_diagnostics()
            active_slots = int(diag["admission"]["active_live_sessions"])
            probes["third_camera_admission_conflict_409"] = {
                "passed": third_res.status_code == 409 and active_slots == 2,
                "status_code": third_res.status_code,
                "active_live_sessions": active_slots,
            }
        finally:
            for c in (cam_1, cam_2, cam_3):
                await server.stop_camera(c["id"])
            await server.wait_admission_zero(timeout_s=12.0)
            for c in (cam_1, cam_2, cam_3):
                await server.delete_camera(c["id"])

        # 5. WebSocket exhaustion & clean release
        cam_ws = await server.create_camera(
            display_name="Probe WS Exhaustion",
            source_id=REPLAY_MOT20_01,
            replay_loop=True,
        )
        open_sockets: list[Any] = []
        try:
            res_ws = await server.start_camera(cam_ws["id"])
            res_ws.raise_for_status()
            sid = res_ws.json()["diagnostics"]["active_session_id"]
            await _wait_camera_state(server, cam_ws["id"], {"streaming"}, timeout_s=20.0)
            ws_url = f"{server.ws_base_url}/api/live/sessions/{sid}/ws"
            kw = _ws_header_kwarg(server.ws_headers())

            for _ in range(4):
                conn = await websockets.connect(ws_url, open_timeout=8.0, **kw)
                await asyncio.wait_for(conn.recv(), timeout=5.0)
                open_sockets.append(conn)

            fifth_rejected = False
            try:
                conn5 = await websockets.connect(ws_url, open_timeout=5.0, **kw)
                try:
                    await asyncio.wait_for(conn5.recv(), timeout=3.0)
                except (WebSocketException, OSError, TimeoutError):
                    fifth_rejected = True
                finally:
                    await conn5.close()
            except (WebSocketException, OSError, TimeoutError):
                fifth_rejected = True

            await open_sockets.pop().close()
            await asyncio.sleep(0.3)

            replacement_accepted = False
            conn_rep = await websockets.connect(ws_url, open_timeout=8.0, **kw)
            try:
                msg = await asyncio.wait_for(conn_rep.recv(), timeout=5.0)
                replacement_accepted = bool(msg)
            finally:
                await conn_rep.close()

            probes["ws_exhaustion_and_clean_release"] = {
                "passed": bool(len(open_sockets) == 3 and fifth_rejected and replacement_accepted),
                "accepted_initial_count": 4,
                "fifth_rejected": fifth_rejected,
                "replacement_accepted": replacement_accepted,
            }
        finally:
            while open_sockets:
                await open_sockets.pop().close()
            await server.stop_camera(cam_ws["id"])
            await server.wait_admission_zero(timeout_s=12.0)
            await server.delete_camera(cam_ws["id"])

    report = {
        "benchmark": "m99e_failure_probes",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_exe": python_exe,
        "probes": probes,
        "all_passed": all(bool(item.get("passed")) for item in probes.values()),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the M9.9E multi-camera benchmark, soak, and probe suite."""
    parser = argparse.ArgumentParser(
        description="CrowdDNA M9.9E Multi-Camera Benchmark, Soak & Failure-Probe Harness",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    bench_p = subparsers.add_parser("benchmark", help="Run single-stream vs dual-stream benchmarks")
    bench_p.add_argument("--output", default="data/m99e/m99e_benchmark_results.json")
    bench_p.add_argument("--duration", type=float, default=35.0)
    bench_p.add_argument("--warmup", type=float, default=10.0)
    bench_p.add_argument("--sample-interval", type=float, default=1.5)
    bench_p.add_argument("--recording", action="store_true")
    bench_p.add_argument("--python-exe", default=sys.executable)
    bench_p.add_argument("--sandbox-dir", default=str(DEFAULT_SANDBOX_DIR))

    soak_p = subparsers.add_parser("soak", help="Run continuous dual-stream timed soak test")
    soak_p.add_argument("--output", default="data/m99e/m99e_soak_results.json")
    soak_p.add_argument("--soak-seconds", type=float, default=900.0)
    soak_p.add_argument("--warmup-seconds", type=float, default=120.0)
    soak_p.add_argument("--sample-interval", type=float, default=15.0)
    soak_p.add_argument("--recording", action="store_true")
    soak_p.add_argument("--python-exe", default=sys.executable)
    soak_p.add_argument("--sandbox-dir", default=str(DEFAULT_SANDBOX_DIR))

    probe_p = subparsers.add_parser("failure-probes", help="Run live failure-recovery & isolation probes")
    probe_p.add_argument("--output", default="data/m99e/m99e_failure_matrix.json")
    probe_p.add_argument("--python-exe", default=sys.executable)
    probe_p.add_argument("--sandbox-dir", default=str(DEFAULT_SANDBOX_DIR))

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for M9.9E benchmark, soak, and failure-probe execution."""
    args = parse_args(argv)
    sandbox = Path(args.sandbox_dir)
    if args.command == "benchmark":
        result = asyncio.run(
            run_benchmark_suite(
                output_path=Path(args.output),
                duration_s=args.duration,
                warmup_s=args.warmup,
                sample_interval_s=args.sample_interval,
                recording=args.recording,
                python_exe=args.python_exe,
                sandbox_dir=sandbox,
            )
        )
    elif args.command == "soak":
        result = asyncio.run(
            run_soak(
                output_path=Path(args.output),
                soak_seconds=args.soak_seconds,
                warmup_seconds=args.warmup_seconds,
                sample_interval_s=args.sample_interval,
                recording=args.recording,
                python_exe=args.python_exe,
                sandbox_dir=sandbox,
            )
        )
    else:
        result = asyncio.run(
            run_failure_probes(
                output_path=Path(args.output),
                python_exe=args.python_exe,
                sandbox_dir=sandbox,
            )
        )
    print(json.dumps({"benchmark": result["benchmark"], "output": args.output}, indent=2))


if __name__ == "__main__":
    main()
