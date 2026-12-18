"""Bounded, credential-safe source connection verification using existing network safeguards."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from crowdflow_dna.ingestion.video_loader import VideoIngestor
from crowdflow_dna.live.network import NetworkInlet, validate_endpoint
from crowdflow_dna.live.sources import Source

_TEST_SLOTS = threading.BoundedSemaphore(2)


class ConnectionTestBusyError(RuntimeError):
    """Raised when the bounded concurrent connection-test budget is exhausted."""


def _parse_fps(raw: str | None) -> float | None:
    if not raw or raw == "0/0":
        return None
    try:
        val = float(Fraction(raw))
        return round(val, 2) if 0.0 < val <= 120.0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _run_ffprobe(args: list[str], *, timeout_s: float) -> dict[str, Any]:
    completed = subprocess.run(
        ["ffprobe", "-hide_banner", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe exited with status {completed.returncode}")
    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("No readable video stream returned")
    stream = streams[0]
    width = int(stream["width"]) if stream.get("width") else None
    height = int(stream["height"]) if stream.get("height") else None
    fps = _parse_fps(stream.get("r_frame_rate"))
    return {"width": width, "height": height, "fps": fps}


def test_enrolled_source(source: Source, *, timeout_s: float = 4.0) -> dict[str, Any]:
    """Probe an enrolled live/replay source cleanly without consuming live admission slots."""
    if not _TEST_SLOTS.acquire(blocking=False):
        raise ConnectionTestBusyError("Connection test capacity reached; retry shortly.")
    started = time.perf_counter()
    checked_at = time.time()
    try:
        if source.kind == "replay":
            path = Path(source.locator)
            if not path.is_file():
                return {
                    "source_id": source.id, "source_kind": source.kind,
                    "ok": False, "reachable": False, "checked_at": checked_at,
                    "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                    "width": None, "height": None, "fps": None,
                    "detail": "Replay source file is unavailable on disk.",
                }
            meta = VideoIngestor()._extract_metadata_ffprobe(
                path, time.monotonic() + timeout_s, threading.Event(),
            )
            return {
                "source_id": source.id, "source_kind": source.kind,
                "ok": True, "reachable": True, "checked_at": checked_at,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "width": int(meta["width"]), "height": int(meta["height"]),
                "fps": round(float(meta["fps"]), 2),
                "detail": "Verified enrolled replay video stream.",
            }

        if source.kind in {"rtsp", "http"}:
            validate_endpoint(source.locator)
            inlet = NetworkInlet(source.locator)
            inlet.start()
            try:
                net_args = (
                    ["-rtsp_transport", "tcp", "-rw_timeout", str(int(timeout_s * 1_000_000)), "-i", inlet.locator]
                    if source.kind == "rtsp"
                    else ["-rw_timeout", str(int(timeout_s * 1_000_000)), "-i", inlet.locator]
                )
                probe = _run_ffprobe(net_args, timeout_s=timeout_s)
            finally:
                inlet.close()
            return {
                "source_id": source.id, "source_kind": source.kind,
                "ok": True, "reachable": True, "checked_at": checked_at,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "width": probe["width"], "height": probe["height"], "fps": probe["fps"],
                "detail": f"Verified pinned {source.kind.upper()} video stream.",
            }

        if source.kind == "webcam":
            cam_args = (
                ["-f", "dshow", "-i", f"video={source.locator}"]
                if sys.platform == "win32"
                else ["-f", "v4l2", "-i", source.locator]
            )
            probe = _run_ffprobe(cam_args, timeout_s=timeout_s)
            return {
                "source_id": source.id, "source_kind": source.kind,
                "ok": True, "reachable": True, "checked_at": checked_at,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "width": probe["width"], "height": probe["height"], "fps": probe["fps"],
                "detail": "Verified local camera capture device.",
            }

        return {
            "source_id": source.id, "source_kind": source.kind,
            "ok": False, "reachable": False, "checked_at": checked_at,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "width": None, "height": None, "fps": None,
            "detail": "Unsupported source kind.",
        }
    except subprocess.TimeoutExpired:
        return {
            "source_id": source.id, "source_kind": source.kind,
            "ok": False, "reachable": False, "checked_at": checked_at,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "width": None, "height": None, "fps": None,
            "detail": "Source connection test timed out before a video stream responded.",
        }
    except Exception as exc:
        # Never propagate raw exception details that might contain URLs, credentials, or host paths.
        return {
            "source_id": source.id, "source_kind": source.kind,
            "ok": False, "reachable": False, "checked_at": checked_at,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "width": None, "height": None, "fps": None,
            "detail": f"Source connection test failed ({type(exc).__name__}).",
        }
    finally:
        _TEST_SLOTS.release()
