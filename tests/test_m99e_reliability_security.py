"""M9.9E Backend Reliability Hardening, Concurrency, Crash Recovery & Security Regression Suite."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from crowdflow_dna.api.jobs.manager import JobManager, set_job_manager
from crowdflow_dna.api.security import Identity
from crowdflow_dna.live.admission import InferenceAdmission
from crowdflow_dna.live.scheduler import FairInferenceScheduler
from crowdflow_dna.live.session import LiveSession

_PASSWORD = "OperatorPass#123!"


def _write_clip(path: Path, *, frames: int = 16, width: int = 96, height: int = 72, fps: float = 12.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            x = 10 + (idx * 2) % 40
            cv2.rectangle(img, (x, 12), (x + 18, 52), (220, 220, 220), -1)
            writer.write(img)
    finally:
        writer.release()


def _login(client: TestClient, username: str, password: str = _PASSWORD) -> dict[str, str]:
    client.cookies.clear()
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


def _install_stub_analyze(
    monkeypatch: pytest.MonkeyPatch,
    *,
    source_profiles: dict[str, dict[str, Any]] | None = None,
) -> dict[str, list[LiveSession]]:
    """Replace LiveSession._analyze with a fast deterministic stub honoring stop/pause/reconnect."""
    started: dict[str, list[LiveSession]] = {"sessions": []}
    profiles = source_profiles or {}

    def _stub_analyze(self: LiveSession) -> None:
        started["sessions"].append(self)
        profile = profiles.get(self.source.id, {})
        count = int(profile.get("count", 6))
        track_id = int(profile.get("track_id", 101))
        with self._lock:
            self._metadata = {
                "width": self.source.width,
                "height": self.source.height,
                "source_fps": self.source.fps,
                "timestamp_origin": "frame_receipt",
                "calibration": "IMAGE_PROXY",
                "plane": {"mode": "schematic"},
                "detector_device": "cpu",
            }
            self._counters = {
                "captured_frames": 1,
                "analyzed_frames": 1,
                "analyzed_fps": float(self.source.fps),
                "receipt_fps": float(self.source.fps),
                "dropped_frames": 0,
                "overwritten_before_analysis": 0,
                "expired_before_analysis": 0,
                "inference_ms": 10.0,
                "scheduler_wait_ms": 1.0,
            }
        self._state_change("streaming")

        seq = 0
        while not self._stop.is_set():
            if not self._resumed.is_set():
                self._resumed.wait(0.05)
                continue
            if self._reconnect.is_set():
                self._reconnect.clear()
                self._state_change("streaming")
            seq += 1
            now_wall = time.time()
            with self._lock:
                if self._state == "streaming":
                    self._counters["captured_frames"] = seq
                    self._counters["analyzed_frames"] = seq
                    self._latest = {
                        "observation": seq,
                        "source_frame_index": seq,
                        "timestamp_s": round(seq * 0.1, 3),
                        "epoch": 1,
                        "captured_at": now_wall,
                        "estimated_count": count,
                        "active_tracks": 1,
                        "density_map_count": None,
                        "density_mode": "IMAGE_PROXY",
                        "density_status": None,
                        "physical_density_m2": None,
                        "latency_ms": 12.0,
                        "valid": True,
                        "regions": [],
                        "indicators": [],
                        "tracks": [{"track_id": track_id, "x": 16.0, "y": 14.0, "w": 18.0, "h": 36.0, "conf": 0.9}],
                    }
                    self._observation_at = time.perf_counter()
                    self._version += 1
                    self._notify_watchers()
            self._stop.wait(0.05)

    monkeypatch.setattr(LiveSession, "_analyze", _stub_analyze)
    return started


def _wait_camera_status(
    client: TestClient,
    camera_id: str,
    expected_status: str,
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        res = client.get(f"/api/cameras/{camera_id}")
        assert res.status_code == 200, res.text
        last = res.json()
        if last["status"] == expected_status:
            return last
        time.sleep(0.03)
    raise AssertionError(f"Camera {camera_id} did not reach {expected_status!r}; last={last!r}")


def _ws_url(session_id: str) -> str:
    return f"ws://127.0.0.1:8000/api/live/sessions/{session_id}/ws"


def _receive_snapshot(ws: Any) -> dict[str, Any]:
    for _ in range(25):
        msg = ws.receive_json()
        if msg.get("type") == "snapshot":
            return msg
    raise AssertionError("Timed out waiting for snapshot WebSocket packet")


@pytest.fixture()
def m99e_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """Provision isolated SQLite DB, enrolled sources, clean admission, and scheduler."""
    replay_root = tmp_path / "replays"
    _write_clip(replay_root / "gate_a.mp4", frames=16, width=96, height=72, fps=12.0)
    _write_clip(replay_root / "gate_b.mp4", frames=16, width=128, height=96, fps=15.0)
    _write_clip(replay_root / "gate_c.mp4", frames=12, width=80, height=64, fps=10.0)

    db_path = tmp_path / "security" / "state.sqlite3"
    live_root = tmp_path / "live_recordings"
    jobs_root = tmp_path / "jobs"
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(db_path))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "127.0.0.1,localhost,testserver")
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replay_root))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(live_root))
    monkeypatch.setenv("CROWDDNA_JOBS_ROOT", str(jobs_root))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(jobs_root))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")
    monkeypatch.setenv(
        "CROWDDNA_LIVE_SOURCES",
        json.dumps(
            {
                "rtsp_secret_a": {
                    "kind": "rtsp",
                    "input": "rtsp://camuser:SuperSecretPass99@127.0.0.1:19554/stream_a",
                    "width": 640,
                    "height": 360,
                    "fps": 25,
                },
                "rtsp_secret_b": {
                    "kind": "rtsp",
                    "input": "rtsp://camuser:SuperSecretPass99@127.0.0.1:19554/stream_b",
                    "width": 640,
                    "height": 360,
                    "fps": 25,
                },
            }
        ),
    )
    monkeypatch.delenv("CROWDDNA_MAX_LIVE_SESSIONS", raising=False)

    import crowdflow_dna.api.routes.cameras as cam_mod
    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.security as sec_mod
    import crowdflow_dna.live.session as sess_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m99e", "admin", _PASSWORD, bootstrap=True)
    store.create_user("operator-a", "operator", _PASSWORD, actor="admin-m99e")
    store.create_user("operator-b", "operator", _PASSWORD, actor="admin-m99e")
    store.create_user("viewer-a", "viewer", _PASSWORD, actor="admin-m99e")

    admission = InferenceAdmission()
    scheduler = FairInferenceScheduler(max_concurrent=1)
    monkeypatch.setattr(cam_mod, "inference_admission", admission)
    monkeypatch.setattr(live_mod, "inference_admission", admission)
    monkeypatch.setattr(sess_mod, "inference_admission", admission)
    monkeypatch.setattr(cam_mod, "inference_scheduler", scheduler)
    monkeypatch.setattr(live_mod, "inference_scheduler", scheduler)
    monkeypatch.setattr(sess_mod, "inference_scheduler", scheduler)
    monkeypatch.setattr(live_mod, "_is_local", lambda *_: True)
    live_mod._sessions.clear()
    live_mod._active_ws_per_session.clear()
    live_mod._active_ws_total = 0

    manager = JobManager(max_workers=1, storage_dir=jobs_root)
    set_job_manager(manager)
    try:
        yield {
            "tmp": tmp_path,
            "db": db_path,
            "replay": replay_root,
            "live": live_root,
            "admission": admission,
            "scheduler": scheduler,
        }
    finally:
        live_mod.stop_live_sessions()
        live_mod._sessions.clear()
        live_mod._active_ws_per_session.clear()
        live_mod._active_ws_total = 0
        manager.shutdown()
        set_job_manager(None)
        sec_mod._store_at.cache_clear()


def test_dirty_shutdown_orphaned_session_reconciliation_and_coverage_accuracy(
    m99e_env: dict[str, Any],
) -> None:
    """Startup lifespan reconciles interrupted sessions to failed and prevents availability inflation."""
    import crowdflow_dna.api.app as app_mod
    import crowdflow_dna.api.security as sec_mod
    from crowdflow_dna.live.camera_registry import CameraCreate

    store = sec_mod.security_store()
    admin_id = Identity("admin-m99e", "admin", int(time.time()) + 3600)

    cam = store.cameras.create_camera(
        CameraCreate(display_name="Orphan Cam", source_id="gate_a.mp4", owner_username="operator-a"),
        admin_id,
        source_kind="replay",
    )

    now = time.time()
    orphan_sid = str(uuid4())
    started_at = now - 600.0
    last_observed_at = now - 540.0  # Only 60s of real monitoring out of the 1000s window

    existing_events = [{"type": "session", "state": "streaming", "at": started_at, "detail": None}] * 105
    store.claim("live", orphan_sid, "operator-a")
    store.cameras.upsert_session_history(
        session_id=orphan_sid,
        camera_id=cam["id"],
        source_id="gate_a.mp4",
        source_kind="replay",
        owner_username="operator-a",
        started_at=started_at,
        ended_at=None,
        last_observed_at=last_observed_at,
        final_state="streaming",
        events_json=existing_events,
    )
    store.cameras.record_session_state(cam["id"], session_id=orphan_sid, observed_at=last_observed_at)

    # Restart app: lifespan startup must reconcile orphaned row before serving requests.
    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000") as client:
        with sqlite3.connect(m99e_env["db"]) as conn:
            row = conn.execute(
                "SELECT final_state, ended_at, last_error, events_json FROM camera_session_history WHERE session_id=?",
                (orphan_sid,),
            ).fetchone()
            cam_err = conn.execute("SELECT last_error FROM cameras WHERE id=?", (cam["id"],)).fetchone()
        assert row is not None
        assert row[0] == "failed"
        assert row[1] == pytest.approx(last_observed_at, abs=1e-3)
        assert row[2] == "Monitoring interrupted before clean shutdown."
        parsed_events = json.loads(row[3])
        assert len(parsed_events) == 100
        assert parsed_events[-1] == {
            "type": "session",
            "state": "failed",
            "at": pytest.approx(last_observed_at, abs=1e-3),
            "detail": "Monitoring interrupted before clean shutdown.",
        }
        assert cam_err is not None
        assert cam_err[0] == "Monitoring interrupted before clean shutdown."

        # Calling reconcile again is idempotent (0 rows left to reconcile).
        assert store.cameras.reconcile_interrupted_sessions() == 0

        _login(client, "operator-a")
        cov = client.get(
            "/api/cross-camera/coverage",
            params={"camera_ids": cam["id"], "start_at": now - 1000.0, "end_at": now},
        )
        assert cov.status_code == 200, cov.text
        metrics = cov.json()["cameras"]
        assert len(metrics) == 1
        cam_cov = metrics[0]
        assert cam_cov["failed_sessions"] == 1
        assert cam_cov["monitored_span_s"] == pytest.approx(60.0, abs=1.0)
        assert cam_cov["availability_pct"] is not None
        assert cam_cov["availability_pct"] < 20.0

    # Verify cross_camera_analytics never fabricates s_end = w_end for persisted non-live SQLite rows even if un-reconciled.
    unreconciled_sid = str(uuid4())
    store.claim("live", unreconciled_sid, "operator-a")
    store.cameras.upsert_session_history(
        session_id=unreconciled_sid,
        camera_id=cam["id"],
        source_id="gate_a.mp4",
        source_kind="replay",
        owner_username="operator-a",
        started_at=now - 300.0,
        ended_at=None,
        last_observed_at=now - 270.0,
        final_state="streaming",
    )
    from crowdflow_dna.api.cross_camera_analytics import compute_cross_camera_coverage

    op_identity = Identity("operator-a", "operator", int(time.time()) + 3600)
    cov_direct = compute_cross_camera_coverage(
        op_identity, camera_ids=[cam["id"]], start_at=now - 1000.0, end_at=now,
    )
    # 60s from orphan_sid + 30s from unreconciled_sid = 90s (NOT 360s to w_end).
    assert cov_direct.cameras[0].monitored_span_s == pytest.approx(90.0, abs=1.0)


def test_concurrent_start_patch_delete_race_is_atomic_and_single_slot(
    m99e_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Barrier-synchronized start/PATCH/DELETE race admits at most one session and rejects conflicts with 409/404."""
    import crowdflow_dna.api.app as app_mod

    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    _install_stub_analyze(monkeypatch)
    admission: InferenceAdmission = m99e_env["admission"]

    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000") as client:
        csrf = _login(client, "admin-m99e")

        # Case 1: 4 concurrent start attempts on the same camera -> strictly 1 succeeds (200), 3 reject (409).
        cam_a = client.post(
            "/api/cameras",
            headers=csrf,
            json={"display_name": "Race Start Cam", "source_id": "gate_a.mp4"},
        ).json()

        barrier_starts = threading.Barrier(4)

        def _hit_start() -> int:
            barrier_starts.wait(timeout=5.0)
            res = client.post(
                f"/api/cameras/{cam_a['id']}/start",
                headers=csrf,
            )
            return res.status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            start_codes = list(pool.map(lambda _: _hit_start(), range(4)))

        assert start_codes.count(200) == 1, start_codes
        assert start_codes.count(409) == 3, start_codes
        assert admission.snapshot()["active_live_sessions"] == 1
        _wait_camera_status(client, cam_a["id"], "streaming")
        assert client.post(f"/api/cameras/{cam_a['id']}/stop", headers=csrf).status_code == 200
        _wait_camera_status(client, cam_a["id"], "unmonitored")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and admission.snapshot()["active_live_sessions"] != 0:
            time.sleep(0.02)
        assert admission.snapshot()["active_live_sessions"] == 0

        # Case 2: 4 concurrent mixed ops (2x start, 1x incompatible PATCH, 1x DELETE) on same camera.
        cam_b = client.post(
            "/api/cameras",
            headers=csrf,
            json={"display_name": "Race Mixed Cam", "source_id": "gate_b.mp4"},
        ).json()

        barrier_mixed = threading.Barrier(4)

        def _run_op(kind: str) -> tuple[str, int]:
            barrier_mixed.wait(timeout=5.0)
            if kind in {"start1", "start2"}:
                r = client.post(f"/api/cameras/{cam_b['id']}/start", headers=csrf)
                return kind, r.status_code
            if kind == "patch":
                r = client.patch(
                    f"/api/cameras/{cam_b['id']}",
                    headers=csrf,
                    json={"source_id": "gate_c.mp4"},
                )
                return kind, r.status_code
            r = client.delete(f"/api/cameras/{cam_b['id']}", headers=csrf)
            return kind, r.status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            mixed_results = dict(pool.map(_run_op, ["start1", "start2", "patch", "delete"]))

        start_statuses = [mixed_results["start1"], mixed_results["start2"]]
        assert start_statuses.count(200) <= 1, mixed_results
        if start_statuses.count(200) == 1:
            assert start_statuses.count(409) == 1, mixed_results
            # PATCH can legitimately serialize either before the winning start (200) or after it (409).
            assert mixed_results["patch"] in {200, 409}, mixed_results
            assert mixed_results["delete"] == 409, mixed_results
            assert admission.snapshot()["active_live_sessions"] == 1
        else:
            assert mixed_results["delete"] == 204, mixed_results
            assert mixed_results["start1"] == 404, mixed_results
            assert mixed_results["start2"] == 404, mixed_results
            # PATCH can legitimately serialize either before DELETE (200) or after DELETE (404).
            assert mixed_results["patch"] in {200, 404}, mixed_results
            assert admission.snapshot()["active_live_sessions"] == 0


def test_websocket_cap_exhaustion_1013_and_abrupt_disconnect_cleanup(
    m99e_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dual streams fill 8/8 WS slots (4+4), reject 9th with 1013, and release all slots on abrupt close."""
    import crowdflow_dna.api.app as app_mod
    import crowdflow_dna.api.routes.live as live_mod

    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    _install_stub_analyze(
        monkeypatch,
        source_profiles={
            "gate_a.mp4": {"count": 11, "track_id": 101},
            "gate_b.mp4": {"count": 22, "track_id": 202},
        },
    )

    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000") as client:
        csrf = _login(client, "admin-m99e")
        c1 = client.post("/api/cameras", headers=csrf, json={"display_name": "WS A", "source_id": "gate_a.mp4"}).json()
        c2 = client.post("/api/cameras", headers=csrf, json={"display_name": "WS B", "source_id": "gate_b.mp4"}).json()

        assert client.post(f"/api/cameras/{c1['id']}/start", headers=csrf).status_code == 200
        assert client.post(f"/api/cameras/{c2['id']}/start", headers=csrf).status_code == 200
        s1 = _wait_camera_status(client, c1["id"], "streaming")
        s2 = _wait_camera_status(client, c2["id"], "streaming")
        sid_a = str(s1["diagnostics"]["active_session_id"])
        sid_b = str(s2["diagnostics"]["active_session_id"])

        with ExitStack() as stack:
            for _ in range(4):
                ws_a = stack.enter_context(client.websocket_connect(_ws_url(sid_a)))
                assert _receive_snapshot(ws_a)["id"] == sid_a
                ws_b = stack.enter_context(client.websocket_connect(_ws_url(sid_b)))
                assert _receive_snapshot(ws_b)["id"] == sid_b

            assert live_mod._active_ws_total == 8
            assert live_mod._active_ws_per_session.get(sid_a) == 4
            assert live_mod._active_ws_per_session.get(sid_b) == 4

            with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect(_ws_url(sid_a)):
                pass
            assert exc_info.value.code == 1013

        # After abrupt/context exit of all 8 WS clients, slots must cleanly release to 0.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (
            live_mod._active_ws_total != 0 or live_mod._active_ws_per_session
        ):
            time.sleep(0.02)
        assert live_mod._active_ws_total == 0
        assert live_mod._active_ws_per_session == {}

        # New WS connects immediately succeed on both streams.
        with client.websocket_connect(_ws_url(sid_a)) as fresh_a, client.websocket_connect(_ws_url(sid_b)) as fresh_b:
            assert _receive_snapshot(fresh_a)["id"] == sid_a
            assert _receive_snapshot(fresh_b)["id"] == sid_b


def test_truncated_crash_jsonl_resilience_and_recording_preservation_after_delete(
    m99e_env: dict[str, Any],
) -> None:
    """Crash-truncated final line in observations.jsonl does not break chart, report, json export, or coverage."""
    import crowdflow_dna.api.app as app_mod
    import crowdflow_dna.api.security as sec_mod
    from crowdflow_dna.live.camera_registry import CameraCreate

    store = sec_mod.security_store()
    admin_id = Identity("admin-m99e", "admin", int(time.time()) + 3600)

    cam = store.cameras.create_camera(
        CameraCreate(display_name="Crash Cam", source_id="gate_a.mp4", owner_username="operator-a"),
        admin_id,
        source_kind="replay",
    )

    sid = str(uuid4())
    now = time.time()
    rec_dir = m99e_env["live"] / sid
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "session.json").write_text(
        json.dumps(
            {
                "id": sid,
                "camera_id": cam["id"],
                "state": "failed",
                "created_at": now - 60.0,
                "source": {"id": "gate_a.mp4", "kind": "replay"},
                "config": {"counting_mode": "discrete_tracking", "sampling": "fixed", "interval": 3, "stale_after_s": 1.0},
                "metadata": {"width": 96, "height": 72, "source_fps": 12.0, "timestamp_origin": "frame_receipt"},
                "metrics": {"captured_frames": 2, "analyzed_frames": 2},
                "recording": {"enabled": True, "exports_ready": True, "dropped": 0, "limited_reason": None},
                "events": [{"type": "session", "state": "failed", "at": now - 10.0, "detail": "Crash"}],
            }
        ),
        encoding="utf-8",
    )
    valid_rows = [
        {
            "observation": 1,
            "source_frame_index": 0,
            "epoch": 1,
            "timestamp_s": 0.1,
            "captured_at": now - 50.0,
            "observed_interval_s": 0.1,
            "estimated_count": 5,
            "active_tracks": 2,
            "fresh": True,
            "valid": True,
            "tracks": [{"track_id": 1, "x": 10.0, "y": 10.0, "w": 16.0, "h": 30.0, "conf": 0.9}],
            "regions": [],
            "indicators": [],
        },
        {
            "observation": 2,
            "source_frame_index": 3,
            "epoch": 1,
            "timestamp_s": 0.35,
            "captured_at": now - 49.75,
            "observed_interval_s": 0.25,
            "estimated_count": 7,
            "active_tracks": 3,
            "fresh": True,
            "valid": True,
            "tracks": [{"track_id": 2, "x": 20.0, "y": 12.0, "w": 16.0, "h": 30.0, "conf": 0.91}],
            "regions": [],
            "indicators": [],
        },
    ]
    truncated_tail = '{"observation": 3, "source_frame_index": 6, "estimated_c'
    (rec_dir / "observations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in valid_rows) + "\n" + truncated_tail,
        encoding="utf-8",
    )
    store.claim("live", sid, "operator-a")
    store.cameras.upsert_session_history(
        session_id=sid,
        camera_id=cam["id"],
        source_id="gate_a.mp4",
        source_kind="replay",
        owner_username="operator-a",
        started_at=now - 60.0,
        ended_at=now - 10.0,
        last_observed_at=now - 49.75,
        final_state="failed",
        recording_enabled=True,
    )

    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000") as client:
        _login(client, "operator-a")

        chart = client.get(f"/api/live/sessions/{sid}/chart")
        assert chart.status_code == 200, chart.text
        assert [row["observation"] for row in chart.json()["observations"]] == [1, 2]

        report = client.get(f"/api/live/sessions/{sid}/report")
        assert report.status_code == 200, report.text

        exported_json = client.get(f"/api/live/sessions/{sid}/export/json")
        assert exported_json.status_code == 200, exported_json.text
        parsed_export = exported_json.json()
        assert [row["observation"] for row in parsed_export["observations"]] == [1, 2]

        cov = client.get("/api/cross-camera/coverage", params={"camera_ids": cam["id"]})
        assert cov.status_code == 200, cov.text
        assert cov.json()["cameras"][0]["peak_observed_count"] == 7
        assert cov.json()["cameras"][0]["freshness_pct"] == pytest.approx(100.0)

        # Admin deletes the inactive camera: historical recording and analytics remain preserved.
        admin_csrf = _login(client, "admin-m99e")
        assert client.delete(f"/api/cameras/{cam['id']}", headers=admin_csrf).status_code == 204
        assert client.get(f"/api/cameras/{cam['id']}").status_code == 404

        _login(client, "operator-a")
        assert client.get(f"/api/live/sessions/{sid}/chart").status_code == 200
        assert client.get(f"/api/live/sessions/{sid}/report").status_code == 200
        cov_after = client.get("/api/cross-camera/coverage")
        assert cov_after.status_code == 200
        deleted_entry = next(item for item in cov_after.json()["cameras"] if item["camera_id"] == cam["id"])
        assert deleted_entry["camera_deleted"] is True
        assert deleted_entry["camera_name"] == "(Deleted camera)"


def test_graceful_lifespan_shutdown_under_dual_streams(
    m99e_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exiting FastAPI lifespan stops both active streams, releases admission/scheduler, and preserves cameras."""
    import crowdflow_dna.api.app as app_mod
    import crowdflow_dna.api.routes.live as live_mod

    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    _install_stub_analyze(monkeypatch)
    admission: InferenceAdmission = m99e_env["admission"]
    scheduler: FairInferenceScheduler = m99e_env["scheduler"]

    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000") as client:
        csrf = _login(client, "admin-m99e")
        c1 = client.post("/api/cameras", headers=csrf, json={"display_name": "Shut Cam 1", "source_id": "gate_a.mp4"}).json()
        c2 = client.post("/api/cameras", headers=csrf, json={"display_name": "Shut Cam 2", "source_id": "gate_b.mp4"}).json()

        assert client.post(f"/api/cameras/{c1['id']}/start", headers=csrf).status_code == 200
        assert client.post(f"/api/cameras/{c2['id']}/start", headers=csrf).status_code == 200
        s1 = _wait_camera_status(client, c1["id"], "streaming")
        s2 = _wait_camera_status(client, c2["id"], "streaming")
        sid1 = str(s1["diagnostics"]["active_session_id"])
        sid2 = str(s2["diagnostics"]["active_session_id"])
        assert admission.snapshot()["active_live_sessions"] == 2

    # Lifespan exit has completed stop_live_sessions().
    assert live_mod._sessions[sid1].snapshot(include_frame=False)["state"] == "stopped"
    assert live_mod._sessions[sid2].snapshot(include_frame=False)["state"] == "stopped"
    assert admission.snapshot()["active_live_sessions"] == 0
    assert scheduler.snapshot()["active"] == 0

    with sqlite3.connect(m99e_env["db"]) as conn:
        rows = conn.execute(
            "SELECT session_id, final_state, ended_at FROM camera_session_history WHERE session_id IN (?, ?)",
            (sid1, sid2),
        ).fetchall()
    assert len(rows) == 2
    for _, final_state, ended_at in rows:
        assert final_state == "stopped"
        assert ended_at is not None

    # Cameras remain intact on next startup.
    live_mod._sessions.clear()
    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000") as client2:
        _login(client2, "admin-m99e")
        cams = client2.get("/api/cameras").json()["cameras"]
        assert {c["id"] for c in cams} == {c1["id"], c2["id"]}
        assert all(c["status"] == "unmonitored" for c in cams)


def test_admission_offline_conflict_fail_closed_config_rbac_csrf_ssrf_and_redaction(
    m99e_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify offline rejection under dual streams, invalid config fail-closed, CSRF/RBAC/SSRF, and secret redaction."""
    import crowdflow_dna.api.app as app_mod

    # Invalid CROWDDNA_MAX_LIVE_SESSIONS fails closed to 1 with explicit config_error.
    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "99")
    bad_admission = InferenceAdmission()
    bad_snap = bad_admission.snapshot()
    assert bad_snap["configured_max_live_sessions"] == 1
    assert bad_snap["config_error"] is not None

    _install_stub_analyze(monkeypatch)
    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000") as client:
        admin_csrf = _login(client, "admin-m99e")
        diag_bad = client.get("/api/live/diagnostics")
        assert diag_bad.status_code == 200
        assert diag_bad.json()["admission"]["configured_max_live_sessions"] == 1
        assert diag_bad.json()["admission"]["config_error"] is not None

        # Switch to valid experimental 2-stream mode and create RTSP + replay cameras.
        monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")

        # Raw RTSP SSRF attempt blocked 422.
        assert client.post(
            "/api/cameras",
            headers=admin_csrf,
            json={"display_name": "SSRF Raw", "source_id": "rtsp://169.254.169.254/latest"},
        ).status_code == 422

        # CSRF rejection (403) when header omitted on mutation.
        assert client.post(
            "/api/cameras",
            json={"display_name": "Missing CSRF", "source_id": "gate_a.mp4"},
        ).status_code == 403

        cam_a = client.post(
            "/api/cameras",
            headers=admin_csrf,
            json={"display_name": "OpA RTSP", "source_id": "rtsp_secret_a", "owner_username": "operator-a"},
        ).json()
        cam_b = client.post(
            "/api/cameras",
            headers=admin_csrf,
            json={"display_name": "OpB RTSP", "source_id": "rtsp_secret_b", "owner_username": "operator-b"},
        ).json()
        cam_v = client.post(
            "/api/cameras",
            headers=admin_csrf,
            json={"display_name": "Viewer Cam", "source_id": "gate_a.mp4", "owner_username": "viewer-a"},
        ).json()

        # Start both streams -> offline POST /inference must reject with 409.
        assert client.post(f"/api/cameras/{cam_a['id']}/start", headers=admin_csrf).status_code == 200
        assert client.post(f"/api/cameras/{cam_b['id']}/start", headers=admin_csrf).status_code == 200
        s_a = _wait_camera_status(client, cam_a["id"], "streaming")
        _wait_camera_status(client, cam_b["id"], "streaming")
        sid_a = str(s_a["diagnostics"]["active_session_id"])

        fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        offline_res = client.post(
            "/inference",
            headers=admin_csrf,
            files={"file": ("clip.mp4", fake_mp4, "video/mp4")},
        )
        assert offline_res.status_code == 409

        # Credential redaction across /cameras, /live/sessions (wall), and /cross-camera.
        for endpoint in (
            "/api/cameras",
            "/api/live/sessions",
            "/api/cross-camera/events",
            "/api/cross-camera/coverage",
        ):
            resp = client.get(endpoint)
            assert resp.status_code == 200, f"{endpoint}: {resp.text}"
            assert "SuperSecretPass99" not in resp.text
            assert "camuser" not in resp.text
            assert "rtsp://" not in resp.text

        # Cross-owner isolation (404 on direct resources, empty cross-camera results) for operator-b against operator-a.
        op_b_csrf = _login(client, "operator-b")
        assert client.get(f"/api/cameras/{cam_a['id']}").status_code == 404
        assert client.get(f"/api/cameras/{cam_a['id']}/diagnostics").status_code == 404
        assert client.post(f"/api/cameras/{cam_a['id']}/stop", headers=op_b_csrf).status_code == 404
        assert client.get(f"/api/live/sessions/{sid_a}").status_code == 404
        cov_b = client.get("/api/cross-camera/coverage", params={"camera_ids": cam_a["id"]})
        assert cov_b.status_code == 200
        assert cov_b.json()["cameras"] == []
        ev_b = client.get("/api/cross-camera/events", params={"camera_ids": cam_a["id"]})
        assert ev_b.status_code == 200
        assert ev_b.json()["events"] == []

        # Viewer RBAC blocking (403) on mutations/controls and host diagnostics redaction.
        viewer_csrf = _login(client, "viewer-a")
        assert client.post(
            "/api/cameras",
            headers=viewer_csrf,
            json={"display_name": "Viewer Cam 2", "source_id": "gate_a.mp4"},
        ).status_code == 403
        assert client.patch(
            f"/api/cameras/{cam_v['id']}",
            headers=viewer_csrf,
            json={"display_name": "Hacked"},
        ).status_code == 403
        assert client.delete(f"/api/cameras/{cam_v['id']}", headers=viewer_csrf).status_code == 403
        assert client.post(f"/api/cameras/{cam_v['id']}/start", headers=viewer_csrf).status_code == 403
        assert client.post(f"/api/cameras/{cam_v['id']}/test", headers=viewer_csrf).status_code == 403
        assert client.get("/api/live/diagnostics").status_code == 403
        assert client.get(f"/api/cameras/{cam_a['id']}/diagnostics").status_code == 404
        v_diag = client.get(f"/api/cameras/{cam_v['id']}/diagnostics")
        assert v_diag.status_code == 200
        assert v_diag.json()["admission"] is None
        assert v_diag.json()["scheduler"] is None
        assert v_diag.json()["resources"] is None


def test_recorder_video_skips_crash_truncated_jsonl_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recorder.video ignores blank/malformed/mid-UTF8 truncated JSONL lines before ffmpeg."""
    import subprocess

    from crowdflow_dna.live.recording import Recorder

    root = tmp_path / "rec"
    root.mkdir()
    (root / "00000001.jpg").write_bytes(b"\xff\xd8\xff")
    (root / "observations.jsonl").write_bytes(
        b'{"observation": 1, "timestamp_s": 0.1}\n\n"not-a-dict"\n' + b'{"observation": 2, "note": "\xe2\x82'
    )

    seen_cmd: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_cmd.append(cmd)
        if cmd[0] == "ffmpeg":
            (root / "recording.tmp.mp4").write_bytes(b"mp4-ok")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="1\n")

    monkeypatch.setattr("crowdflow_dna.live.recording.subprocess.run", _fake_run)
    out = Recorder.video(root)
    assert out.is_file()
    assert out.read_bytes() == b"mp4-ok"
    assert len(seen_cmd) == 2
    assert not (root / "recording.concat").exists()
