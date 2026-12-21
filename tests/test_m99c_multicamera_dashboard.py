"""M9.9C Multi-Camera Live Wall & Admission Isolation TDD regression suite."""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import time
from typing import Iterator

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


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


def _login(client: TestClient, username: str, password: str = "OperatorPass#123!") -> dict[str, str]:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


def _install_stub_analyze(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_sources: set[str] | None = None,
    source_profiles: dict[str, dict[str, object]] | None = None,
) -> dict[str, list[object]]:
    from crowdflow_dna.live.session import LiveSession

    started_sessions: dict[str, list[object]] = {"sessions": []}
    failing = fail_sources or set()
    profiles = source_profiles or {}

    def _stub_analyze(self: LiveSession) -> None:
        started_sessions["sessions"].append(self)
        if self.source.id in failing:
            raise RuntimeError(f"rtsp://camuser:SuperSecretWallPass@127.0.0.1/fail/{self.source.id}")

        profile = profiles.get(self.source.id, {})
        count = int(profile.get("count", 5))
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
                "inference_ms": 14.0,
                "scheduler_wait_ms": 2.0,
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
                        "latency_ms": 18.5,
                        "valid": True,
                        "regions": [],
                        "indicators": [
                            {
                                "name": "High Local Occupancy",
                                "state": "LOW",
                                "explanation": "Stubbed observation for M9.9C.",
                            }
                        ],
                        "tracks": [
                            {"track_id": track_id, "x": 16.0, "y": 14.0, "w": 18.0, "h": 36.0, "conf": 0.92}
                        ],
                    }
                    self._observation_at = time.perf_counter()
                    self._version += 1
                    self._notify_watchers()
            self._stop.wait(0.08)

    monkeypatch.setattr(LiveSession, "_analyze", _stub_analyze)
    return started_sessions


def _wait_camera_status(
    client: TestClient,
    camera_id: str,
    expected_status: str,
    *,
    timeout_s: float = 5.0,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, object] = {}
    while time.monotonic() < deadline:
        res = client.get(f"/api/cameras/{camera_id}")
        assert res.status_code == 200, res.text
        last = res.json()
        if last["status"] == expected_status:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Camera {camera_id} did not reach {expected_status!r}; last={last!r}")


def _ws_url(session_id: str) -> str:
    return f"ws://127.0.0.1:8000/api/live/sessions/{session_id}/ws"


def _receive_snapshot(ws: object) -> dict[str, object]:
    for _ in range(25):
        msg = ws.receive_json()  # type: ignore[attr-defined]
        if msg.get("type") == "snapshot":
            return msg
    raise AssertionError("Timed out waiting for snapshot WebSocket packet")


@pytest.fixture()
def multicamera_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Path]]:
    replay_root = tmp_path / "replays"
    _write_clip(replay_root / "gate_a.mp4", frames=16, width=96, height=72, fps=12.0)
    _write_clip(replay_root / "gate_b.mp4", frames=16, width=128, height=96, fps=15.0)
    _write_clip(replay_root / "gate_c.mp4", frames=16, width=80, height=64, fps=10.0)

    db_path = tmp_path / "security" / "state.sqlite3"
    live_root = tmp_path / "live_recordings"
    jobs_root = tmp_path / "jobs"
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(db_path))
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replay_root))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(live_root))
    monkeypatch.setenv("CROWDDNA_JOBS_ROOT", str(jobs_root))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")
    monkeypatch.setenv(
        "CROWDDNA_LIVE_SOURCES",
        json.dumps(
            {
                "rtsp_cam1": {
                    "kind": "rtsp",
                    "input": "rtsp://camuser:SuperSecretWallPass@127.0.0.1:19554/cam1",
                    "width": 640,
                    "height": 360,
                    "fps": 25,
                },
                "rtsp_cam2": {
                    "kind": "rtsp",
                    "input": "rtsp://camuser:SuperSecretWallPass@127.0.0.1:19554/cam2",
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
    import crowdflow_dna.live.admission as adm_mod
    import crowdflow_dna.live.session as sess_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m99c", "admin", "OperatorPass#123!", bootstrap=True)
    store.create_user("operator-a", "operator", "OperatorPass#123!", actor="admin-m99c")
    store.create_user("operator-b", "operator", "OperatorPass#123!", actor="admin-m99c")
    store.create_user("viewer-a", "viewer", "OperatorPass#123!", actor="admin-m99c")
    store.create_user("viewer-b", "viewer", "OperatorPass#123!", actor="admin-m99c")

    admission = adm_mod.InferenceAdmission()
    monkeypatch.setattr(cam_mod, "inference_admission", admission)
    monkeypatch.setattr(live_mod, "inference_admission", admission)
    monkeypatch.setattr(sess_mod, "inference_admission", admission)
    monkeypatch.setattr(live_mod, "_is_local", lambda *_: True)
    live_mod._sessions.clear()
    live_mod._active_ws_per_session.clear()
    live_mod._active_ws_total = 0

    try:
        yield {"tmp": tmp_path, "db": db_path, "replay": replay_root, "live": live_root}
    finally:
        live_mod.stop_live_sessions()
        live_mod._sessions.clear()
        live_mod._active_ws_per_session.clear()
        live_mod._active_ws_total = 0
        sec_mod._store_at.cache_clear()


@pytest.fixture()
def multicamera_api(multicamera_env: dict[str, Path]) -> Iterator[TestClient]:
    import crowdflow_dna.api.app as app_mod

    app = app_mod.create_app()
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        yield client


def test_experimental_two_stream_admission_and_third_camera_conflict(
    multicamera_api: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two cameras start under CROWDDNA_MAX_LIVE_SESSIONS=2 with independent session IDs; a third fails closed with 409."""
    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    _install_stub_analyze(
        monkeypatch,
        source_profiles={
            "gate_a.mp4": {"count": 11, "track_id": 101},
            "gate_b.mp4": {"count": 22, "track_id": 202},
        },
    )

    csrf = _login(multicamera_api, "admin-m99c")
    c1 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Gate A", "source_id": "gate_a.mp4"}).json()
    c2 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Gate B", "source_id": "gate_b.mp4"}).json()
    c3 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Gate C", "source_id": "gate_c.mp4"}).json()

    assert multicamera_api.post(f"/api/cameras/{c1['id']}/start", headers=csrf).status_code == 200
    assert multicamera_api.post(f"/api/cameras/{c2['id']}/start", headers=csrf).status_code == 200

    s1 = _wait_camera_status(multicamera_api, c1["id"], "streaming")
    s2 = _wait_camera_status(multicamera_api, c2["id"], "streaming")
    sid1 = s1["diagnostics"]["active_session_id"]  # type: ignore[index]
    sid2 = s2["diagnostics"]["active_session_id"]  # type: ignore[index]
    assert sid1 is not None and sid2 is not None and sid1 != sid2

    listing = multicamera_api.get("/api/cameras")
    assert listing.status_code == 200
    body = listing.json()
    assert body["admission"]["mode"] == "experimental_two_stream"
    assert body["admission"]["configured_max_live_sessions"] == 2
    assert body["admission"]["active_live_sessions"] == 2
    assert body["admission"]["available_live_slots"] == 0
    by_id = {cam["id"]: cam for cam in body["cameras"]}
    assert by_id[c1["id"]]["diagnostics"]["active_session_id"] == sid1
    assert by_id[c2["id"]]["diagnostics"]["active_session_id"] == sid2

    # Third camera start fails closed with 409 while the 2 running sessions remain uninterrupted
    third = multicamera_api.post(f"/api/cameras/{c3['id']}/start", headers=csrf)
    assert third.status_code == 409

    after_listing = multicamera_api.get("/api/cameras").json()
    after_by_id = {cam["id"]: cam for cam in after_listing["cameras"]}
    assert after_by_id[c1["id"]]["status"] == "streaming"
    assert after_by_id[c1["id"]]["diagnostics"]["active_session_id"] == sid1
    assert after_by_id[c2["id"]]["status"] == "streaming"
    assert after_by_id[c2["id"]]["diagnostics"]["active_session_id"] == sid2
    assert after_by_id[c3["id"]]["status"] == "registered"
    assert after_by_id[c3["id"]]["diagnostics"]["active_session_id"] is None

    assert multicamera_api.post(f"/api/cameras/{c1['id']}/stop", headers=csrf).status_code == 200
    assert multicamera_api.post(f"/api/cameras/{c2['id']}/stop", headers=csrf).status_code == 200


def test_default_single_stream_admission_preserves_multitile_inventory_and_blocks_second_start(
    multicamera_api: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With default CROWDDNA_MAX_LIVE_SESSIONS=1, multiple cameras appear in inventory while starting a 2nd fails closed with 409."""
    _install_stub_analyze(monkeypatch)
    csrf = _login(multicamera_api, "admin-m99c")
    c1 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Tile 1", "source_id": "gate_a.mp4"}).json()
    c2 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Tile 2", "source_id": "gate_b.mp4"}).json()
    c3 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Tile 3", "source_id": "gate_c.mp4"}).json()

    initial = multicamera_api.get("/api/cameras").json()
    assert len(initial["cameras"]) == 3
    assert initial["admission"]["configured_max_live_sessions"] == 1
    assert initial["admission"]["available_live_slots"] == 1

    assert multicamera_api.post(f"/api/cameras/{c1['id']}/start", headers=csrf).status_code == 200
    s1 = _wait_camera_status(multicamera_api, c1["id"], "streaming")
    sid1 = s1["diagnostics"]["active_session_id"]  # type: ignore[index]
    assert sid1 is not None

    # Starting camera 2 while camera 1 is active fails closed with 409
    assert multicamera_api.post(f"/api/cameras/{c2['id']}/start", headers=csrf).status_code == 409

    listing = multicamera_api.get("/api/cameras").json()
    assert len(listing["cameras"]) == 3
    assert listing["admission"]["active_live_sessions"] == 1
    assert listing["admission"]["available_live_slots"] == 0
    by_id = {cam["id"]: cam for cam in listing["cameras"]}
    assert by_id[c1["id"]]["status"] == "streaming"
    assert by_id[c2["id"]]["status"] == "registered"
    assert by_id[c3["id"]]["status"] == "registered"

    assert multicamera_api.post(f"/api/cameras/{c1['id']}/stop", headers=csrf).status_code == 200


def test_session_scoped_websocket_isolation_viewer_ownership_and_slot_release(
    multicamera_api: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session WS delivers session-isolated snapshots, enforces viewer ownership (owner granted, non-owner 1008), and frees WS slots."""
    import crowdflow_dna.api.routes.live as live_mod

    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    _install_stub_analyze(
        monkeypatch,
        source_profiles={
            "gate_a.mp4": {"count": 11, "track_id": 101},
            "gate_b.mp4": {"count": 22, "track_id": 202},
        },
    )

    admin_csrf = _login(multicamera_api, "admin-m99c")
    cam_viewer = multicamera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Viewer Owned", "source_id": "gate_a.mp4", "owner_username": "viewer-a"},
    ).json()
    cam_op = multicamera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Op Owned", "source_id": "gate_b.mp4", "owner_username": "operator-a"},
    ).json()

    assert multicamera_api.post(f"/api/cameras/{cam_viewer['id']}/start", headers=admin_csrf).status_code == 200
    assert multicamera_api.post(f"/api/cameras/{cam_op['id']}/start", headers=admin_csrf).status_code == 200
    s_viewer = _wait_camera_status(multicamera_api, cam_viewer["id"], "streaming")
    s_op = _wait_camera_status(multicamera_api, cam_op["id"], "streaming")
    sid1 = str(s_viewer["diagnostics"]["active_session_id"])  # type: ignore[index]
    sid2 = str(s_op["diagnostics"]["active_session_id"])  # type: ignore[index]

    # Admin receives isolated snapshots on both concurrent WS streams
    with (
        multicamera_api.websocket_connect(_ws_url(sid1)) as ws1,
        multicamera_api.websocket_connect(_ws_url(sid2)) as ws2,
    ):
        snap1 = _receive_snapshot(ws1)
        snap2 = _receive_snapshot(ws2)
        assert snap1["id"] == sid1
        assert snap1["camera_id"] == cam_viewer["id"]
        assert snap1["observation"]["estimated_count"] == 11  # type: ignore[index]
        assert [t["track_id"] for t in snap1["observation"]["tracks"]] == [101]  # type: ignore[index]

        assert snap2["id"] == sid2
        assert snap2["camera_id"] == cam_op["id"]
        assert snap2["observation"]["estimated_count"] == 22  # type: ignore[index]
        assert [t["track_id"] for t in snap2["observation"]["tracks"]] == [202]  # type: ignore[index]

    # Non-owner viewer-b is rejected cleanly with 1008 on sid1
    _login(multicamera_api, "viewer-b")
    with pytest.raises(WebSocketDisconnect) as denied_b, multicamera_api.websocket_connect(_ws_url(sid1)):
        pass
    assert denied_b.value.code == 1008

    # Owner viewer-a is granted WS access on sid1, rejected on sid2, and blocked from control/diagnostics
    viewer_csrf = _login(multicamera_api, "viewer-a")
    assert multicamera_api.get("/api/live/diagnostics").status_code == 403
    assert multicamera_api.post(f"/api/cameras/{cam_viewer['id']}/stop", headers=viewer_csrf).status_code == 403
    with multicamera_api.websocket_connect(_ws_url(sid1)) as viewer_ws:
        v_snap = _receive_snapshot(viewer_ws)
        assert v_snap["id"] == sid1
        assert v_snap["camera_id"] == cam_viewer["id"]
        assert [t["track_id"] for t in v_snap["observation"]["tracks"]] == [101]  # type: ignore[index]
    with pytest.raises(WebSocketDisconnect) as denied_other, multicamera_api.websocket_connect(_ws_url(sid2)):
        pass
    assert denied_other.value.code == 1008

    # WS slot accounting enforces per-session cap (4) and releases slots cleanly on close
    _login(multicamera_api, "admin-m99c")
    with ExitStack() as stack:
        for _ in range(4):
            sock = stack.enter_context(multicamera_api.websocket_connect(_ws_url(sid1)))
            assert _receive_snapshot(sock)["id"] == sid1
        with pytest.raises(WebSocketDisconnect) as cap_err, multicamera_api.websocket_connect(_ws_url(sid1)):
            pass
        assert cap_err.value.code == 1013

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (live_mod._active_ws_per_session.get(sid1, 0) != 0 or live_mod._active_ws_total != 0):
        time.sleep(0.02)
    assert live_mod._active_ws_per_session.get(sid1, 0) == 0
    assert live_mod._active_ws_total == 0

    with multicamera_api.websocket_connect(_ws_url(sid1)) as reopened:
        assert _receive_snapshot(reopened)["id"] == sid1


def test_stopping_or_failing_camera_does_not_interrupt_other_camera_or_websocket(
    multicamera_api: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping or failing camera 1 leaves camera 2 streaming and keeps its WebSocket stream alive."""
    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    _install_stub_analyze(
        monkeypatch,
        fail_sources={"gate_c.mp4"},
        source_profiles={
            "gate_a.mp4": {"count": 9, "track_id": 11},
            "rtsp_cam2": {"count": 24, "track_id": 22},
        },
    )

    csrf = _login(multicamera_api, "admin-m99c")
    cam1 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Cam 1", "source_id": "gate_a.mp4"}).json()
    cam2 = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Cam 2 RTSP", "source_id": "rtsp_cam2"}).json()
    cam_fail = multicamera_api.post("/api/cameras", headers=csrf, json={"display_name": "Cam Fail", "source_id": "gate_c.mp4"}).json()

    assert multicamera_api.post(f"/api/cameras/{cam1['id']}/start", headers=csrf).status_code == 200
    assert multicamera_api.post(f"/api/cameras/{cam2['id']}/start", headers=csrf).status_code == 200
    _wait_camera_status(multicamera_api, cam1["id"], "streaming")
    s2 = _wait_camera_status(multicamera_api, cam2["id"], "streaming")
    sid2 = str(s2["diagnostics"]["active_session_id"])  # type: ignore[index]

    with multicamera_api.websocket_connect(_ws_url(sid2)) as ws2:
        initial = _receive_snapshot(ws2)
        assert initial["id"] == sid2
        first_seq = initial["observation"]["observation"]  # type: ignore[index]

        # Stop camera 1 while camera 2 WS stays open
        assert multicamera_api.post(f"/api/cameras/{cam1['id']}/stop", headers=csrf).status_code == 200
        _wait_camera_status(multicamera_api, cam1["id"], "unmonitored")

        # Confirm camera 2 continues publishing newer snapshots over the existing WS
        newer = None
        for _ in range(30):
            pkt = ws2.receive_json()
            if pkt.get("type") == "snapshot" and pkt["observation"]["observation"] > first_seq:
                newer = pkt
                break
        assert newer is not None
        assert newer["id"] == sid2
        assert newer["camera_id"] == cam2["id"]
        assert multicamera_api.get(f"/api/cameras/{cam2['id']}").json()["status"] == "streaming"

        # Start failing camera 3 -> transitions to failed with redacted error without disrupting camera 2
        assert multicamera_api.post(f"/api/cameras/{cam_fail['id']}/start", headers=csrf).status_code == 200
        failed_view = _wait_camera_status(multicamera_api, cam_fail["id"], "failed")
        assert "SuperSecretWallPass" not in json.dumps(failed_view)
        assert failed_view["diagnostics"]["active_session_id"] is None  # type: ignore[index]

        after_fail_seq = newer["observation"]["observation"]  # type: ignore[index]
        subsequent = None
        for _ in range(30):
            pkt = ws2.receive_json()
            if pkt.get("type") == "snapshot" and pkt["observation"]["observation"] > after_fail_seq:
                subsequent = pkt
                break
        assert subsequent is not None
        assert subsequent["id"] == sid2
        assert subsequent["camera_id"] == cam2["id"]

        cam2_listing = multicamera_api.get("/api/cameras").json()
        assert cam2_listing["admission"]["active_live_sessions"] == 1
        assert cam2_listing["admission"]["available_live_slots"] == 1
        assert multicamera_api.get(f"/api/cameras/{cam2['id']}").json()["status"] == "streaming"

    assert multicamera_api.post(f"/api/cameras/{cam2['id']}/stop", headers=csrf).status_code == 200
