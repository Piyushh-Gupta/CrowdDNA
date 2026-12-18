"""M9.9B Persistent Camera Management & Diagnostics TDD regression suite."""

from __future__ import annotations

import importlib
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


def _write_clip(path: Path, *, frames: int = 24, width: int = 96, height: int = 72, fps: float = 12.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            x = 12 + (idx * 2) % 48
            cv2.rectangle(img, (x, 12), (x + 18, 56), (220, 220, 220), -1)
            writer.write(img)
    finally:
        writer.release()


def _login(client: TestClient, username: str, password: str = "OperatorPass#123!") -> dict[str, str]:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


@pytest.fixture()
def camera_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Path]]:
    replay_root = tmp_path / "replays"
    _write_clip(replay_root / "gate_a.mp4", frames=24, width=96, height=72, fps=12.0)
    _write_clip(replay_root / "gate_b.mp4", frames=24, width=128, height=96, fps=15.0)
    _write_clip(replay_root / "gate_c.mp4", frames=12, width=80, height=64, fps=10.0)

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
                "rtsp_secret": {
                    "kind": "rtsp",
                    "input": "rtsp://camuser:SuperSecretPass99@127.0.0.1:19554/stream1",
                    "width": 640,
                    "height": 360,
                    "fps": 25,
                }
            }
        ),
    )
    monkeypatch.delenv("CROWDDNA_MAX_LIVE_SESSIONS", raising=False)

    import crowdflow_dna.api.security as sec_mod
    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.live.admission as adm_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m99b", "admin", "OperatorPass#123!", bootstrap=True)
    store.create_user("operator-a", "operator", "OperatorPass#123!", actor="admin-m99b")
    store.create_user("operator-b", "operator", "OperatorPass#123!", actor="admin-m99b")
    store.create_user("viewer-a", "viewer", "OperatorPass#123!", actor="admin-m99b")

    monkeypatch.setattr(live_mod, "inference_admission", adm_mod.InferenceAdmission())
    import crowdflow_dna.live.session as sess_mod

    monkeypatch.setattr(sess_mod, "inference_admission", live_mod.inference_admission)
    live_mod._sessions.clear()
    live_mod._active_ws_per_session.clear()
    live_mod._active_ws_total = 0

    try:
        yield {"tmp": tmp_path, "db": db_path, "replay": replay_root, "live": live_root}
    finally:
        live_mod.stop_live_sessions()
        live_mod._sessions.clear()
        sec_mod._store_at.cache_clear()


@pytest.fixture()
def camera_api(camera_env: dict[str, Path]) -> Iterator[TestClient]:
    import crowdflow_dna.api.app as app_mod

    app = app_mod.create_app()
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client


def test_camera_registry_persistence_across_restart_versioning_and_filtering(
    camera_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registered cameras persist across app/store restarts with monotonic version & conflict checks."""
    import crowdflow_dna.api.app as app_mod
    import crowdflow_dna.api.security as sec_mod

    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        csrf = _login(client, "admin-m99b")
        created = client.post(
            "/api/cameras",
            headers=csrf,
            json={
                "display_name": "North Gate Cam",
                "source_id": "gate_a.mp4",
                "location": "North Entry",
                "tags": ["entry", "north", "entry"],
                "description": "Primary entrance lane",
                "owner_username": "operator-a",
                "config": {"counting_mode": "discrete_tracking", "sampling": "fixed", "interval": 2, "recording": True},
            },
        )
        assert created.status_code == 201, created.text
        cam = created.json()
        assert cam["version"] == 1
        assert cam["status"] == "registered"
        assert cam["connectivity_status"] == "unverified"
        assert cam["tags"] == ["entry", "north"]
        assert cam["owner_username"] == "operator-a"

        # Add a second disabled camera for search/filter checks
        second = client.post(
            "/api/cameras",
            headers=csrf,
            json={
                "display_name": "RTSP Perimeter",
                "source_id": "rtsp_secret",
                "location": "South Fence",
                "tags": ["perimeter"],
                "enabled": False,
            },
        )
        assert second.status_code == 201, second.text
        assert second.json()["status"] == "disabled"
        # Private credentials must never leak in API responses
        assert "SuperSecretPass99" not in second.text
        assert "rtsp://camuser" not in second.text

        # Optimistic concurrency update succeeds with matching version, conflicts on stale version
        patched = client.patch(
            f"/api/cameras/{cam['id']}",
            headers=csrf,
            json={"expected_version": 1, "location": "North Plaza", "description": "Updated location"},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["version"] == 2
        assert client.patch(
            f"/api/cameras/{cam['id']}",
            headers=csrf,
            json={"expected_version": 1, "location": "Stale Overwrite"},
        ).status_code == 409

    # Simulate full service restart (clear cached SecurityStore and rebuild FastAPI app)
    sec_mod._store_at.cache_clear()
    reloaded = importlib.reload(app_mod)
    with TestClient(reloaded.create_app(), base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client2:
        _login(client2, "admin-m99b")
        listing = client2.get("/api/cameras")
        assert listing.status_code == 200, listing.text
        body = listing.json()
        assert body["schema_version"] == 1
        assert len(body["cameras"]) == 2
        north = next(c for c in body["cameras"] if c["id"] == cam["id"])
        assert north["version"] == 2
        assert north["location"] == "North Plaza"
        assert north["status"] == "registered"

        filtered_rtsp = client2.get("/api/cameras", params={"kind": "rtsp", "status": "disabled", "search": "Perimeter"}).json()
        assert [c["id"] for c in filtered_rtsp["cameras"]] == [second.json()["id"]]


def test_camera_rbac_ownership_isolation_ssrf_and_credential_redaction(
    camera_api: TestClient,
) -> None:
    """Enforce admin-only inventory writes, operator control scope, viewer read-only, and SSRF guards."""
    assert camera_api.get("/api/cameras").status_code == 401

    admin_csrf = _login(camera_api, "admin-m99b")
    # Reject arbitrary un-enrolled RTSP/HTTP URL or path traversal as source_id
    assert camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Bad SSRF", "source_id": "rtsp://169.254.169.254/latest"},
    ).status_code == 422
    assert camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Invalid Cfg", "source_id": "gate_a.mp4", "config": {"sampling": "adaptive", "experimental_notifications": True}},
    ).status_code == 422

    cam_a = camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Op A Cam", "source_id": "gate_a.mp4", "owner_username": "operator-a"},
    ).json()
    cam_b = camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Op B Cam", "source_id": "gate_b.mp4", "owner_username": "operator-b"},
    ).json()
    cam_v = camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Viewer A Cam", "source_id": "rtsp_secret", "owner_username": "viewer-a"},
    ).json()

    # Operator-A can see/test their own camera, gets 404 on B, and 403 on admin inventory CRUD
    op_a_csrf = _login(camera_api, "operator-a")
    op_a_list = camera_api.get("/api/cameras").json()["cameras"]
    assert [c["id"] for c in op_a_list] == [cam_a["id"]]
    assert camera_api.get(f"/api/cameras/{cam_b['id']}").status_code == 404
    assert camera_api.post(f"/api/cameras/{cam_b['id']}/test", headers=op_a_csrf).status_code == 404
    assert camera_api.post("/api/cameras", headers=op_a_csrf, json={"display_name": "X", "source_id": "gate_a.mp4"}).status_code == 403
    assert camera_api.patch(f"/api/cameras/{cam_a['id']}", headers=op_a_csrf, json={"location": "Hack"}).status_code == 403
    assert camera_api.delete(f"/api/cameras/{cam_a['id']}", headers=op_a_csrf).status_code == 403
    assert camera_api.post(f"/api/cameras/{cam_a['id']}/test", headers=op_a_csrf).status_code == 200

    # Viewer-A can only read their own camera without host admin diagnostics, and cannot control or test
    viewer_csrf = _login(camera_api, "viewer-a")
    v_res = camera_api.get("/api/cameras")
    assert v_res.status_code == 200
    assert [c["id"] for c in v_res.json()["cameras"]] == [cam_v["id"]]
    assert "SuperSecretPass99" not in v_res.text
    assert v_res.json()["resources"] is None
    assert camera_api.get(f"/api/cameras/{cam_a['id']}").status_code == 404
    assert camera_api.post(f"/api/cameras/{cam_v['id']}/test", headers=viewer_csrf).status_code == 403
    assert camera_api.post(f"/api/cameras/{cam_v['id']}/start", headers=viewer_csrf).status_code == 403


def test_connection_test_isolation_bounded_concurrency_and_redaction(
    camera_api: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connection tests do not touch inference admission, interrupt active cameras, or leak locators/creds."""
    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.live.connection_test as test_mod

    admin_csrf = _login(camera_api, "admin-m99b")
    cam_replay = camera_api.post(
        "/api/cameras", headers=admin_csrf, json={"display_name": "Replay Probe", "source_id": "gate_a.mp4"},
    ).json()
    cam_rtsp = camera_api.post(
        "/api/cameras", headers=admin_csrf, json={"display_name": "RTSP Probe", "source_id": "rtsp_secret"},
    ).json()
    cam_disabled = camera_api.post(
        "/api/cameras", headers=admin_csrf, json={"display_name": "Disabled", "source_id": "gate_b.mp4", "enabled": False},
    ).json()

    assert camera_api.post(f"/api/cameras/{cam_disabled['id']}/test", headers=admin_csrf).status_code == 409

    # Real replay connection test reports dimensions/FPS and never consumes admission slot or leaks path
    res = camera_api.post(f"/api/cameras/{cam_replay['id']}/test", headers=admin_csrf)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ok"] is True
    assert body["reachable"] is True
    assert body["width"] == 96 and body["height"] == 72
    assert "replays" not in res.text
    assert live_mod.inference_admission.live_active() is False

    # RTSP test cleans up NetworkInlet reliably on timeout/failure without leaking credentials
    closed = threading.Event()
    real_inlet_cls = test_mod.NetworkInlet

    class _TrackedInlet(real_inlet_cls):  # type: ignore[misc, valid-type]
        def close(self) -> None:
            closed.set()
            super().close()

    monkeypatch.setattr(test_mod, "NetworkInlet", _TrackedInlet)

    def _timeout_run(*args: object, **kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd="ffprobe", timeout=1.0)

    monkeypatch.setattr(test_mod.subprocess, "run", _timeout_run)
    rtsp_res = camera_api.post(f"/api/cameras/{cam_rtsp['id']}/test", headers=admin_csrf)
    assert rtsp_res.status_code == 200
    rtsp_body = rtsp_res.json()
    assert rtsp_body["ok"] is False
    assert rtsp_body["reachable"] is False
    assert "SuperSecretPass99" not in rtsp_res.text
    assert closed.is_set()


def test_camera_lifecycle_active_conflict_recording_preservation_and_capacity_bounds(
    camera_env: dict[str, Path], camera_api: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real start/pause/resume/reconnect/stop, active edit/delete blocks, recording preservation, and capacity."""
    import crowdflow_dna.measurement.counter as counter_mod
    import crowdflow_dna.pipeline as pipe_mod

    class _StubDetector:
        device = "cpu"
        model_path = "yolov8s.pt"
        imgsz = 640

    class _StubPipeline:
        def __init__(self, **kwargs: object) -> None:
            self._detector = _StubDetector()
            self._density_estimator = None

        def _prepare_analysis(self, metadata: dict[str, object], reasons: list[str], *, live: bool = True) -> tuple[object, float]:
            return object(), float(metadata["fps"])

        def _process_frame(self, idx: int, frame: object, graph: object, w: int, h: int, **kwargs: object) -> tuple[object, ...]:
            time.sleep(0.05)
            return (
                frame,
                [],
                counter_mod.FrameCountMeasurement(
                    frame_index=idx, timestamp_s=float(kwargs.get("timestamp_s", 0.0)),
                    raw_detection_count=1, active_track_count=1, unique_ids_to_date=1,
                ),
                {},
                None,
                [],
                None,
                [{"track_id": 1, "x": 20.0, "y": 15.0, "w": 16.0, "h": 36.0, "conf": 0.9}],
            )

    monkeypatch.setattr(pipe_mod, "CrowdFlowPipeline", _StubPipeline)

    admin_csrf = _login(camera_api, "admin-m99b")
    c1 = camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "Gate Alpha",
            "source_id": "gate_a.mp4",
            "config": {"replay_loop": True, "recording": True, "interval": 1, "stale_after_s": 2.0},
        },
    ).json()
    c2 = camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Gate Beta", "source_id": "gate_b.mp4", "config": {"replay_loop": True}},
    ).json()
    c3 = camera_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Gate Gamma", "source_id": "gate_c.mp4"},
    ).json()

    # Start Camera 1 -> transitions to streaming with live diagnostics; default max=1 blocks Camera 2
    started = camera_api.post(f"/api/cameras/{c1['id']}/start", headers=admin_csrf)
    assert started.status_code == 200, started.text
    deadline = time.monotonic() + 8.0
    streaming_cam = None
    while time.monotonic() < deadline:
        cur = camera_api.get(f"/api/cameras/{c1['id']}").json()
        if cur["status"] == "streaming" and cur["diagnostics"]["analyzed_frames"] >= 1:
            streaming_cam = cur
            break
        time.sleep(0.1)
    assert streaming_cam is not None, camera_api.get(f"/api/cameras/{c1['id']}").json()
    assert streaming_cam["diagnostics"]["session_id"] is not None
    assert streaming_cam["diagnostics"]["analyzed_fps"] is not None

    # Default limit max_live=1 enforces admission rejection for Camera 2
    assert camera_api.post(f"/api/cameras/{c2['id']}/start", headers=admin_csrf).status_code == 409

    # Incompatible config/source edits & deletion blocked while active session is running
    assert camera_api.patch(
        f"/api/cameras/{c1['id']}", headers=admin_csrf, json={"source_id": "gate_b.mp4"},
    ).status_code == 409
    assert camera_api.patch(
        f"/api/cameras/{c1['id']}", headers=admin_csrf, json={"enabled": False},
    ).status_code == 409
    assert camera_api.delete(f"/api/cameras/{c1['id']}", headers=admin_csrf).status_code == 409

    # Replay cameras reject pause (409), while RTSP cameras support pause -> resume -> stop; check stale & failed too
    assert camera_api.post(f"/api/cameras/{c1['id']}/pause", headers=admin_csrf).status_code == 409
    assert camera_api.post(f"/api/cameras/{c1['id']}/stop", headers=admin_csrf).status_code == 200
    deadline = time.monotonic() + 5.0
    stopped_cam = None
    while time.monotonic() < deadline:
        cur = camera_api.get(f"/api/cameras/{c1['id']}").json()
        if cur["status"] == "unmonitored" and cur["diagnostics"]["session_state"] == "stopped":
            stopped_cam = cur
            break
        time.sleep(0.1)
    assert stopped_cam is not None, camera_api.get(f"/api/cameras/{c1['id']}").json()
    sid = stopped_cam["last_session_id"]
    assert sid is not None
    assert (camera_env["live"] / sid / "session.json").is_file()

    # Check connecting/paused/stale/failed lifecycle state distinction explicitly
    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.security as sec_mod
    from crowdflow_dna.live.schemas import SessionConfig
    from crowdflow_dna.live.session import LiveSession
    from crowdflow_dna.live.sources import Source

    cam_rtsp = camera_api.post("/api/cameras", headers=admin_csrf, json={"display_name": "RTSP State", "source_id": "rtsp_secret"}).json()
    stub_sess = LiveSession(SessionConfig(source_id="rtsp_secret", stale_after_s=0.5), Source("rtsp_secret", "rtsp", "rtsp://127.0.0.1:19554/stream1"), camera_env["live"], camera_id=cam_rtsp["id"])
    stub_sess._state = "streaming"
    stub_sess._latest = {"observation": 1, "timestamp_s": 0.1, "captured_at": time.time(), "valid": True}
    stub_sess._observation_at = time.perf_counter()
    live_mod._sessions[stub_sess.id] = stub_sess
    sec_mod.security_store().cameras.record_session_state(cam_rtsp["id"], session_id=stub_sess.id)
    assert camera_api.get(f"/api/cameras/{cam_rtsp['id']}").json()["status"] == "streaming"
    stub_sess._observation_at = time.perf_counter() - 2.0  # past stale_after_s
    assert camera_api.get(f"/api/cameras/{cam_rtsp['id']}").json()["status"] == "stale"
    assert camera_api.post(f"/api/cameras/{cam_rtsp['id']}/pause", headers=admin_csrf).json()["status"] == "paused"
    assert camera_api.post(f"/api/cameras/{cam_rtsp['id']}/resume", headers=admin_csrf).json()["status"] == "reconnecting"
    stub_sess._state = "failed"
    stub_sess._resumed.set()
    assert camera_api.get(f"/api/cameras/{cam_rtsp['id']}").json()["status"] == "failed"
    live_mod._sessions.pop(stub_sess.id, None)

    # Delete camera cleanly AFTER stop -> preserved recording & /api/live/sessions/{sid} still exist!
    assert camera_api.delete(f"/api/cameras/{c1['id']}", headers=admin_csrf).status_code == 204
    assert camera_api.get(f"/api/cameras/{c1['id']}").status_code == 404
    assert camera_api.get(f"/api/live/sessions/{sid}").status_code == 200
    assert (camera_env["live"] / sid / "session.json").is_file()

    # Opt-in experimental max=2 allows starting c2 + c3 concurrently while registration stays unlimited
    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")
    assert camera_api.post(f"/api/cameras/{c2['id']}/start", headers=admin_csrf).status_code == 200
    assert camera_api.post(f"/api/cameras/{c3['id']}/start", headers=admin_csrf).status_code == 200
    c4 = camera_api.post("/api/cameras", headers=admin_csrf, json={"display_name": "Gate Delta", "source_id": "gate_a.mp4"}).json()
    assert camera_api.post(f"/api/cameras/{c4['id']}/start", headers=admin_csrf).status_code == 409
    camera_api.post(f"/api/cameras/{c2['id']}/stop", headers=admin_csrf)
    camera_api.post(f"/api/cameras/{c3['id']}/stop", headers=admin_csrf)
