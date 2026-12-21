"""M9.9D Cross-Camera Analytics, Correlation, Coverage & Exports TDD regression suite."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.api.jobs.manager import JobManager, set_job_manager
from crowdflow_dna.api.operational_models import Checkpoint, GeometryChange, Incident, Shape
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


def _install_stub_analyze(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[LiveSession]]:
    """Replace LiveSession._analyze with a fast deterministic stub honoring stop/reconnect."""
    started: dict[str, list[LiveSession]] = {"sessions": []}

    def _stub_analyze(self: LiveSession) -> None:
        started["sessions"].append(self)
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
                "inference_ms": 12.0,
                "scheduler_wait_ms": 1.5,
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
                    self._counters["captured_frames"] = seq + 1
                    self._counters["analyzed_frames"] = seq
                    self._counters["dropped_frames"] = 1 if seq >= 2 else 0
                    self._latest = {
                        "observation": seq,
                        "source_frame_index": seq,
                        "timestamp_s": round(seq * 0.1, 3),
                        "epoch": 1,
                        "captured_at": now_wall,
                        "estimated_count": 4,
                        "active_tracks": 1,
                        "density_map_count": None,
                        "density_mode": "IMAGE_PROXY",
                        "density_status": None,
                        "physical_density_m2": None,
                        "latency_ms": 15.0,
                        "valid": True,
                        "regions": [],
                        "indicators": [],
                        "tracks": [{"track_id": 101, "x": 16.0, "y": 14.0, "w": 18.0, "h": 36.0, "conf": 0.92}],
                    }
                    self._observation_at = time.perf_counter()
                    self._version += 1
                    self._notify_watchers()
            self._stop.wait(0.04)

    monkeypatch.setattr(LiveSession, "_analyze", _stub_analyze)
    return started


def _seed_recorded_session(
    live_root: Path,
    store: Any,
    *,
    camera_id: str,
    owner: str,
    source_id: str,
    source_kind: str,
    started_at: float,
    ended_at: float,
    final_state: str = "stopped",
    recording_enabled: bool = True,
    observations: list[dict[str, Any]] | None = None,
    session_events: list[dict[str, Any]] | None = None,
    captured_frames: int = 12,
    analyzed_frames: int = 4,
    dropped_frames: int = 0,
    reconnect_count: int = 0,
    gap_reset_s: float = 2.0,
) -> str:
    """Create a realistic persisted live artifact, session.json/observations.jsonl, and session history row."""
    session_id = str(uuid4())
    store.claim("live", session_id, owner)

    if recording_enabled:
        sess_dir = live_root / session_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        obs_rows = observations or []
        (sess_dir / "observations.jsonl").write_text(
            "\n".join(json.dumps(row) for row in obs_rows) + ("\n" if obs_rows else ""),
            encoding="utf-8",
        )
        sess_payload = {
            "id": session_id,
            "camera_id": camera_id,
            "state": final_state,
            "created_at": started_at,
            "source": {"id": source_id, "kind": source_kind},
            "config": {"recording": True, "gap_reset_s": gap_reset_s, "stale_after_s": 1.0},
            "metadata": {"source_fps": 25.0, "timestamp_origin": "frame_receipt"},
            "metrics": {
                "captured_frames": captured_frames,
                "analyzed_frames": analyzed_frames,
                "analyzed_fps": 8.0,
                "dropped_frames": dropped_frames,
            },
            "events": session_events or [],
            "recording": {"enabled": True, "exports_ready": True, "dropped": 0},
        }
        (sess_dir / "session.json").write_text(json.dumps(sess_payload), encoding="utf-8")

    with store._connect() as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(camera_session_history)").fetchall()}
        assert cols, "camera_session_history table must exist"
        payload: dict[str, Any] = {
            "session_id": session_id,
            "camera_id": camera_id,
            "owner_username": owner,
            "source_id": source_id,
            "source_kind": source_kind,
            "started_at": started_at,
            "ended_at": ended_at,
            "final_state": final_state,
            "recording_enabled": int(recording_enabled),
            "captured_frames": captured_frames,
            "analyzed_frames": analyzed_frames,
            "dropped_frames": dropped_frames,
            "reconnect_count": reconnect_count,
            "analyzed_fps": 8.0 if analyzed_frames else None,
            "source_fps": 25.0,
            "events_json": json.dumps(session_events or []),
        }
        insert_cols = [col for col in payload if col in cols]
        placeholders = ", ".join("?" for _ in insert_cols)
        conn.execute(
            f"INSERT INTO camera_session_history ({', '.join(insert_cols)}) VALUES ({placeholders})",
            tuple(payload[col] for col in insert_cols),
        )
    return session_id


def _seed_incident(
    store: Any,
    *,
    kind: str,
    artifact: str,
    author: str,
    incident_type: str,
    shape_name: str,
    created_at: float,
    note: str = "",
) -> str:
    """Persist a real operational geometry revision, run, and incident via OperationalStore."""
    ops = store.operations
    latest = ops.latest(kind, artifact)
    if latest is None:
        shape_id = str(uuid4())
        latest = ops.revise(
            kind,
            artifact,
            author,
            GeometryChange(
                expected_revision=None,
                shapes=[
                    Shape(
                        id=shape_id,
                        kind="zone",
                        name=shape_name,
                        points=[[0.1, 0.1], [0.9, 0.1], [0.8, 0.8], [0.2, 0.8]],
                        capacity=2,
                        restricted=False,
                    )
                ],
            ),
        )
    else:
        shape_id = latest["shapes"][0]["id"]

    incident_id = str(uuid4())
    run_id = str(uuid4())
    inc = Incident(
        id=incident_id,
        type=incident_type,
        time=1.5,
        frame=10,
        epoch=1,
        shape_id=None if incident_type == "Bookmark" else shape_id,
        track=7,
    )
    ops.checkpoint(
        kind,
        artifact,
        author,
        Checkpoint(
            revision=latest["revision"],
            run_id=run_id,
            serial=1,
            first_time=1.0,
            last_time=2.0,
            clock="source" if kind == "job" else "session",
            metrics=[],
            incidents=[inc],
        ),
    )
    with store._connect() as conn:
        conn.execute(
            "UPDATE ops_incidents SET created_at=? WHERE kind=? AND artifact=? AND id=?",
            (created_at, kind, artifact, incident_id),
        )
    if note:
        ops.change_incident(kind, artifact, incident_id, author, note=note)
    return incident_id


def _collect_keys(payload: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.add(str(key))
            keys.update(_collect_keys(value))
    elif isinstance(payload, list):
        for item in payload:
            keys.update(_collect_keys(item))
    return keys


@pytest.fixture()
def cross_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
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
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(jobs_root))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")
    monkeypatch.setenv(
        "CROWDDNA_LIVE_SOURCES",
        json.dumps(
            {
                "rtsp_secret": {
                    "kind": "rtsp",
                    "input": "rtsp://camuser:SuperSecretM99D@127.0.0.1:19554/stream1",
                    "width": 640,
                    "height": 360,
                    "fps": 25,
                },
                "usb_cam_1": {
                    "kind": "webcam",
                    "input": "Integrated Camera" if sys.platform == "win32" else "/dev/video0",
                    "width": 640,
                    "height": 480,
                    "fps": 15,
                },
            }
        ),
    )
    monkeypatch.setenv("CROWDDNA_MAX_LIVE_SESSIONS", "2")

    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.security as sec_mod
    import crowdflow_dna.live.admission as adm_mod
    import crowdflow_dna.live.session as sess_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m99d", "admin", _PASSWORD, bootstrap=True)
    store.create_user("operator-a", "operator", _PASSWORD, actor="admin-m99d")
    store.create_user("operator-b", "operator", _PASSWORD, actor="admin-m99d")
    store.create_user("viewer-a", "viewer", _PASSWORD, actor="admin-m99d")

    adm = adm_mod.InferenceAdmission()
    monkeypatch.setattr(live_mod, "inference_admission", adm)
    monkeypatch.setattr(sess_mod, "inference_admission", adm)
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
            "jobs": jobs_root,
            "store": store,
        }
    finally:
        live_mod.stop_live_sessions()
        live_mod._sessions.clear()
        manager.shutdown()
        set_job_manager(None)
        sec_mod._store_at.cache_clear()


@pytest.fixture()
def cross_api(cross_env: dict[str, Any]) -> Iterator[TestClient]:
    import crowdflow_dna.api.app as app_mod

    app = app_mod.create_app()
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        yield client


def test_cross_camera_auth_loopback_and_rbac_isolation(
    cross_env: dict[str, Any], cross_api: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce 401 unauthenticated, 403 non-local host/peer, and strict RBAC ownership isolation."""
    import crowdflow_dna.api.app as app_mod

    endpoints = [
        ("/api/cross-camera/events", {}),
        ("/api/cross-camera/correlations", {}),
        ("/api/cross-camera/coverage", {}),
        ("/api/cross-camera/export", {"format": "csv"}),
        ("/api/cross-camera/export", {"format": "json"}),
    ]
    for path, params in endpoints:
        assert cross_api.get(path, params=params).status_code == 401

    admin_csrf = _login(cross_api, "admin-m99d")
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "remote.example")
    for path, params in endpoints:
        res = cross_api.get(path, params=params, headers={"Host": "remote.example"})
        assert res.status_code == 403, f"Expected 403 for non-local host on {path}, got {res.status_code}: {res.text}"
    monkeypatch.delenv("CROWDDNA_TRUSTED_HOSTS", raising=False)

    with TestClient(app_mod.create_app(), base_url="http://127.0.0.1:8000", client=("192.0.2.10", 50000)) as remote_peer:
        _login(remote_peer, "admin-m99d")
        for path, params in endpoints:
            assert remote_peer.get(path, params=params).status_code == 403

    cam_a = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "Alpha Gate A",
            "source_id": "gate_a.mp4",
            "location": "Shared Concourse",
            "tags": ["entry"],
            "owner_username": "operator-a",
            "config": {"recording": True},
        },
    ).json()
    cam_b = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "Beta Gate B",
            "source_id": "gate_b.mp4",
            "location": "Shared Concourse",
            "tags": ["entry"],
            "owner_username": "operator-b",
            "config": {"recording": True},
        },
    ).json()
    cam_v = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "Viewer Wing V",
            "source_id": "gate_c.mp4",
            "location": "West Wing",
            "tags": ["west"],
            "owner_username": "viewer-a",
            "config": {"recording": True},
        },
    ).json()

    store = cross_env["store"]
    live_root: Path = cross_env["live"]
    t0 = 1_760_000_000.0
    sess_a = _seed_recorded_session(
        live_root, store,
        camera_id=cam_a["id"], owner="operator-a", source_id="gate_a.mp4", source_kind="replay",
        started_at=t0 - 10, ended_at=t0 + 20,
        observations=[{"observation": 1, "epoch": 1, "timestamp_s": 0.5, "captured_at": t0, "fresh": True, "valid": True}],
    )
    sess_b = _seed_recorded_session(
        live_root, store,
        camera_id=cam_b["id"], owner="operator-b", source_id="gate_b.mp4", source_kind="replay",
        started_at=t0 - 10, ended_at=t0 + 20,
        observations=[{"observation": 1, "epoch": 1, "timestamp_s": 0.5, "captured_at": t0 + 1.0, "fresh": True, "valid": True}],
    )
    sess_v = _seed_recorded_session(
        live_root, store,
        camera_id=cam_v["id"], owner="viewer-a", source_id="gate_c.mp4", source_kind="replay",
        started_at=t0 - 10, ended_at=t0 + 20,
        observations=[{"observation": 1, "epoch": 1, "timestamp_s": 0.5, "captured_at": t0 + 2.0, "fresh": True, "valid": True}],
    )

    _seed_incident(store, kind="live", artifact=sess_a, author="operator-a", incident_type="Capacity exceeded", shape_name="Zone Alpha", created_at=t0 + 0.5, note="Owner A alert")
    _seed_incident(store, kind="live", artifact=sess_b, author="operator-b", incident_type="Capacity exceeded", shape_name="Zone Beta", created_at=t0 + 1.5, note="Owner B alert")
    _seed_incident(store, kind="live", artifact=sess_v, author="viewer-a", incident_type="Capacity exceeded", shape_name="Zone Viewer", created_at=t0 + 2.5, note="Viewer V alert")

    job_a = str(uuid4())
    job_b = str(uuid4())
    store.claim("job", job_a, "operator-a")
    store.claim("job", job_b, "operator-b")
    _seed_incident(store, kind="job", artifact=job_a, author="operator-a", incident_type="Bookmark", shape_name="Job Alpha", created_at=t0 + 3.0)
    _seed_incident(store, kind="job", artifact=job_b, author="operator-b", incident_type="Bookmark", shape_name="Job Beta", created_at=t0 + 3.5)

    # Operator A sees ONLY Camera A & Artifact A
    _login(cross_api, "operator-a")
    cov_a = cross_api.get("/api/cross-camera/coverage").json()
    assert [c["camera_id"] for c in cov_a["cameras"]] == [cam_a["id"]]

    ev_a = cross_api.get("/api/cross-camera/events")
    assert ev_a.status_code == 200
    assert cam_a["id"] in ev_a.text or sess_a in ev_a.text
    for forbidden in (cam_b["id"], "Beta Gate B", sess_b, job_b, "Owner B alert", cam_v["id"], "Viewer Wing V", sess_v):
        assert forbidden not in ev_a.text

    corr_a = cross_api.get("/api/cross-camera/correlations", params={"window_s": 10})
    assert corr_a.status_code == 200
    assert corr_a.json()["groups"] == []
    assert cam_b["id"] not in corr_a.text
    assert cam_v["id"] not in corr_a.text

    for fmt in ("json", "csv"):
        exp_a = cross_api.get("/api/cross-camera/export", params={"format": fmt})
        assert exp_a.status_code == 200
        assert cam_a["id"] in exp_a.text
        for forbidden in (cam_b["id"], "Beta Gate B", sess_b, job_b, cam_v["id"], "Viewer Wing V"):
            assert forbidden not in exp_a.text

    # Viewer A sees ONLY Viewer A camera & artifact
    _login(cross_api, "viewer-a")
    cov_v = cross_api.get("/api/cross-camera/coverage").json()
    assert [c["camera_id"] for c in cov_v["cameras"]] == [cam_v["id"]]
    ev_v = cross_api.get("/api/cross-camera/events")
    assert ev_v.status_code == 200
    for forbidden in (cam_a["id"], "Alpha Gate A", sess_a, job_a, cam_b["id"], "Beta Gate B", sess_b, job_b):
        assert forbidden not in ev_v.text
    for fmt in ("json", "csv"):
        exp_v = cross_api.get("/api/cross-camera/export", params={"format": fmt})
        assert exp_v.status_code == 200
        assert cam_v["id"] in exp_v.text
        assert cam_a["id"] not in exp_v.text and cam_b["id"] not in exp_v.text

    # Admin sees all cameras, artifacts, and cross-camera correlations spanning A + B
    _login(cross_api, "admin-m99d")
    cov_admin = cross_api.get("/api/cross-camera/coverage").json()
    assert {c["camera_id"] for c in cov_admin["cameras"]} == {cam_a["id"], cam_b["id"], cam_v["id"]}
    corr_admin = cross_api.get("/api/cross-camera/correlations", params={"window_s": 10}).json()
    assert len(corr_admin["groups"]) >= 1
    assert any({cam_a["id"], cam_b["id"]}.issubset(set(g["camera_ids"])) for g in corr_admin["groups"])


def test_camera_session_history_persistence_accumulation_and_deleted_camera(
    cross_env: dict[str, Any], cross_api: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist unrecorded camera sessions, accumulate consecutive sessions, and preserve deleted camera coverage."""
    _install_stub_analyze(monkeypatch)
    admin_csrf = _login(cross_api, "admin-m99d")

    cam = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "Unrecorded North Lane",
            "source_id": "gate_a.mp4",
            "location": "North Entry",
            "tags": ["unrecorded"],
            "config": {"recording": False, "replay_loop": True, "interval": 1, "stale_after_s": 2.0},
        },
    ).json()

    window_start = time.time() - 5.0

    # Session 1 (recording=False, with reconnect)
    assert cross_api.post(f"/api/cameras/{cam['id']}/start", headers=admin_csrf).status_code == 200
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = cross_api.get(f"/api/cameras/{cam['id']}").json()
        if cur["status"] == "streaming" and cur["diagnostics"]["analyzed_frames"] >= 2:
            break
        time.sleep(0.05)
    else:
        pytest.fail("Camera session 1 never reached streaming with >=2 analyzed frames")

    assert cross_api.post(f"/api/cameras/{cam['id']}/reconnect", headers=admin_csrf).status_code == 200
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = cross_api.get(f"/api/cameras/{cam['id']}").json()
        if cur["status"] == "streaming" and cur["diagnostics"]["analyzed_frames"] >= 4:
            break
        time.sleep(0.05)
    assert cross_api.post(f"/api/cameras/{cam['id']}/stop", headers=admin_csrf).status_code == 200

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = cross_api.get(f"/api/cameras/{cam['id']}").json()
        if cur["status"] == "unmonitored" and cur["diagnostics"]["session_state"] == "stopped":
            break
        time.sleep(0.05)
    sess1_id = cur["last_session_id"]
    assert sess1_id is not None
    assert not (cross_env["live"] / sess1_id).exists()

    # Verify SQLite camera_session_history row persisted for unrecorded session 1
    with sqlite3.connect(cross_env["db"]) as conn:
        conn.row_factory = sqlite3.Row
        rows1 = conn.execute(
            "SELECT * FROM camera_session_history WHERE camera_id=? ORDER BY started_at ASC",
            (cam["id"],),
        ).fetchall()
    assert len(rows1) == 1
    row1 = dict(rows1[0])
    assert row1["session_id"] == sess1_id
    assert row1["started_at"] is not None and row1["ended_at"] >= row1["started_at"]
    assert row1["final_state"] == "stopped"
    assert int(row1["captured_frames"]) >= 2
    assert int(row1["analyzed_frames"]) >= 2
    assert int(row1["dropped_frames"]) >= 0
    assert int(row1["reconnect_count"]) >= 1

    # Session 2 (recording=False, consecutive session on same camera)
    assert cross_api.post(f"/api/cameras/{cam['id']}/start", headers=admin_csrf).status_code == 200
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur2 = cross_api.get(f"/api/cameras/{cam['id']}").json()
        if cur2["status"] == "streaming" and cur2["diagnostics"]["analyzed_frames"] >= 2:
            break
        time.sleep(0.05)
    assert cross_api.post(f"/api/cameras/{cam['id']}/stop", headers=admin_csrf).status_code == 200
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur2 = cross_api.get(f"/api/cameras/{cam['id']}").json()
        if cur2["status"] == "unmonitored" and cur2["diagnostics"]["session_state"] == "stopped":
            break
        time.sleep(0.05)
    sess2_id = cur2["last_session_id"]
    assert sess2_id is not None and sess2_id != sess1_id

    window_end = time.time() + 5.0

    with sqlite3.connect(cross_env["db"]) as conn:
        conn.row_factory = sqlite3.Row
        rows2 = conn.execute(
            "SELECT * FROM camera_session_history WHERE camera_id=? ORDER BY started_at ASC",
            (cam["id"],),
        ).fetchall()
    assert len(rows2) == 2
    expected_total_analyzed = sum(int(r["analyzed_frames"]) for r in rows2)

    cov = cross_api.get(
        "/api/cross-camera/coverage",
        params={"start_at": window_start, "end_at": window_end},
    )
    assert cov.status_code == 200, cov.text
    cam_cov = next(c for c in cov.json()["cameras"] if c["camera_id"] == cam["id"])
    assert cam_cov["session_count"] == 2
    assert cam_cov["analyzed_frames"] == expected_total_analyzed
    reconnects = cam_cov.get("reconnect_count", cam_cov.get("reconnect_events", 0))
    assert reconnects >= 1

    ev = cross_api.get(
        "/api/cross-camera/events",
        params={"camera_ids": cam["id"], "start_at": window_start, "end_at": window_end},
    )
    assert ev.status_code == 200, ev.text
    ev_session_ids = {item.get("artifact_id") for item in ev.json()["events"]}
    assert sess1_id in ev_session_ids and sess2_id in ev_session_ids

    # Delete inactive camera -> coverage & events preserve historical session without crashing
    assert cross_api.delete(f"/api/cameras/{cam['id']}", headers=admin_csrf).status_code == 204
    cov_after = cross_api.get(
        "/api/cross-camera/coverage",
        params={"start_at": window_start, "end_at": window_end},
    )
    assert cov_after.status_code == 200
    deleted_cov = next(c for c in cov_after.json()["cameras"] if c["camera_id"] == cam["id"])
    assert deleted_cov["camera_deleted"] is True
    deleted_label = deleted_cov.get("display_name") or deleted_cov.get("camera_name") or ""
    assert isinstance(deleted_label, str) and len(deleted_label.strip()) > 0
    assert deleted_cov["session_count"] == 2

    ev_after = cross_api.get(
        "/api/cross-camera/events",
        params={"start_at": window_start, "end_at": window_end},
    )
    assert ev_after.status_code == 200
    deleted_events = [e for e in ev_after.json()["events"] if e.get("camera_id") == cam["id"]]
    assert len(deleted_events) >= 1
    assert all(e.get("camera_deleted") is True for e in deleted_events)


def test_unified_timeline_filtering_and_webcam_monitoring_url(
    cross_env: dict[str, Any], cross_api: TestClient,
) -> None:
    """Consolidate ops_incidents, lifecycle, and indicator events with full filters and webcam->local URL normalization."""
    admin_csrf = _login(cross_api, "admin-m99d")
    cam_rtsp = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "North RTSP", "source_id": "rtsp_secret", "location": "North", "tags": ["north"], "owner_username": "operator-a", "config": {"recording": True}},
    ).json()
    cam_replay = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Plaza Replay", "source_id": "gate_a.mp4", "location": "Plaza", "tags": ["plaza"], "owner_username": "operator-a", "config": {"recording": True}},
    ).json()
    cam_webcam = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Kiosk USB", "source_id": "usb_cam_1", "location": "Kiosk", "tags": ["kiosk"], "owner_username": "operator-a", "config": {"recording": True}},
    ).json()

    store = cross_env["store"]
    live_root: Path = cross_env["live"]
    t0 = 1_760_001_000.0

    sess_rtsp = _seed_recorded_session(
        live_root, store,
        camera_id=cam_rtsp["id"], owner="operator-a", source_id="rtsp_secret", source_kind="rtsp",
        started_at=t0 - 10, ended_at=t0 + 20, final_state="failed",
        session_events=[{"type": "session", "state": "failed", "at": t0 + 1.0, "detail": "RTSP stream dropped"}],
    )
    sess_replay = _seed_recorded_session(
        live_root, store,
        camera_id=cam_replay["id"], owner="operator-a", source_id="gate_a.mp4", source_kind="replay",
        started_at=t0 + 30, ended_at=t0 + 60, final_state="stopped",
        observations=[
            {
                "observation": 1,
                "epoch": 1,
                "timestamp_s": 1.0,
                "captured_at": t0 + 40.0,
                "fresh": True,
                "valid": True,
                "events": [
                    {
                        "type": "experimental_crowd_observation",
                        "timestamp_s": 1.0,
                        "captured_at": t0 + 40.0,
                        "observation_age_ms": 22.0,
                        "indicator": {
                            "region_id": "global",
                            "indicator_id": "high_local_occupancy",
                            "name": "High Local Occupancy",
                            "state": "HIGH",
                        },
                        "limitation": "Experimental observation. Independent behavioral validation is pending.",
                    }
                ],
            }
        ],
        session_events=[{"type": "session", "state": "streaming", "at": t0 + 31.0, "detail": None}],
    )
    sess_webcam = _seed_recorded_session(
        live_root, store,
        camera_id=cam_webcam["id"], owner="operator-a", source_id="usb_cam_1", source_kind="webcam",
        started_at=t0 + 70, ended_at=t0 + 90, final_state="stopped",
        session_events=[{"type": "session", "state": "streaming", "at": t0 + 72.0, "detail": None}],
    )

    _seed_incident(
        store, kind="live", artifact=sess_rtsp, author="operator-a",
        incident_type="Capacity exceeded", shape_name="North Turnstile", created_at=t0 + 2.0, note="turnstile surge",
    )
    _seed_incident(
        store, kind="live", artifact=sess_webcam, author="operator-a",
        incident_type="Bookmark", shape_name="Kiosk Bookmark", created_at=t0 + 75.0, note="kiosk calibration check",
    )

    _login(cross_api, "operator-a")
    all_res = cross_api.get("/api/cross-camera/events", params={"start_at": t0 - 20, "end_at": t0 + 120})
    assert all_res.status_code == 200, all_res.text
    events = all_res.json()["events"]

    # Consolidates all three event classes: ops_incidents, session lifecycle, experimental indicator
    assert any(e.get("artifact_id") == sess_replay for e in events)
    assert any("Capacity exceeded" in json.dumps(e) or "North Turnstile" in json.dumps(e) for e in events)
    assert any("High Local Occupancy" in json.dumps(e) or "experimental" in json.dumps(e).lower() for e in events)
    assert any("failed" in json.dumps(e).lower() or "streaming" in json.dumps(e).lower() for e in events)

    # Webcam monitoring_url normalizes webcam -> local
    webcam_events = [e for e in events if e.get("camera_id") == cam_webcam["id"]]
    assert len(webcam_events) >= 1
    webcam_urls = [
        (e.get("drilldown") or {}).get("monitoring_url") or e.get("monitoring_url") or ""
        for e in webcam_events
    ]
    assert all(url.startswith(f"/monitoring?source=local&session={sess_webcam}") for url in webcam_urls)
    assert all("source=webcam" not in url for url in webcam_urls)

    # Filter by camera_ids
    only_replay = cross_api.get("/api/cross-camera/events", params={"camera_ids": cam_replay["id"]}).json()["events"]
    assert len(only_replay) >= 1
    assert all(e["camera_id"] == cam_replay["id"] for e in only_replay)

    # Filter by source_kind
    only_rtsp = cross_api.get("/api/cross-camera/events", params={"source_kind": "rtsp"}).json()["events"]
    assert len(only_rtsp) >= 1
    assert all(e.get("source_kind") == "rtsp" or e.get("camera_id") == cam_rtsp["id"] for e in only_rtsp)

    # Filter by search
    search_hits = cross_api.get("/api/cross-camera/events", params={"search": "kiosk calibration check"}).json()["events"]
    assert len(search_hits) >= 1
    assert all(e["camera_id"] == cam_webcam["id"] for e in search_hits)

    # Filter by [start_at, end_at]
    windowed = cross_api.get(
        "/api/cross-camera/events",
        params={"start_at": t0 + 35, "end_at": t0 + 45},
    ).json()["events"]
    assert len(windowed) >= 1
    for item in windowed:
        ts = item.get("occurred_at_unix") or item.get("occurred_at") or item.get("timestamp") or item.get("created_at")
        assert t0 + 35 <= float(ts) <= t0 + 45

    # Filter by severity and category using observed distinct labels
    severities = {e["severity"] for e in events}
    categories = {e["category"] for e in events}
    assert len(severities) >= 2
    assert len(categories) >= 2
    target_sev = next(iter(severities))
    sev_filtered = cross_api.get("/api/cross-camera/events", params={"severity": target_sev}).json()["events"]
    assert len(sev_filtered) >= 1
    assert all(e["severity"] == target_sev for e in sev_filtered)

    target_cat = next(iter(categories))
    cat_filtered = cross_api.get("/api/cross-camera/events", params={"category": target_cat}).json()["events"]
    assert len(cat_filtered) >= 1
    assert all(e["category"] == target_cat for e in cat_filtered)


def test_rule_based_cross_camera_temporal_correlation(
    cross_env: dict[str, Any], cross_api: TestClient,
) -> None:
    """Verify R1/R2/R3 rules, single-camera exclusion, offline job exclusion, and epistemic classification."""
    admin_csrf = _login(cross_api, "admin-m99d")
    cam_1 = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "North Gate 1", "source_id": "gate_a.mp4", "location": "North Concourse", "tags": ["entry", "north"], "config": {"recording": True}},
    ).json()
    cam_2 = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "North Gate 2", "source_id": "gate_b.mp4", "location": "North Concourse", "tags": ["entry"], "config": {"recording": True}},
    ).json()
    cam_3 = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "South Dock 3", "source_id": "gate_c.mp4", "location": "South Dock", "tags": ["loading"], "config": {"recording": True}},
    ).json()

    store = cross_env["store"]
    live_root: Path = cross_env["live"]
    t0 = 1_760_002_000.0

    # Single camera emitting multiple warnings within window_s MUST NOT emit R1 correlation
    sess_1 = _seed_recorded_session(
        live_root, store,
        camera_id=cam_1["id"], owner="admin-m99d", source_id="gate_a.mp4", source_kind="replay",
        started_at=t0 - 10, ended_at=t0 + 20, final_state="stopped",
        observations=[
            {
                "observation": idx + 1, "epoch": 1, "timestamp_s": float(idx), "captured_at": t0 + idx * 0.5,
                "fresh": True, "valid": True,
                "events": [{"type": "experimental_crowd_observation", "timestamp_s": float(idx), "captured_at": t0 + idx * 0.5, "observation_age_ms": 15.0, "indicator": {"region_id": "global", "indicator_id": "occ", "name": "High Local Occupancy", "state": "HIGH"}}],
            }
            for idx in range(3)
        ],
    )
    single_corr = cross_api.get("/api/cross-camera/correlations", params={"window_s": 10}).json()
    assert not any(g["rule_id"] == "R1_multi_camera_temporal_window" for g in single_corr["groups"])

    # Add cam_2 (shared location/tag with cam_1), cam_3 (distinct location), and offline job incident
    sess_2 = _seed_recorded_session(
        live_root, store,
        camera_id=cam_2["id"], owner="admin-m99d", source_id="gate_b.mp4", source_kind="replay",
        started_at=t0 - 10, ended_at=t0 + 20, final_state="stopped",
        observations=[
            {
                "observation": 1, "epoch": 1, "timestamp_s": 2.0, "captured_at": t0 + 2.0,
                "fresh": True, "valid": True,
                "events": [{"type": "experimental_crowd_observation", "timestamp_s": 2.0, "captured_at": t0 + 2.0, "observation_age_ms": 18.0, "indicator": {"region_id": "global", "indicator_id": "occ", "name": "High Local Occupancy", "state": "CRITICAL"}}],
            }
        ],
    )
    _seed_incident(store, kind="live", artifact=sess_2, author="admin-m99d", incident_type="Capacity exceeded", shape_name="North Zone 2", created_at=t0 + 2.5)
    sess_3 = _seed_recorded_session(
        live_root, store,
        camera_id=cam_3["id"], owner="admin-m99d", source_id="gate_c.mp4", source_kind="replay",
        started_at=t0 - 10, ended_at=t0 + 20, final_state="stopped",
        observations=[
            {
                "observation": 1, "epoch": 1, "timestamp_s": 3.0, "captured_at": t0 + 3.0,
                "fresh": True, "valid": True,
                "events": [{"type": "experimental_crowd_observation", "timestamp_s": 3.0, "captured_at": t0 + 3.0, "observation_age_ms": 20.0, "indicator": {"region_id": "global", "indicator_id": "occ", "name": "High Local Occupancy", "state": "HIGH"}}],
            }
        ],
    )

    # Concurrent stream degradation across cam_1 and cam_3 at t1 = t0 + 100
    t1 = t0 + 100.0
    _seed_recorded_session(
        live_root, store,
        camera_id=cam_1["id"], owner="admin-m99d", source_id="gate_a.mp4", source_kind="replay",
        started_at=t1 - 5, ended_at=t1 + 5, final_state="failed",
        session_events=[{"type": "session", "state": "failed", "at": t1, "detail": "Encoder stall"}],
    )
    _seed_recorded_session(
        live_root, store,
        camera_id=cam_3["id"], owner="admin-m99d", source_id="gate_c.mp4", source_kind="replay",
        started_at=t1 - 5, ended_at=t1 + 5, final_state="reconnecting",
        session_events=[{"type": "session", "state": "reconnecting", "at": t1 + 2.0, "detail": "Frame timeout"}],
    )

    # Offline job incident must be excluded from temporal correlation
    offline_job = str(uuid4())
    store.claim("job", offline_job, "admin-m99d")
    _seed_incident(store, kind="job", artifact=offline_job, author="admin-m99d", incident_type="Capacity exceeded", shape_name="Offline Upload Zone", created_at=t0 + 1.5)

    res = cross_api.get("/api/cross-camera/correlations", params={"window_s": 10})
    assert res.status_code == 200, res.text
    body = res.json()
    groups = body["groups"]
    rule_ids = {g["rule_id"] for g in groups}

    assert "R1_multi_camera_temporal_window" in rule_ids
    assert "R2_location_or_tag_cluster" in rule_ids
    assert "R3_concurrent_stream_degradation" in rule_ids

    for grp in groups:
        assert grp["classification"] == "correlated_temporal_evidence"
        assert grp["classification"] != "confirmed_shared_incident"
        assert len(set(grp["camera_ids"])) >= 2

    r2_groups = [g for g in groups if g["rule_id"] == "R2_location_or_tag_cluster"]
    assert any({cam_1["id"], cam_2["id"]}.issubset(set(g["camera_ids"])) and cam_3["id"] not in g["camera_ids"] for g in r2_groups)

    r3_groups = [g for g in groups if g["rule_id"] == "R3_concurrent_stream_degradation"]
    assert any({cam_1["id"], cam_3["id"]}.issubset(set(g["camera_ids"])) for g in r3_groups)

    assert body["excluded_offline_count"] >= 1
    assert body["clock_provenance_summary"]
    assert offline_job not in json.dumps(groups)
    assert sess_1 and sess_3


def test_coverage_availability_freshness_gaps_and_scientific_prohibitions(
    cross_env: dict[str, Any], cross_api: TestClient,
) -> None:
    """Validate clamped availability respecting created_at, gap detection, unrecorded honesty, and no cross-cam sums."""
    admin_csrf = _login(cross_api, "admin-m99d")
    cam_rec = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Recorded Cam", "source_id": "gate_a.mp4", "config": {"recording": True, "gap_reset_s": 2.0}},
    ).json()
    cam_unrec = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Unrecorded Cam", "source_id": "gate_b.mp4", "config": {"recording": False, "gap_reset_s": 2.0}},
    ).json()

    store = cross_env["store"]
    live_root: Path = cross_env["live"]
    t_base = 1_760_005_000.0
    # Clamp camera.created_at so a wider window [t_base - 1000, t_base + 100] respects created_at = t_base
    with store._connect() as conn:
        conn.execute("UPDATE cameras SET created_at=? WHERE id IN (?, ?)", (t_base, cam_rec["id"], cam_unrec["id"]))

    # Recorded session: 50s monitored within [t_base, t_base + 100], 4 obs (3 fresh, 1 stale) + 4.5s gap + epoch jump
    _seed_recorded_session(
        live_root, store,
        camera_id=cam_rec["id"], owner="admin-m99d", source_id="gate_a.mp4", source_kind="replay",
        started_at=t_base + 10.0, ended_at=t_base + 60.0, final_state="stopped", recording_enabled=True,
        observations=[
            {"observation": 1, "epoch": 1, "timestamp_s": 0.0, "captured_at": t_base + 10.0, "fresh": True, "valid": True},
            {"observation": 2, "epoch": 1, "timestamp_s": 0.5, "captured_at": t_base + 10.5, "fresh": True, "valid": True},
            {"observation": 3, "epoch": 2, "timestamp_s": 5.0, "captured_at": t_base + 15.0, "fresh": True, "valid": True},
            {"observation": 4, "epoch": 2, "timestamp_s": 5.5, "captured_at": t_base + 15.5, "fresh": False, "valid": True},
        ],
    )
    # Unrecorded session: 40s monitored, recording=False -> freshness_pct must remain None
    _seed_recorded_session(
        live_root, store,
        camera_id=cam_unrec["id"], owner="admin-m99d", source_id="gate_b.mp4", source_kind="replay",
        started_at=t_base + 20.0, ended_at=t_base + 60.0, final_state="stopped", recording_enabled=False,
    )

    res = cross_api.get(
        "/api/cross-camera/coverage",
        params={"start_at": t_base - 1000.0, "end_at": t_base + 100.0},
    )
    assert res.status_code == 200, res.text
    payload = res.json()

    # Scientific prohibition: never emit global unique occupancy or summed multi-camera headcounts
    forbidden_fields = {
        "global_unique_occupancy",
        "total_unique_occupancy",
        "multi_camera_headcount",
        "deduplicated_headcount",
        "summed_headcount",
        "global_occupancy",
        "cross_camera_reid",
    }
    assert not (_collect_keys(payload) & forbidden_fields)

    by_id = {c["camera_id"]: c for c in payload["cameras"]}
    rec_row = by_id[cam_rec["id"]]
    unrec_row = by_id[cam_unrec["id"]]

    rec_avail = rec_row.get("observed_availability_pct", rec_row.get("availability_pct"))
    assert rec_avail is not None and 0.0 <= rec_avail <= 100.0
    # 50s monitored out of 100s post-created_at window -> ~50%, never 50/1100 (~4.5%)
    assert rec_avail == pytest.approx(50.0, abs=1.0)
    assert rec_row["observation_gaps"] >= 1
    assert rec_row["max_gap_s"] == pytest.approx(4.5, abs=0.2)
    assert rec_row["freshness_basis"] == "recorded_frame_level"
    assert rec_row["freshness_pct"] == pytest.approx(75.0, abs=0.5)

    unrec_avail = unrec_row.get("observed_availability_pct", unrec_row.get("availability_pct"))
    assert unrec_avail is not None and 0.0 <= unrec_avail <= 100.0
    assert unrec_row["freshness_basis"] == "unavailable_unrecorded"
    assert unrec_row["freshness_pct"] is None


def test_cross_camera_exports_headers_redaction_csv_injection_and_audit(
    cross_env: dict[str, Any], cross_api: TestClient,
) -> None:
    """Enforce no-store attachment headers, CSV formula neutralization, RTSP redaction, and export audit."""
    admin_csrf = _login(cross_api, "admin-m99d")
    cam = cross_api.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "=cmd('calc')",
            "source_id": "rtsp_secret",
            "location": "+1-North",
            "tags": ["-1tag", "@SUM(A1:A2)"],
            "config": {"recording": True},
        },
    ).json()

    store = cross_env["store"]
    t0 = 1_760_009_000.0
    sess_id = _seed_recorded_session(
        cross_env["live"], store,
        camera_id=cam["id"], owner="admin-m99d", source_id="rtsp_secret", source_kind="rtsp",
        started_at=t0 - 10, ended_at=t0 + 10, final_state="stopped",
        observations=[{"observation": 1, "epoch": 1, "timestamp_s": 0.5, "captured_at": t0, "fresh": True, "valid": True}],
    )
    _seed_incident(store, kind="live", artifact=sess_id, author="admin-m99d", incident_type="Bookmark", shape_name="-1Shape", created_at=t0, note="@SUM(1,2)")

    csv_res = cross_api.get("/api/cross-camera/export", params={"format": "csv"})
    assert csv_res.status_code == 200, csv_res.text
    assert "text/csv" in csv_res.headers["content-type"]
    assert "no-store" in csv_res.headers["cache-control"].lower()
    assert "attachment" in csv_res.headers["content-disposition"].lower()
    assert "SuperSecretM99D" not in csv_res.text
    assert "rtsp://camuser" not in csv_res.text

    parsed_rows = list(csv.reader(io.StringIO(csv_res.text)))
    assert len(parsed_rows) >= 2
    flat_cells = [cell for row in parsed_rows for cell in row]
    for dangerous_prefix in ("=cmd", "+1", "-1", "@SUM"):
        assert not any(cell.startswith(dangerous_prefix) for cell in flat_cells), (
            f"Unescaped CSV cell starting with {dangerous_prefix!r} found in {flat_cells}"
        )
        assert any(cell.startswith(f"'{dangerous_prefix}") for cell in flat_cells), (
            f"Expected neutralized cell starting with \"'{dangerous_prefix}\" in {flat_cells}"
        )

    json_res = cross_api.get("/api/cross-camera/export", params={"format": "json"})
    assert json_res.status_code == 200, json_res.text
    assert "application/json" in json_res.headers["content-type"]
    assert "no-store" in json_res.headers["cache-control"].lower()
    assert "attachment" in json_res.headers["content-disposition"].lower()
    assert "SuperSecretM99D" not in json_res.text
    assert "rtsp://camuser" not in json_res.text
    assert isinstance(json_res.json(), dict)

    combined_csv_res = cross_api.get("/api/cross-camera/export", params={"format": "csv", "scope": "combined"})
    assert combined_csv_res.status_code == 200, combined_csv_res.text
    assert "text/csv" in combined_csv_res.headers["content-type"]
    assert "SuperSecretM99D" not in combined_csv_res.text

    combined_json_res = cross_api.get("/api/cross-camera/export", params={"format": "json", "scope": "combined"})
    assert combined_json_res.status_code == 200, combined_json_res.text
    combined_body = combined_json_res.json()
    assert combined_body["scope"] == "combined"
    assert "events" in combined_body and "correlations" in combined_body and "coverage" in combined_body

    with sqlite3.connect(cross_env["db"]) as conn:
        audit_rows = conn.execute(
            "SELECT actor, event, target FROM audit WHERE event='cross_camera_exported'"
        ).fetchall()
    assert len(audit_rows) >= 4
    assert all(row[0] == "admin-m99d" for row in audit_rows)
