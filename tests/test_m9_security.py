"""M9 boundary and recovery acceptance tests."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from io import BytesIO
import json
from pathlib import Path
from socket import socketpair
from threading import Event
from uuid import uuid4

import pytest
from fastapi import Response
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, get_job_manager, set_job_manager
from crowdflow_dna.api.routes import live, operations
from crowdflow_dna.api.routes import generated_reports
from crowdflow_dna.api.schemas.inference import InferenceResultDTO, TimelineEntryDTO, VideoMetadataDTO
from crowdflow_dna.api.security import COOKIE, SecurityStore, security_store
from crowdflow_dna.api.security_cli import backup, restore
from crowdflow_dna.api.spatial_archive import MediaIndex
from crowdflow_dna.ingestion.process_guard import ProcessWatchdog
from crowdflow_dna.live.network import NetworkInlet, validate_endpoint
from crowdflow_dna.spatial.schemas import ImageSize

_PASSWORD = "fixture-only-password-000"


@pytest.fixture
def secured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Provision explicit fixture accounts and an isolated API."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver")
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    mock_replays = tmp_path / "replays"
    mock_replays.mkdir()
    (mock_replays / "sample.mp4").touch()
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(mock_replays))
    monkeypatch.setattr(live, "_is_local", lambda *_: True)
    monkeypatch.setattr(live, "_sessions", {})
    store = security_store()
    store.create_user("admin-test", "admin", _PASSWORD, bootstrap=True)
    store.create_user("operator-a", "operator", _PASSWORD)
    store.create_user("operator-b", "operator", _PASSWORD)
    store.create_user("viewer-test", "viewer", _PASSWORD)
    manager = JobManager(max_workers=1, storage_dir=tmp_path / "jobs")
    set_job_manager(manager)
    try:
        yield TestClient(create_app())
    finally:
        manager.shutdown()
        set_job_manager(None)


def _login(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert response.status_code == 200, response.text
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "samesite=strict" in response.headers["set-cookie"].lower()
    assert "token" not in response.json()
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def test_spatial_recording_requires_ownership_and_retained_evidence(
    secured: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind playback to the archive owner, including after a recording is deleted."""
    recording = str(uuid4())
    root = tmp_path / "recordings" / recording
    root.mkdir(parents=True)
    (root / "recording.mp4").touch()
    (root / "session.json").write_text(json.dumps({
        "config": {"sampling": "fixed", "interval": 3},
        "metadata": {"width": 640, "height": 360},
        "recording": {"exports_ready": True},
    }))
    rows = [
        dict(observation=5, source_frame_index=16, epoch=1, timestamp_s=12.345, tracks=[], valid=True),
        dict(observation=8, source_frame_index=1, epoch=2, timestamp_s=12.470, tracks=[], valid=True),
    ]
    (root / "observations.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    monkeypatch.setattr(operations, "media_index",
                        lambda *_args, **_kwargs: MediaIndex(ImageSize(width=640, height=360), (0, 125_000)))
    security_store().claim("live", recording, "operator-a")
    url = f"/api/operations/live/{recording}/spatial"
    assert secured.get(url).status_code == 401
    _login(secured, "operator-b")
    assert secured.get(url).status_code == 404
    auth = _login(secured, "operator-a")
    with monkeypatch.context() as remote:
        remote.setattr(live, "_is_local", lambda *_: False)
        assert secured.get(url).status_code == 403
    response = secured.get(url)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert [(f["media_us"], f["sequence"], f["observation"]["epoch"]) for f in response.json()["frames"]] == [
        (0, 5, 1), (125_000, 8, 2),
    ]
    assert secured.delete(f"/api/live/sessions/{recording}/recording", headers=auth).status_code == 204
    assert secured.get(url).status_code == 404


def test_scene_layout_persists_under_artifact_access_without_measurement_changes(secured: TestClient) -> None:
    """Protect visual geometry with the artifact lifecycle, role and revision checks."""
    artifact = str(uuid4())
    store = security_store()
    store.claim("job", artifact, "operator-a")
    url = f"/api/operations/job/{artifact}/scene-layout"
    assert secured.get(url).status_code == 401
    _login(secured, "operator-b")
    assert secured.get(url).status_code == 404
    auth = _login(secured, "operator-a")
    assert secured.get(url).json() is None
    area = {
        "id": str(uuid4()), "name": "Walkway", "kind": "path", "zone": True,
        "points": [[.1, .2], [.8, .2], [.7, .8], [.2, .8]],
    }
    change = {"expected_revision": None, "title": "Concourse", "areas": [area]}
    assert secured.put(url, json=change).status_code == 403
    response = secured.put(url, headers=auth, json=change)
    assert response.status_code == 200
    assert response.json()["revision"] == 1
    assert secured.put(url, headers=auth, json=change).json() == response.json()
    assert secured.put(url, headers=auth, json=change | {"title": "Stale revision"}).status_code == 409
    invalid = area | {"points": [[.1, .2], [.7, .8], [.8, .2], [.2, .8]]}
    assert secured.put(url, headers=auth, json=change | {"areas": [invalid]}).status_code == 422
    assert SecurityStore(store.path).operations.scene_layout("job", artifact) == response.json()
    assert store.operations.latest("job", artifact) is None
    viewer_artifact = str(uuid4())
    store.claim("job", viewer_artifact, "viewer-test")
    viewer = _login(secured, "viewer-test")
    assert secured.put(f"/api/operations/job/{viewer_artifact}/scene-layout", headers=viewer, json=change).status_code == 403
    store.remove_artifact("job", artifact, "operator-a", "test_purge")
    assert store.operations.scene_layout("job", artifact) is None


def test_real_session_role_ownership_and_revocation(secured: TestClient) -> None:
    """Require identity and CSRF on HTTP and ownership on HTTP and WebSockets."""
    assert secured.get("/api/live/sessions").status_code == 401
    assert secured.get("/health/live").status_code == 200
    headers = _login(secured, "operator-a")
    assert secured.get("/system/diagnostics").status_code == 200
    payload = {"source_id": "sample.mp4"}
    assert secured.post("/api/live/sessions", json=payload).status_code == 403
    response = secured.post("/api/live/sessions", json=payload, headers=headers)
    assert response.status_code == 201, response.text
    path = "/api/live/sessions/" + response.json()["id"]
    assert secured.get(path).status_code == 200
    assert secured.post("/api/auth/logout", headers=headers).status_code == 204
    _login(secured, "operator-b")
    assert secured.get(path).status_code == 404
    assert secured.get("/api/live/sessions").json() == []
    with pytest.raises(WebSocketDisconnect) as denied, secured.websocket_connect(path + "/ws"):
        pass
    assert denied.value.code == 1008
    headers = _login(secured, "viewer-test")
    assert secured.post("/api/live/sessions", json=payload, headers=headers).status_code == 403
    assert secured.get("/system/diagnostics").status_code == 403
    headers = _login(secured, "admin-test")
    assert secured.get(path).status_code == 200
    token = secured.cookies[COOKIE]
    assert secured.post("/api/auth/logout", headers=headers).status_code == 204
    secured.cookies.set(COOKIE, token)
    assert secured.get("/api/auth/session").status_code == 401


def test_open_websocket_closes_on_logout(secured: TestClient) -> None:
    """Revocation also terminates an already authenticated Live subscriber."""
    headers = _login(secured, "operator-a")
    response = secured.post("/api/live/sessions", json={"source_id": "sample.mp4"}, headers=headers)
    assert response.status_code == 201
    with secured.websocket_connect("/api/live/sessions/" + response.json()["id"] + "/ws") as socket:
        assert socket.receive_json()["type"] == "snapshot"
        assert secured.post("/api/auth/logout", headers=headers).status_code == 204
        with pytest.raises(WebSocketDisconnect) as revoked:
            for _ in range(30):
                socket.receive_json()
        assert revoked.value.code == 1008


def test_provisional_output_is_latest_owner_only_and_cleared(secured: TestClient, tmp_path: Path) -> None:
    """Bound provisional evidence and never disclose it to another operator."""
    started, finish = Event(), Event()
    manager = get_job_manager()

    def work(job_id: str, **_: object) -> InferenceResultDTO:
        manager.publish_preview(job_id, {"sequence": 10})
        manager.publish_preview(job_id, {"sequence": 11})
        started.set()
        assert finish.wait(12)
        return InferenceResultDTO()

    clip = tmp_path / "sample.mp4"
    clip.touch()
    _login(secured, "operator-a")
    job = manager.submit_job(str(clip), owner="operator-a", task_fn=work)
    security_store().claim("job", job.job_id, "operator-a")
    path = f"/jobs/{job.job_id}/progress"
    try:
        assert started.wait(5)
        response = secured.get(path + "?after=10")
        assert response.json() == {"sequence": 11}
        assert response.headers["cache-control"] == "no-store"
        assert secured.get(path + "?after=11").json() is None
        _login(secured, "operator-b")
        assert secured.get(path).status_code == 404
        secured.cookies.clear()
        assert secured.get(path).status_code == 401
    finally:
        finish.set()
    _login(secured, "operator-a")
    for _ in range(100):
        if secured.get(path).json() is None:
            break
        time.sleep(0.01)
    assert secured.get(path).json() is None


def test_operational_revisions_notes_evidence_and_isolation(secured: TestClient) -> None:
    """Retain history through relogin, enforce ownership, and make retries idempotent."""
    headers = _login(secured, "operator-a")
    artifact = str(uuid4())
    security_store().claim("live", artifact, "operator-a")
    path = f"/api/operations/live/{artifact}"
    shape, incident = map(str, (uuid4(), uuid4()))
    polygon = {"id": shape, "kind": "zone", "name": "Gate A", "points": [[0.1, 0.1], [0.9, 0.1], [0.8, 0.8]],
               "capacity": 2, "restricted": True}
    payload = {"expected_revision": None, "shapes": [polygon]}
    assert secured.put(path + "/geometry", json=payload).status_code == 403
    response = secured.put(path + "/geometry", json=payload, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["revision"] == 1
    assert secured.put(path + "/geometry", json=payload, headers=headers).json()["revision"] == 1
    payload["shapes"][0]["capacity"] = 3
    assert secured.put(path + "/geometry", json=payload, headers=headers).status_code == 409
    payload["expected_revision"] = 1
    assert secured.put(path + "/geometry", json=payload, headers=headers).json()["revision"] == 2
    forged = {"revision": 2, "metrics": [{"shape_id": shape, "person_seconds": 1.2}]}
    assert secured.post(path + "/checkpoint", json=forged, headers=headers).status_code == 404
    bookmark = {"id": incident, "expected_revision": 2, "time": 1, "frame": 25}
    for _ in range(2):
        response = secured.put(path + "/bookmarks", json=bookmark, headers=headers)
        assert response.status_code == 204, response.text
    assert secured.put(path + "/bookmarks", json=bookmark | forged, headers=headers).status_code == 422
    incident_url = path + "/incidents/" + incident
    assert secured.put(incident_url, json={"note": "Reviewed"}, headers=headers).status_code == 204
    image = BytesIO()
    Image.new("RGB", (32, 24)).save(image, "JPEG")
    assert secured.put(incident_url + "/evidence", content=image.getvalue(),
                       headers={**headers, "Content-Type": "image/jpeg"}).status_code == 204
    assert secured.post("/api/auth/logout", headers=headers).status_code == 204
    assert secured.get(path).status_code == 401
    _login(secured, "operator-b")
    assert secured.get(path).status_code == 404
    assert secured.get(incident_url + "/evidence").status_code == 404
    assert not secured.get("/api/operations/incidents").json()
    headers = _login(secured, "operator-a")
    copy = SecurityStore(security_store().path).operations.snapshot("live", artifact)
    assert copy["active"]["shapes"][0]["capacity"] == 3
    assert copy["revisions"][0]["shapes"][0]["capacity"] == 2
    assert len(copy["incidents"]) == 1 and copy["incidents"][0]["note"] == "Reviewed"
    assert copy["runs"][0]["metrics"] == [] and copy["runs"][0]["origin"] == "operator"
    assert secured.delete(incident_url, headers=headers).status_code == 204
    assert secured.get(incident_url + "/evidence").status_code == 404
    assert secured.get("/api/operations/incidents").json() == []
    security_store().remove_artifact("live", artifact, "operator-a", "recording_deleted")
    assert secured.get(path).status_code == 404
    assert security_store().operations.snapshot("live", artifact) == {}


def test_historical_job_heatmaps_use_sidecar_without_geometry_or_inference(
    secured: TestClient, tmp_path: Path,
) -> None:
    """Backfill archived jobs from retained MOT evidence and preserve ownership."""
    headers = _login(secured, "operator-a")
    clip = tmp_path / "sample.mp4"
    clip.touch()
    result = InferenceResultDTO(
        timeline=[TimelineEntryDTO(frame_index=i, source_frame_index=i + 1, timestamp_s=i / 10) for i in range(3)],
        metadata=VideoMetadataDTO(width=100, height=100, fps=10, frame_count=3, duration_seconds=0.3, sample_rate=1),
    )
    job = get_job_manager().submit_job(str(clip), owner="operator-a", task_fn=lambda *_, **__: result)
    security_store().claim("job", job.job_id, "operator-a")
    for _ in range(100):
        if get_job_manager().get_job(job.job_id).status.value == "completed":
            break
        time.sleep(0.01)
    else:
        pytest.fail("Historical fixture did not complete.")
    sidecar = tmp_path / "jobs" / job.job_id / "predictions_mot.txt"
    sidecar.write_text("1,1,10,10,5,5,1\n2,1,10,10,5,5,1\n", encoding="utf-8")
    path = f"/api/operations/job/{job.job_id}"
    first = secured.get(path + "/telemetry")
    assert first.status_code == 200, first.text
    assert "active" not in first.json()
    grids = first.json()["heatmaps"]
    assert sum(grids["concentration"]) == 2
    assert sum(grids["dwell"]) == pytest.approx(0.1)
    shapes = [{"id": str(uuid4()), "kind": "line", "name": "Gate", "points": [[0.5, 0.1], [0.5, 0.9]]}]
    assert secured.put(path + "/geometry", json={"expected_revision": None, "shapes": shapes},
                       headers=headers).status_code == 200
    assert secured.get(path + "/telemetry").json()["heatmaps"] == grids
    _login(secured, "operator-b")
    assert secured.get(path + "/telemetry").status_code == 404


def test_artifact_migration_and_backup_revoke_copied_sessions(secured: TestClient, tmp_path: Path) -> None:
    """Preserve legacy files and check backup ownership and integrity."""
    headers = _login(secured, "admin-test")
    metadata = tmp_path / "recordings" / str(uuid4()) / "session.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text('{"state":"stopped"}', encoding="utf-8")
    artifact_id = metadata.parent.name
    assert secured.get("/api/live/sessions/" + artifact_id).status_code == 404
    payload = {"username": "operator-a", "artifact_ids": [artifact_id]}
    assert secured.post("/api/admin/migrate/live", json=payload, headers=headers).status_code == 200
    assert secured.post("/api/admin/migrate/live", json=payload, headers=headers).status_code == 409
    assert metadata.read_text() == '{"state":"stopped"}'
    token = secured.cookies[COOKIE]
    target = tmp_path / "backup"
    destination = tmp_path / "restored" / "state.sqlite3"
    backup(target, include_media=True)
    media = tmp_path / "restored-media"
    restore(target, destination, media)
    assert (media / "live" / artifact_id / "session.json").read_bytes() == metadata.read_bytes()
    restored = SecurityStore(destination)
    assert restored.identity(token) is None
    login = restored.login("operator-a", _PASSWORD)
    assert login is not None and restored.permits(login[1], "live", artifact_id)
    (target / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        restore(target, tmp_path / "damaged.sqlite3")


def test_incident_cursor_includes_timestamp_ties_and_preserves_ownership(secured: TestClient) -> None:
    """Return every owned incident once when multiple records share a timestamp."""
    expected: set[str] = set()
    for username, count in (("operator-a", 3), ("operator-b", 1)):
        headers = _login(secured, username)
        artifact = str(uuid4())
        security_store().claim("live", artifact, username)
        path = f"/api/operations/live/{artifact}"
        response = secured.put(path + "/geometry", json={"expected_revision": None, "shapes": []}, headers=headers)
        assert response.status_code == 200, response.text
        for frame in range(1, count + 1):
            incident = str(uuid4())
            response = secured.put(path + "/bookmarks", headers=headers, json={
                "id": incident, "expected_revision": 1, "time": frame, "frame": frame,
            })
            assert response.status_code == 204, response.text
            if username == "operator-a":
                expected.add(incident)
    with security_store().operations.connect() as db:
        db.execute("UPDATE ops_incidents SET created_at=100")

    _login(secured, "operator-a")
    path = "/api/operations/incidents"
    params: dict[str, str | int | float] = {"limit": 1}
    seen = []
    for _ in range(3):
        response = secured.get(path, params=params)
        assert response.status_code == 200, response.text
        row, = response.json()
        seen.append(row["id"])
        params.update(before=row["created_at"], before_key=f'{row["kind"]}/{row["artifact"]}/{row["id"]}')
    assert len(seen) == len(expected) and set(seen) == expected
    assert secured.get(path, params=params).json() == []
    assert secured.get(path, params={"before": 100}).json() == []


def test_generated_report_history_is_private_bounded_and_removed_on_purge(
    secured: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serve stored bytes, enforce authorization and evict reports at the retention limit."""
    monkeypatch.setattr(generated_reports, "_render", lambda *_: Response(b"%PDF-1.7 mark"))
    monkeypatch.setattr("crowdflow_dna.api.generated_reports.REPORTS_PER_ACCOUNT", 2)
    store = security_store()
    artifact = str(uuid4())
    store.claim("job", artifact, "operator-a")
    payload = {"kind": "job", "artifact": artifact, "format": "pdf"}
    path = "/api/reports"
    headers = _login(secured, "operator-a")
    assert secured.post(path, json=payload).status_code == 403
    saved = []
    for _ in range(3):
        response = secured.post(path, json=payload, headers=headers)
        assert response.status_code == 201, response.text
        saved.append(response.json()["id"])
    assert [row["id"] for row in secured.get(path).json()] == saved[:0:-1]
    assert secured.get(f"{path}/{saved[0]}").status_code == 404
    download = f"{path}/{saved[-1]}"
    assert secured.get(download).content == b"%PDF-1.7 mark"

    headers = _login(secured, "operator-b")
    assert secured.get(path).json() == []
    assert secured.get(download).status_code == 404
    assert secured.post(path, json=payload, headers=headers).status_code == 404
    headers = _login(secured, "viewer-test")
    assert secured.post(path, json=payload, headers=headers).status_code == 403

    _login(secured, "operator-a")
    store.remove_artifact("job", artifact, "operator-a", "fixture_purge")
    assert secured.get(path).json() == []
    assert secured.get(download).status_code == 404


def test_endpoint_policy_and_redirect_free_relay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the allowlist and reject redirect responses before forwarding."""
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")
    assert validate_endpoint("rtsp://127.0.0.1:18554/camera").port == 18554
    with pytest.raises(ValueError):
        validate_endpoint("rtsp://camera.example.test/camera")
    with pytest.raises(ValueError):
        validate_endpoint("rtsp://192.0.2.15/camera")
    target, peer = socketpair()
    with target, peer:
        response = b"RTSP/1.0 200 OK\r\nContent-Length: 0\r\n\r\n"
        assert NetworkInlet._forward_rtsp_message(BytesIO(response), target)
        assert peer.recv(len(response)) == response
        assert not NetworkInlet._forward_rtsp_message(BytesIO(b"RTSP/1.0 302 Found\r\n\r\n"), target)


def test_limits_and_origin_are_applied_before_handlers(secured: TestClient) -> None:
    """Reject an unapproved origin, malformed media and excess sign-in attempts."""
    payload = {"username": "operator-a", "password": _PASSWORD}
    assert secured.post("/api/auth/login", json=payload, headers={"Origin": "https://other.example"}).status_code == 403
    headers = _login(secured, "operator-a")
    assert secured.post("/inference", headers=headers, files={"file": ("sample.mp4", b"invalid")}).status_code == 400
    for _ in range(9):
        assert secured.post("/api/auth/login", json={**payload, "password": "invalid"}).status_code == 401
    assert secured.post("/api/auth/login", json=payload).status_code == 429


def test_idempotency_queue_and_storage(secured: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent duplicates and reject work above per-user and disk capacity."""
    from crowdflow_dna.api.jobs.manager import get_job_manager

    release = Event()
    monkeypatch.setattr(get_job_manager(), "_get_default_task_fn", lambda: lambda **_: release.wait(timeout=10))
    headers = _login(secured, "operator-a")
    data = b"\x00\x00\x00\x20ftypisom" + b"fixture"

    def submit(key: str, content: bytes = data):
        return secured.post("/inference", headers={**headers, "Idempotency-Key": key},
                            files={"file": ("sample.mp4", content)})

    try:
        first = submit("one")
        assert first.status_code == 202
        assert submit("one").json()["job_id"] == first.json()["job_id"]
        assert submit("one", data + b"other").status_code == 409
        monkeypatch.setenv("CROWDDNA_STORAGE_QUOTA_MIB", "0")
        assert submit("two").status_code == 507
        monkeypatch.delenv("CROWDDNA_STORAGE_QUOTA_MIB")
        assert submit("two").status_code == 202
        assert submit("three").status_code == 202
        assert submit("four").status_code == 429
        headers = _login(secured, "operator-b")
        assert secured.get("/jobs/" + first.json()["job_id"]).status_code == 404
    finally:
        release.set()


def test_restart_fails_interrupted_job_and_child_watchdog(tmp_path: Path) -> None:
    """Recover interrupted status and reap a cancelled blocked child."""
    job_id = str(uuid4())
    destination = tmp_path / job_id
    destination.mkdir()
    (destination / "job.json").write_text(
        '{"job_id":"' + job_id + '","created_at":"2026-12-01T00:00:00Z","status":"running"}',
        encoding="utf-8",
    )
    manager = JobManager(storage_dir=tmp_path)
    try:
        job = manager.get_job(job_id)
        assert job and job.status.value == "failed" and job.result is None
    finally:
        manager.shutdown()
    cancellation = Event()
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], stdout=subprocess.PIPE) as child:
        watchdog = ProcessWatchdog(child, time.monotonic() + 10, cancellation)
        cancellation.set()
        try:
            assert child.wait(timeout=2) != 0
        finally:
            watchdog.close()
            if child.poll() is None:
                child.kill()


def test_persisted_job_removes_only_its_generated_encoder_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain the published artifact and remove the current worker's temporary copy."""
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    encoded_dir = tmp_path / "crowddna_outputs"
    encoded_dir.mkdir()
    encoded = encoded_dir / f"output_{os.getpid()}_fixture.mp4"
    unrelated = encoded_dir / "previous_recording.mp4"
    encoded.write_bytes(b"fixture result")
    unrelated.write_bytes(b"preserve archive")
    manager = JobManager(max_workers=1, storage_dir=tmp_path / "jobs")
    try:
        job = manager.submit_job("fixture.mp4", task_fn=lambda **_: InferenceResultDTO(output_video_path=str(encoded)))
        manager._jobs[job.job_id].future.result(timeout=5)
        saved = manager.get_job(job.job_id)
        assert saved.result and Path(saved.result.output_video_path).read_bytes() == b"fixture result"
        assert not encoded.exists() and unrelated.read_bytes() == b"preserve archive"
    finally:
        manager.shutdown()
