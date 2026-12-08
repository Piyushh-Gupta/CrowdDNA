"""M9 boundary and recovery acceptance tests."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
from socket import socketpair
import subprocess
import sys
import tempfile
from threading import Event
import time
from collections.abc import Iterator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, set_job_manager
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.schemas.inference import InferenceResultDTO
from crowdflow_dna.api.security import COOKIE, SecurityStore, security_store
from crowdflow_dna.api.security_cli import backup, restore
from crowdflow_dna.ingestion.process_guard import ProcessWatchdog
from crowdflow_dna.live.network import NetworkInlet, validate_endpoint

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
