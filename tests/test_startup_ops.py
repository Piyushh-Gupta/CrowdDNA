"""Verification tests for M9 secure local startup, shutdown, migration, and workflows."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, set_job_manager
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.schemas.inference import InferenceResultDTO
from crowdflow_dna.api.security import security_store

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PASSWORD_ENV = "fixture-only-admin-passphrase-000"


def _login(client: TestClient, username: str, password: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def test_startup_and_shutdown_scripts_enforce_loopback_and_process_verification() -> None:
    """Root start.ps1 and stop.ps1 enforce loopback binding, overlay checks, bootstrap, and PID checks."""
    start_script = (_REPO_ROOT / "start.ps1").read_text(encoding="utf-8")
    stop_script = (_REPO_ROOT / "stop.ps1").read_text(encoding="utf-8")

    assert "127.0.0.1" in start_script
    assert "0.0.0.0" not in start_script
    assert "scripts.run_m9_local" in start_script
    assert "frontend\\dist\\index.html" in start_script
    assert "security_cli bootstrap" in start_script
    assert "Test-HealthEndpoint" in start_script
    assert "stop.ps1" in start_script

    assert "Test-VerifiedCrowdDnaProcess" in stop_script
    assert "scripts.run_m9_local" in stop_script
    assert "Get-DescendantPids" in stop_script
    assert "Refusing to stop unrelated process" in stop_script


def test_admin_login_explicit_legacy_migration_offline_and_live_workflows(tmp_path: Path, monkeypatch) -> None:
    """Verify admin login, preserved unowned history, explicit migration, offline inference, Live WS, and shutdown."""
    db_path = tmp_path / "security" / "state.sqlite3"
    jobs_dir = tmp_path / "jobs"
    live_dir = tmp_path / "live"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    jobs_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    # Seed a legacy job on disk without ownership assignment and a local replay fixture.
    legacy_id = str(uuid4())
    legacy_dir = jobs_dir / legacy_id
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "source.mp4").write_bytes(b"legacy-preserved-video")
    (legacy_dir / "job.json").write_text(
        json.dumps(
            {
                "job_id": legacy_id,
                "status": "completed",
                "source_filename": "legacy_clip.mp4",
                "counting_mode": "discrete_tracking",
                "created_at": "2026-12-01T10:00:00Z",
                "completed_at": "2026-12-01T10:01:00Z",
            }
        ),
        encoding="utf-8",
    )

    sample_video = raw_dir / "fixture_sample.mp4"
    sample_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(db_path))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver")
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(jobs_dir))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(live_dir))
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(raw_dir))
    monkeypatch.setenv("CROWDDNA_LIVE_SOURCES", "{}")
    monkeypatch.setattr(live, "_is_local", lambda *_: True)
    monkeypatch.setattr(live, "_sessions", {})

    store = security_store()
    store.create_user("admin", "admin", _PASSWORD_ENV, bootstrap=True)
    store.create_user("operator1", "operator", _PASSWORD_ENV)

    def fake_run_inference(**kwargs) -> InferenceResultDTO:
        return InferenceResultDTO(peak_count=7)

    manager = JobManager(max_workers=1, storage_dir=jobs_dir)
    manager._get_default_task_fn = lambda: fake_run_inference  # type: ignore[method-assign]
    set_job_manager(manager)

    try:
        with TestClient(create_app()) as client:
            # 1. Operator cannot perform admin migration.
            op_headers = _login(client, "operator1", _PASSWORD_ENV)
            assert (
                client.post(
                    "/api/admin/migrate/job",
                    json={"username": "operator1", "artifact_ids": [legacy_id]},
                    headers=op_headers,
                ).status_code
                == 403
            )

            # 2. Admin login preserves legacy media but hides unowned artifacts until explicit migration.
            admin_headers = _login(client, "admin", _PASSWORD_ENV)
            assert client.get("/jobs").json() == []
            assert client.get(f"/jobs/{legacy_id}").status_code == 404
            assert (legacy_dir / "source.mp4").read_bytes() == b"legacy-preserved-video"

            migrated = client.post(
                "/api/admin/migrate/job",
                json={"username": "admin", "artifact_ids": [legacy_id]},
                headers=admin_headers,
            )
            assert migrated.status_code == 200
            assert migrated.json() == {"assigned": [legacy_id]}
            assert client.get(f"/jobs/{legacy_id}").status_code == 200

            # 3. Offline upload inference submission and completion.
            submitted = client.post(
                "/inference",
                files={"file": ("fixture_sample.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
                data={"counting_mode": "discrete_tracking"},
                headers=admin_headers,
            )
            assert submitted.status_code == 202
            submitted_id = submitted.json()["job_id"]
            record = manager._jobs[submitted_id]
            if record.future is not None:
                record.future.result(timeout=5)
            completed = client.get(f"/jobs/{submitted_id}")
            assert completed.status_code == 200
            assert completed.json()["status"] == "completed"
            assert completed.json()["result"]["peak_count"] == 7

            # 4. Live session creation, start/stop, WebSocket observation check, and shutdown.
            monkeypatch.setattr(
                live,
                "available_sources",
                lambda: {"fixture_sample.mp4": live.Source("fixture_sample.mp4", "replay", str(sample_video))},
            )
            monkeypatch.setattr(live.LiveSession, "start", lambda self: setattr(self, "_state", "streaming"))
            monkeypatch.setattr(live.LiveSession, "stop", lambda self, wait=5: setattr(self, "_state", "stopped"))
            created_live = client.post(
                "/api/live/sessions",
                json={"source_id": "fixture_sample.mp4", "counting_mode": "discrete_tracking"},
                headers=admin_headers,
            )
            assert created_live.status_code == 201
            session_id = created_live.json()["id"]
            assert client.post(f"/api/live/sessions/{session_id}/start", headers=admin_headers).status_code == 200
            assert client.get(f"/api/live/sessions/{session_id}").status_code == 200

            with client.websocket_connect(f"/api/live/sessions/{session_id}/ws") as ws:
                packet = ws.receive_json()
                assert packet["type"] in {"snapshot", "heartbeat"}

            assert client.post(f"/api/live/sessions/{session_id}/stop", headers=admin_headers).status_code == 200
            assert client.delete(f"/api/live/sessions/{session_id}", headers=admin_headers).status_code == 204
            assert Path(os.environ["CROWDDNA_SECURITY_DB"]).is_file()
    finally:
        manager.shutdown()
        set_job_manager(None)
