"""M9.16 administrator system-health, RBAC governance, audit log, and action tests."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, JobRecord, set_job_manager
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.schemas.inference import JobStatusEnum
from crowdflow_dna.api.security import security_store
from crowdflow_dna.live.camera_registry import CameraCreate, CameraSessionConfig

_PASSWORD = "fixture-only-password-000"


@pytest.fixture
def admin_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, Path]]:
    """Provision an isolated API with admin, operator, and viewer accounts."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver")
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))
    replays = tmp_path / "replays"
    replays.mkdir()
    (replays / "sample.mp4").touch()
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replays))
    monkeypatch.setattr(live, "_is_local", lambda *_: True)
    monkeypatch.setattr(live, "_sessions", {})

    store = security_store()
    store.create_user("admin-test", "admin", _PASSWORD, bootstrap=True)
    store.create_user("operator-a", "operator", _PASSWORD)
    store.create_user("viewer-test", "viewer", _PASSWORD)

    manager = JobManager(max_workers=1, storage_dir=tmp_path / "jobs")
    set_job_manager(manager)
    app = create_app()
    try:
        yield TestClient(app, raise_server_exceptions=False), tmp_path
    finally:
        manager.shutdown()
        set_job_manager(None)


def _login(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert response.status_code == 200, response.text
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def test_admin_endpoints_enforce_rbac_and_csrf(admin_api: tuple[TestClient, Path]) -> None:
    """Unauthenticated -> 401; viewer & operator -> 403; missing CSRF -> 403 on mutations."""
    client, _ = admin_api
    endpoints = [
        ("GET", "/api/admin/overview"),
        ("GET", "/api/admin/accounts"),
        ("PATCH", "/api/admin/accounts/operator-a/role"),
        ("GET", "/api/admin/audit-logs"),
        ("POST", "/api/admin/actions/prune_expired_sessions"),
    ]

    for method, url in endpoints:
        res = client.request(method, url)
        assert res.status_code == 401, f"Expected 401 for unauthenticated {method} {url}, got {res.status_code}"

    for role_user in ("viewer-test", "operator-a"):
        headers = _login(client, role_user)
        for method, url in endpoints:
            kwargs = {"headers": headers} if method in {"PATCH", "POST"} else {}
            if method == "PATCH":
                kwargs["json"] = {"role": "viewer"}
            res = client.request(method, url, **kwargs)
            assert res.status_code == 403, f"Expected 403 for {role_user} {method} {url}, got {res.status_code}"

    _login(client, "admin-test")
    assert client.patch("/api/admin/accounts/operator-a/role", json={"role": "viewer"}).status_code == 403
    assert client.post("/api/admin/actions/prune_expired_sessions").status_code == 403


def test_admin_endpoints_enforce_local_access(
    admin_api: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remote hosts are rejected with 403 across /api/admin/*."""
    client, _ = admin_api
    headers = _login(client, "admin-test")
    monkeypatch.setattr(live, "_is_local", lambda *_: False)

    assert client.get("/api/admin/overview").status_code == 403
    assert client.get("/api/admin/accounts").status_code == 403
    assert client.get("/api/admin/audit-logs").status_code == 403
    assert client.patch("/api/admin/accounts/operator-a/role", json={"role": "viewer"}, headers=headers).status_code == 403
    assert client.post("/api/admin/actions/db_checkpoint", headers=headers).status_code == 403


def test_account_listing_and_role_governance(admin_api: tuple[TestClient, Path]) -> None:
    """Listing hides secrets; role change revokes target sessions and protects self/last admin."""
    client, _ = admin_api
    store = security_store()
    store.claim("job", "owned-artifact-1", "operator-a")

    op_client = TestClient(client.app, raise_server_exceptions=False)
    op_headers = _login(op_client, "operator-a")
    assert op_client.get("/api/auth/session").status_code == 200
    op_cookie = op_client.cookies.get("crowddna_session")
    assert op_cookie is not None

    admin_headers = _login(client, "admin-test")
    accounts_res = client.get("/api/admin/accounts")
    assert accounts_res.status_code == 200
    body = accounts_res.json()
    assert body["total"] == 3
    assert body["role_summary"] == {"admin": 1, "operator": 1, "viewer": 1}
    assert body["summary"] == {"total": 3, "admin": 1, "operator": 1, "viewer": 1, "active_sessions": body["summary"]["active_sessions"]}
    assert body["summary"]["active_sessions"] >= 1

    by_user = {item["username"]: item for item in body["accounts"]}
    assert [item["username"] for item in body["accounts"]] == sorted(by_user)
    for item in body["accounts"]:
        assert "salt" not in item
        assert "password_hash" not in item
    assert by_user["operator-a"]["active_sessions"] >= 1
    assert by_user["operator-a"]["last_session_expires_at"] is not None
    assert by_user["operator-a"]["owned_artifacts"] == 1

    # Self-demotion and last-admin demotion blocked with 409
    self_res = client.patch(
        "/api/admin/accounts/admin-test/role",
        json={"role": "operator"},
        headers=admin_headers,
    )
    assert self_res.status_code == 409

    # Promote operator-a -> admin, verify session revoked immediately
    promote = client.patch(
        "/api/admin/accounts/operator-a/role",
        json={"role": "admin"},
        headers=admin_headers,
    )
    assert promote.status_code == 200
    assert promote.json() == {"username": "operator-a", "role": "admin", "sessions_revoked": 1}
    assert store.identity(op_cookie) is None
    assert op_client.get("/api/auth/session").status_code == 401

    # Now operator-a can demote admin-test (since 2 admins exist), then cannot demote self (last admin)
    op_admin_headers = _login(op_client, "operator-a")
    demote_other = op_client.patch(
        "/api/admin/accounts/admin-test/role",
        json={"role": "operator"},
        headers=op_admin_headers,
    )
    assert demote_other.status_code == 200
    assert demote_other.json()["role"] == "operator"

    # Last admin protection when trying to demote the sole remaining admin
    with pytest.raises(ValueError, match="last remaining administrator"):
        store.update_user_role("operator-a", "viewer", actor="system-check")

    # Unknown account -> 404; extra field -> 422
    assert (
        op_client.patch(
            "/api/admin/accounts/nonexistent-user/role",
            json={"role": "viewer"},
            headers=op_admin_headers,
        ).status_code
        == 404
    )
    assert (
        op_client.patch(
            "/api/admin/accounts/viewer-test/role",
            json={"role": "operator", "extra": True},
            headers=op_admin_headers,
        ).status_code
        == 422
    )
    assert op_headers != op_admin_headers


def test_overview_healthy_baseline_schema(
    admin_api: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Healthy runtime returns complete overview schema with accurate database and application stats."""
    from crowdflow_dna.api import admin_health

    client, _ = admin_api
    _login(client, "admin-test")

    monkeypatch.setattr(
        admin_health,
        "_probe_models",
        lambda _req: (
            [
                {"id": "yolov8s", "name": "YOLOv8s", "path": "yolov8s.pt", "available": True, "size_mb": 21.5, "role": "Detector"},
                {"id": "yolov8n", "name": "YOLOv8n", "path": "yolov8n.pt", "available": True, "size_mb": 6.2, "role": "Fallback"},
                {"id": "csrnet_onnx", "name": "CSRNet ONNX", "path": "models/density/csrnet_shanghaitech.onnx", "available": True, "size_mb": 62.0, "role": "Density"},
                {"id": "csrnet_pth", "name": "CSRNet PTH", "path": "models/density/csrnet_shanghaitech.pth", "available": True, "size_mb": 62.0, "role": "Density"},
                {"id": "m2_rf", "name": "M2 RF", "path": "models/crowddna_rf_v1.joblib", "available": True, "size_mb": 0.1, "role": "Risk"},
            ],
            False,
        ),
    )
    monkeypatch.setattr(
        admin_health,
        "_probe_dependencies",
        lambda: [
            {"name": pkg, "status": "available", "version": "1.0.0", "detail": "ok"}
            for pkg in ("python", "fastapi", "starlette", "torch", "ultralytics", "onnxruntime", "pysocialforce", "psutil")
        ],
    )

    res = client.get("/api/admin/overview")
    assert res.status_code == 200
    data = res.json()

    assert isinstance(data["checked_at"], float)
    assert data["overall_status"] == "healthy"
    assert data["degraded_reasons"] == []

    app_info = data["application"]
    assert app_info["api_version"] == "1.0.0"
    assert app_info["uptime_s"] is not None
    assert app_info["started_at"] is not None
    assert app_info["requests"] >= 1

    db = data["database"]
    assert db["status"] == "healthy"
    assert db["quick_check"] == "ok"
    assert db["counts"]["users"] == 3
    assert db["counts"]["active_sessions"] >= 1
    assert "camera_registry" in db["schema_versions"]

    storage = data["storage"]
    assert storage["jobs_dir_accessible"] is True
    assert storage["live_dir_accessible"] is True
    assert storage["floorplan_dir_accessible"] is True
    assert storage["disk_total_bytes"] is not None

    model_ids = {item["id"] for item in data["models"]}
    assert {"yolov8s", "yolov8n", "csrnet_onnx", "csrnet_pth", "m2_rf"}.issubset(model_ids)
    assert len(data["models"]) >= 5
    assert data["deployed_model_loaded"] is False


def test_overview_honest_degraded_and_no_fabricated_hardware(
    admin_api: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing psutil/CUDA stays None; missing model -> degraded; DB failure -> critical."""
    client, tmp_path = admin_api
    _login(client, "admin-test")

    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setenv("CROWDDNA_MODEL_PATH", r"C:\private\host\path\missing_override.pt")

    res = client.get("/api/admin/overview")
    assert res.status_code == 200
    data = res.json()

    assert data["overall_status"] == "degraded"
    assert any("CROWDDNA_MODEL_PATH" in reason for reason in data["degraded_reasons"])

    resources = data["resources"]
    assert resources["resource_scope"] == "shared_process_and_system"
    assert resources["system_cpu_pct"] is None
    assert resources["process_rss_mib"] is None
    assert resources["ram_total_mib"] is None
    assert resources["ram_available_mib"] is None
    assert resources["cuda_available"] is False
    assert resources["gpu_name"] is None
    assert resources["process_vram_allocated_mib"] is None
    assert resources["process_vram_reserved_mib"] is None
    assert resources["gpu_utilization_pct"] is None

    deps = {item["name"]: item for item in data["dependencies"]}
    assert deps["python"]["status"] == "available"
    assert deps["psutil"]["status"] == "unavailable"
    assert deps["torch"]["status"] == "unavailable"

    models = {item["id"]: item for item in data["models"]}
    assert models["configured_model"]["available"] is False
    assert models["configured_model"]["path"] == "missing_override.pt"
    assert "private" not in models["configured_model"]["path"]
    assert data["deployed_model_loaded"] is False

    # Corrupted DB file handled cleanly by SecurityStore.database_health without crashing
    from crowdflow_dna.api.security import SecurityStore

    corrupt_db = tmp_path / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"not-a-valid-sqlite-database-file")
    corrupt_health = SecurityStore(corrupt_db).database_health()
    assert corrupt_health["status"] == "unavailable"
    assert corrupt_health["error"] is not None

    # Simulate database_health returning unavailable during overview -> critical overall status
    store = security_store()
    monkeypatch.setattr(store, "database_health", lambda: corrupt_health)
    crit_res = client.get("/api/admin/overview")
    assert crit_res.status_code == 200
    crit_data = crit_res.json()
    assert crit_data["database"]["status"] == "unavailable"
    assert crit_data["overall_status"] == "critical"


def test_overview_storage_quota_exhausted_reports_critical(
    admin_api: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted storage quota triggers critical status and recording quota warning."""
    client, tmp_path = admin_api
    _login(client, "admin-test")

    job_dir = tmp_path / "jobs" / "heavy-job"
    job_dir.mkdir(parents=True)
    (job_dir / "blob.bin").write_bytes(b"x" * (2 * 1024 * 1024))
    monkeypatch.setenv("CROWDDNA_STORAGE_QUOTA_MIB", "1")

    res = client.get("/api/admin/overview")
    assert res.status_code == 200
    data = res.json()
    assert data["overall_status"] == "critical"
    assert data["storage"]["used_bytes"] >= data["storage"]["quota_bytes"]
    assert data["workers"]["recordings"]["quota_exhausted_warnings"] >= 1


def test_overview_cameras_workers_recordings_and_redacted_errors(
    admin_api: tuple[TestClient, Path],
) -> None:
    """Overview aggregates all cameras, jobs, simulations, recordings, and redacts secrets."""
    client, tmp_path = admin_api
    _login(client, "admin-test")
    store = security_store()

    # Create a camera owned by operator-a with credential-bearing last_error
    op_identity = store.identity(_login(client, "operator-a") and client.cookies["crowddna_session"])
    assert op_identity is not None
    cam = store.cameras.create_camera(
        CameraCreate(
            display_name="Gate North",
            source_id="sample.mp4",
            location="North Gate",
            config=CameraSessionConfig(recording=True),
        ),
        op_identity,
        source_kind="replay",
    )
    store.cameras.record_session_state(
        cam["id"],
        session_id=str(uuid4()),
        error="RTSP failed at rtsp://admin:SuperSecret99@10.20.30.40:554/stream?token=tok123",
    )
    with store._connect() as conn:
        conn.execute(
            "UPDATE cameras SET last_observed_at=? WHERE id=?",
            (time.time() - 5.0, cam["id"]),
        )

    # Seed offline jobs (1 running, 1 failed)
    from crowdflow_dna.api.jobs.manager import get_job_manager

    manager = get_job_manager()
    running_id = str(uuid4())
    failed_id = str(uuid4())
    with manager._lock:
        manager._jobs[running_id] = JobRecord(
            job_id=running_id,
            status=JobStatusEnum.RUNNING,
            created_at=datetime.now(timezone.utc),
            source_filename="crowd.mp4",
            owner="operator-a",
        )
        manager._jobs[failed_id] = JobRecord(
            job_id=failed_id,
            status=JobStatusEnum.FAILED,
            created_at=datetime.now(timezone.utc),
            source_filename="bad.mp4",
            error="Decoder failed on http://user:pass@media.local/bad.mp4",
            owner="operator-a",
        )

    # Seed completed recording with dropped frames and limited_reason
    rec_dir = tmp_path / "recordings" / str(uuid4())
    rec_dir.mkdir(parents=True)
    (rec_dir / "session.json").write_text(
        json.dumps(
            {
                "id": rec_dir.name,
                "state": "completed",
                "recording": {
                    "enabled": True,
                    "exports_ready": True,
                    "dropped": 7,
                    "limited_reason": "Recording size limit reached.",
                },
            }
        ),
        encoding="utf-8",
    )

    # Seed simulation_runs (1 completed, 1 failed) and attach mock simulation_service
    sim_failed_id = str(uuid4())
    with store._connect() as conn:
        conn.execute(
            """
            INSERT INTO simulation_runs(
                id, owner, scenario_id, scenario_name, scenario_revision,
                config, layout_ref, sweep, status, created_at, finished_at, error, result
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sim_failed_id,
                "operator-a",
                str(uuid4()),
                "Test Scenario",
                1,
                "{}",
                None,
                None,
                "failed",
                time.time() - 10,
                time.time() - 5,
                "Solver crashed password=secretpass",
                None,
            ),
        )
    client.app.state.simulation_service = SimpleNamespace(
        _lease=object(),
        _stop=threading.Event(),
        _active=None,
    )

    # Log back in as admin to query overview
    _login(client, "admin-test")
    res = client.get("/api/admin/overview")
    assert res.status_code == 200
    data = res.json()

    # Cameras across DB are visible to admin with redacted error
    assert len(data["cameras"]) == 1
    cam_row = data["cameras"][0]
    assert cam_row["id"] == cam["id"]
    assert cam_row["owner_username"] == "operator-a"
    assert cam_row["enrolled_source_present"] is True
    assert "SuperSecret99" not in (cam_row["last_error"] or "")
    assert "tok123" not in (cam_row["last_error"] or "")
    assert "rtsp://[redacted]@10.20.30.40:554/stream?token=[redacted]" in (cam_row["last_error"] or "")

    # Offline jobs
    offline = data["workers"]["offline_jobs"]
    assert offline["processing"] == 1
    assert offline["failed"] == 1
    assert len(offline["active_jobs"]) == 1
    assert offline["active_jobs"][0]["job_id"] == running_id

    # Recordings
    recs = data["workers"]["recordings"]
    assert recs["completed_recordings"] == 1
    assert recs["total_dropped_frames"] == 7
    assert recs["quota_exhausted_warnings"] >= 1

    # Simulation
    sim = data["workers"]["simulation"]
    assert sim["worker_available"] is True
    assert sim["failed"] == 1

    # Aggregated errors redact all secrets
    serialized_errors = json.dumps(data["errors"])
    assert "SuperSecret99" not in serialized_errors
    assert "user:pass" not in serialized_errors
    assert "secretpass" not in serialized_errors
    assert any(err["category"] == "offline_job" for err in data["errors"])
    assert any(err["category"] == "simulation" for err in data["errors"])


def test_audit_logs_search_pagination_and_redaction(admin_api: tuple[TestClient, Path]) -> None:
    """Audit log endpoint supports search/event/actor filtering, pagination, and credential redaction."""
    client, _ = admin_api
    _login(client, "admin-test")
    store = security_store()

    store.audit("custom_probe", "operator-a", "rtsp://user:pass@192.168.1.10:554/main?token=xyz999&password=pw1")
    store.audit("custom_probe", "viewer-test", "100%_match_target")
    store.audit("other_event", "admin-test", "clean-target")

    res = client.get("/api/admin/audit-logs", params={"event": "custom_probe", "limit": 1, "offset": 0})
    assert res.status_code == 200
    page1 = res.json()
    assert page1["total"] == 2
    assert page1["limit"] == 1
    assert page1["offset"] == 0
    assert page1["has_more"] is True
    assert len(page1["items"]) == 1
    assert page1["items"][0]["target"] == "100%_match_target"

    page2 = client.get("/api/admin/audit-logs", params={"event": "custom_probe", "limit": 1, "offset": 1}).json()
    assert page2["has_more"] is False
    target = page2["items"][0]["target"]
    assert "user:pass" not in target
    assert "xyz999" not in target
    assert "pw1" not in target
    assert "rtsp://[redacted]@192.168.1.10:554/main?token=[redacted]&password=[redacted]" == target

    # SQL LIKE wildcard characters in search must be escaped literally
    wildcard_res = client.get("/api/admin/audit-logs", params={"search": "100%_", "actor": "viewer-test"})
    assert wildcard_res.status_code == 200
    assert wildcard_res.json()["total"] == 1
    assert wildcard_res.json()["items"][0]["target"] == "100%_match_target"


def test_admin_actions_lifecycle(admin_api: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Allowlisted actions execute safely, audit properly, and reject invalid targets."""
    client, _ = admin_api
    headers = _login(client, "admin-test")
    store = security_store()

    # 1. prune_expired_sessions
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO sessions(digest, username, expires_at) VALUES (?, ?, ?)",
            ("expired-digest-1", "viewer-test", int(time.time()) - 120),
        )
    prune_res = client.post("/api/admin/actions/prune_expired_sessions", headers=headers)
    assert prune_res.status_code == 200
    assert prune_res.json()["affected_count"] == 1
    assert prune_res.json()["status"] == "completed"

    # 2. db_checkpoint
    ckpt_res = client.post("/api/admin/actions/db_checkpoint", headers=headers)
    assert ckpt_res.status_code == 200
    assert ckpt_res.json()["status"] == "completed"

    # 3. cancel_offline_job
    from crowdflow_dna.api.jobs.manager import get_job_manager

    manager = get_job_manager()
    queued_id = str(uuid4())
    completed_id = str(uuid4())
    with manager._lock:
        manager._jobs[queued_id] = JobRecord(
            job_id=queued_id,
            status=JobStatusEnum.QUEUED,
            created_at=datetime.now(timezone.utc),
            source_filename="queued.mp4",
        )
        manager._jobs[completed_id] = JobRecord(
            job_id=completed_id,
            status=JobStatusEnum.COMPLETED,
            created_at=datetime.now(timezone.utc),
            source_filename="done.mp4",
        )

    cancel_res = client.post(
        "/api/admin/actions/cancel_offline_job",
        json={"target_id": queued_id},
        headers=headers,
    )
    assert cancel_res.status_code == 200
    assert manager.get_job(queued_id).status == JobStatusEnum.CANCELLED

    assert (
        client.post(
            "/api/admin/actions/cancel_offline_job",
            json={"target_id": completed_id},
            headers=headers,
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/admin/actions/cancel_offline_job",
            json={"target_id": str(uuid4())},
            headers=headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/admin/actions/cancel_offline_job",
            json={"target_id": "../bad"},
            headers=headers,
        ).status_code
        == 422
    )

    # 4. stop_camera_session
    admin_identity = store.identity(client.cookies["crowddna_session"])
    assert admin_identity is not None
    cam = store.cameras.create_camera(
        CameraCreate(display_name="Dock Cam", source_id="sample.mp4"),
        admin_identity,
        source_kind="replay",
    )
    # Camera with no active session -> 409
    assert (
        client.post(
            "/api/admin/actions/stop_camera_session",
            json={"target_id": cam["id"]},
            headers=headers,
        ).status_code
        == 409
    )

    # Attach fake active session for camera
    stopped_calls: list[str] = []
    sess_id = str(uuid4())

    class _FakeSession:
        def __init__(self) -> None:
            self.id = sess_id
            self.camera_id = cam["id"]
            self.state = "streaming"

        def snapshot(self, *, include_frame: bool = True) -> dict:
            del include_frame
            return {
                "id": self.id,
                "state": self.state,
                "created_at": time.time(),
                "source": {"id": "sample.mp4", "kind": "replay"},
                "config": {"counting_mode": "discrete_tracking", "sampling": "fixed"},
                "metadata": {},
                "metrics": {},
                "recording": {"enabled": False},
            }

        def stop(self) -> None:
            self.state = "stopped"
            stopped_calls.append(self.id)

    monkeypatch.setitem(live._sessions, sess_id, _FakeSession())
    stop_res = client.post(
        "/api/admin/actions/stop_camera_session",
        json={"target_id": cam["id"]},
        headers=headers,
    )
    assert stop_res.status_code == 200
    assert stopped_calls == [sess_id]

    # Unknown camera/session UUID -> 404; invalid UUID -> 422; unknown action -> 422
    assert (
        client.post(
            "/api/admin/actions/stop_camera_session",
            json={"target_id": str(uuid4())},
            headers=headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/admin/actions/stop_camera_session",
            json={"target_id": "not-a-uuid"},
            headers=headers,
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/admin/actions/delete_everything",
            headers=headers,
        ).status_code
        == 422
    )


def test_overview_database_aliases_and_legacy_security_admin_guards(admin_api: tuple[TestClient, Path]) -> None:
    """Overview provides database integrity/size aliases and /api/admin/operations enforces non-admin 403."""
    client, _ = admin_api
    _login(client, "operator-a")
    assert client.get("/api/admin/operations").status_code == 403

    _login(client, "admin-test")
    ov = client.get("/api/admin/overview")
    assert ov.status_code == 200, ov.text
    db = ov.json()["database"]
    assert db["integrity"] == db["quick_check"] == "ok"
    assert db["size_bytes"] == db["file_size_bytes"]
