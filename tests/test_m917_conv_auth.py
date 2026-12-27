"""M9.17 regression tests for conversation-level authorization, live identity revalidation, and turn redaction."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
import pytest
from starlette.requests import Request

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, JobRecord, set_job_manager
from crowdflow_dna.api.routes import assistant as assistant_routes
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.schemas.inference import (
    CalibrationStatusDTO,
    InferenceResultDTO,
    JobStatusEnum,
    TimelineEntryDTO,
    VideoMetadataDTO,
)
from crowdflow_dna.api.security import COOKIE, Identity, security_store
from crowdflow_dna.assistant import retrieval as assistant_retrieval
from crowdflow_dna.assistant import service as assistant_service
from crowdflow_dna.assistant.schemas import (
    AssistantConversationTurn,
    AssistantProviderUsed,
    AssistantQueryRequest,
    AssistantQueryResponse,
    AssistantSection,
    AssistantTurnContext,
)
from crowdflow_dna.assistant.service import (
    ConversationStore,
    _revalidate_identity,
    build_assistant_context,
    conversation_store,
    delete_authorized_conversation,
    export_authorized_conversation,
    get_authorized_conversation,
    run_assistant_query,
)
from crowdflow_dna.live.camera_registry import CameraCreate
from crowdflow_dna.simulation.schemas import SimulationConfig, SimulationLayout
from crowdflow_dna.simulation.store import ScenarioCreate, SimulationStore

_PASSWORD = "ConvAuthFixturePass!123"


def _login(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": _PASSWORD})
    assert response.status_code == 200, response.text
    return {"X-CrowdDNA-CSRF": response.json()["csrf"]}


def _make_request_with_cookie(token: str | None) -> Request:
    headers: list[tuple[bytes, bytes]] = []
    if token is not None:
        headers.append((b"cookie", f"{COOKIE}={token}".encode("latin-1")))
    return Request({"type": "http", "method": "POST", "path": "/api/assistant/query", "headers": headers})


@pytest.fixture()
def conv_auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """Provision isolated users (two admins + two operators + viewer) and owned artifacts."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_TRUSTED_HOSTS", "testserver,127.0.0.1")
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))
    replay_root = tmp_path / "replays"
    replay_root.mkdir(parents=True, exist_ok=True)
    (replay_root / "gate_clip.mp4").write_bytes(b"fixture")
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replay_root))
    monkeypatch.setenv("CROWDDNA_ASSISTANT_PROVIDER", "disabled")
    monkeypatch.delenv("CROWDDNA_ASSISTANT_API_KEY", raising=False)
    monkeypatch.delenv("CROWDDNA_ASSISTANT_ALLOW_EXTERNAL", raising=False)
    monkeypatch.delenv("CROWDDNA_ASSISTANT_MODEL", raising=False)
    monkeypatch.delenv("CROWDDNA_ASSISTANT_BASE_URL", raising=False)

    monkeypatch.setattr(live, "_is_local", lambda *_: True)
    monkeypatch.setattr(live, "_sessions", {})
    conversation_store().clear_all()
    assistant_routes._assistant_rate_limits = assistant_routes.RateWindow(capacity=1024)

    store = security_store()
    store.create_user("admin-main", "admin", _PASSWORD, bootstrap=True)
    store.create_user("admin-target", "admin", _PASSWORD, actor="admin-main")
    store.create_user("operator-a", "operator", _PASSWORD, actor="admin-main")
    store.create_user("operator-b", "operator", _PASSWORD, actor="admin-main")
    store.create_user("viewer-a", "viewer", _PASSWORD, actor="admin-main")

    admin_id = Identity("admin-main", "admin", 0)
    op_a_id = Identity("operator-a", "operator", 0)

    job_id = str(uuid4())
    store.claim("job", job_id, "operator-a")
    timeline = [
        TimelineEntryDTO(
            frame_index=i,
            source_frame_index=i * 2 + 1,
            timestamp_s=float(i),
            pedestrian_count=14 + (i % 3),
            active_tracks=11 + (i % 2),
            density_assisted_count=15 + (i % 3),
            density_map_count=14.5,
            estimation_method="DENSITY_ASSISTED_HYBRID",
        )
        for i in range(10)
    ]
    manager = JobManager(max_workers=1, storage_dir=tmp_path / "jobs")
    set_job_manager(manager)
    with manager._lock:
        manager._jobs[job_id] = JobRecord(
            job_id=job_id,
            status=JobStatusEnum.COMPLETED,
            created_at=datetime.now(timezone.utc),
            source_filename="east_gate_sensitive_job.mp4",
            counting_mode="hybrid",
            result=InferenceResultDTO(
                timeline=timeline,
                peak_count=17,
                metadata=VideoMetadataDTO(
                    fps=25.0,
                    width=1280,
                    height=720,
                    frame_count=20,
                    duration_seconds=10.0,
                    sample_rate=2,
                ),
                calibration=CalibrationStatusDTO(is_calibrated=False, calibration_method="uncalibrated"),
            ),
        )

    cam = store.cameras.create_camera(
        CameraCreate(
            display_name="South Lobby Cam",
            source_id="replay:gate_clip.mp4",
            owner_username="operator-a",
        ),
        admin_id,
        source_kind="replay",
    )
    cam_id = str(cam["id"])

    rec_id = str(uuid4())
    store.claim("live", rec_id, "operator-a")
    rec_dir = tmp_path / "recordings" / rec_id
    rec_dir.mkdir(parents=True)
    (rec_dir / "session.json").write_text(
        json.dumps(
            {
                "id": rec_id,
                "camera_id": cam_id,
                "state": "completed",
                "created_at": 1700002000,
                "source": {"id": "replay:gate_clip.mp4"},
                "config": {"sampling": "fixed", "interval": 2, "counting_mode": "discrete_tracking"},
                "metadata": {"width": 640, "height": 480},
                "recording": {"exports_ready": False},
            }
        ),
        encoding="utf-8",
    )
    obs_rows = [
        {
            "observation": idx + 1,
            "source_frame_index": idx * 2 + 1,
            "epoch": 1,
            "timestamp_s": 50.0 + idx * 1.0,
            "tracks": [],
            "estimated_count": 9 + idx,
            "active_tracks": 9 + idx,
            "valid": True,
            "geometry_revision": 1,
        }
        for idx in range(5)
    ]
    (rec_dir / "observations.jsonl").write_text("\n".join(json.dumps(r) for r in obs_rows), encoding="utf-8")

    sim_store = SimulationStore(store._connect, store._audit)
    scenario = sim_store.create_scenario(
        op_a_id,
        ScenarioCreate(
            name="Restricted Concourse Scenario",
            config=SimulationConfig(
                layout=SimulationLayout(width_m=10.0, height_m=8.0, entrances=[[1.0, 4.0]], exits=[[9.0, 4.0]]),
            ),
        ),
    )

    app = create_app()
    try:
        with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
            yield {
                "app": app,
                "client": client,
                "tmp_path": tmp_path,
                "job_id": job_id,
                "camera_id": cam_id,
                "session_id": rec_id,
                "scenario_id": str(scenario.id),
            }
    finally:
        conversation_store().clear_all()
        manager.shutdown()
        set_job_manager(None)


@pytest.mark.parametrize("downgraded_role", ["operator", "viewer"])
def test_admin_role_downgrade_redacts_system_health_and_continuation_prompts(
    conv_auth_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    downgraded_role: str,
) -> None:
    """Downgrading an admin must redact cached system_health across GET/export and omit prior_question in continuation."""
    client: TestClient = conv_auth_env["client"]
    store = security_store()

    # 1. Admin logs in and runs a system health query
    csrf = _login(client, "admin-target")
    health_res = client.post(
        "/api/assistant/query",
        headers=csrf,
        json={"question": "Summarize application health, database status, and worker queues."},
    )
    assert health_res.status_code == 200, health_res.text
    health_body = health_res.json()
    conv_id = health_body["conversation_id"]
    assert any(sec["epistemic_tag"] == "system_health" for sec in health_body["sections"])
    assert any(cit["source_kind"] == "system_health" for cit in health_body["citations"])

    # 2. Admin role is downgraded to operator or viewer (also revokes active sessions)
    store.update_user_role("admin-target", downgraded_role, actor="admin-main")

    # Old session is rejected immediately with 401
    assert client.get(f"/api/assistant/conversations/{conv_id}").status_code == 401

    # 3. User logs in again under downgraded role -> GET /conversations/{id}, get_authorized_conversation, export redact system_health
    new_csrf = _login(client, "admin-target")
    fetched = client.get(f"/api/assistant/conversations/{conv_id}")
    assert fetched.status_code == 200, fetched.text
    fetched_json = fetched.json()
    assert len(fetched_json["turns"]) == 1
    turn_resp = fetched_json["turns"][0]["response"]
    assert turn_resp["evidence_status"] == "access_denied"
    assert turn_resp["citations"] == []
    assert all(sec["epistemic_tag"] != "system_health" for sec in turn_resp["sections"])
    assert "system health status is" not in turn_resp["answer_summary"].lower()
    assert "redacted" in turn_resp["answer_summary"].lower()

    # Direct service helpers also enforce live role redaction (even if caller passes stale admin Identity)
    stale_admin_id = Identity("admin-target", "admin", 0)
    direct_get = get_authorized_conversation(stale_admin_id, conv_id)
    assert direct_get.turns[0].response.evidence_status == "access_denied"
    assert direct_get.turns[0].response.citations == []
    assert all(sec.epistemic_tag != "system_health" for sec in direct_get.turns[0].response.sections)

    exported = export_authorized_conversation(Identity("admin-target", downgraded_role, 0), conv_id)
    exported_turn = exported["turns"][0]["response"]
    assert exported_turn["evidence_status"] == "access_denied"
    assert exported_turn["citations"] == []
    assert all(sec["epistemic_tag"] != "system_health" for sec in exported_turn["sections"])

    # Context endpoint no longer suggests admin health query
    ctx = client.get("/api/assistant/context").json()
    assert not any("application health" in q.lower() for q in ctx["suggested_questions"])

    # 4. Continuation via POST /api/assistant/query must NOT feed privileged turn question/facts into retrieve_evidence or LLM prompt
    captured_history_turns: list[list[AssistantConversationTurn]] = []
    captured_prompt_facts: list[list[str]] = []
    orig_retrieve = assistant_retrieval.retrieve_evidence
    orig_synthesize = assistant_service.synthesize_answer

    def spy_retrieve(
        identity: Identity,
        payload: AssistantQueryRequest,
        *,
        history_turns: list[AssistantConversationTurn] | None = None,
        request: Request | None = None,
    ) -> Any:
        captured_history_turns.append(list(history_turns or []))
        bundle = orig_retrieve(identity, payload, history_turns=history_turns, request=request)
        captured_prompt_facts.append(list(bundle.prompt_facts))
        return bundle

    def spy_synthesize(
        question: str,
        bundle: Any,
        *,
        allow_external_provider: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> Any:
        return orig_synthesize(
            question,
            bundle,
            allow_external_provider=allow_external_provider,
            transport=transport,
        )

    monkeypatch.setattr(assistant_service, "retrieve_evidence", spy_retrieve)
    monkeypatch.setattr(assistant_service, "synthesize_answer", spy_synthesize)

    cont_res = client.post(
        "/api/assistant/query",
        headers=new_csrf,
        json={"question": "What crowd occupancy data is visible?", "conversation_id": conv_id},
    )
    assert cont_res.status_code == 200, cont_res.text
    assert captured_history_turns == [[]]
    assert all("ADMIN_HEALTH" not in fact and "PRIOR_TURN" not in fact for fact in captured_prompt_facts[0])


def test_artifact_ownership_transfer_and_deletion_redacts_cache_and_blocks_continuation(
    conv_auth_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transferring or revoking job, camera, recording, or scenario ownership must redact cached turns and block continuation."""
    client: TestClient = conv_auth_env["client"]
    job_id = conv_auth_env["job_id"]
    cam_id = conv_auth_env["camera_id"]
    sess_id = conv_auth_env["session_id"]
    scen_id = conv_auth_env["scenario_id"]
    store = security_store()

    op_a_csrf = _login(client, "operator-a")

    # Operator-A creates turns referencing each owned artifact type
    job_q = client.post(
        "/api/assistant/query",
        headers=op_a_csrf,
        json={"question": "Summarize this job's pedestrian counts", "job_id": job_id},
    )
    assert job_q.status_code == 200, job_q.text
    conv_job = job_q.json()["conversation_id"]
    assert "east_gate_sensitive_job" in json.dumps(job_q.json())

    cam_q = client.post(
        "/api/assistant/query",
        headers=op_a_csrf,
        json={"question": "Check South Lobby camera status", "camera_id": cam_id},
    )
    assert cam_q.status_code == 200, cam_q.text
    conv_cam = cam_q.json()["conversation_id"]

    rec_q = client.post(
        "/api/assistant/query",
        headers=op_a_csrf,
        json={"question": "Summarize historical recording archive", "session_id": sess_id},
    )
    assert rec_q.status_code == 200, rec_q.text
    conv_rec = rec_q.json()["conversation_id"]

    scen_q = client.post(
        "/api/assistant/query",
        headers=op_a_csrf,
        json={"question": "Summarize this synthetic simulation scenario", "scenario_id": scen_id},
    )
    assert scen_q.status_code == 200, scen_q.text
    conv_scen = scen_q.json()["conversation_id"]

    # Also test implicit citation (no explicit job_id/camera_id in request payload)
    implicit_q = client.post(
        "/api/assistant/query",
        headers=op_a_csrf,
        json={"question": "Summarize latest crowd occupancy counts and camera status"},
    )
    assert implicit_q.status_code == 200, implicit_q.text
    conv_implicit = implicit_q.json()["conversation_id"]
    assert any(c["source_id"] in {job_id, cam_id} for c in implicit_q.json()["citations"])

    # Transfer job, camera, recording, and scenario ownership to operator-b
    with store._connect() as conn:
        conn.execute("UPDATE ownership SET username=? WHERE kind='job' AND artifact=?", ("operator-b", job_id))
        conn.execute("UPDATE cameras SET owner_username=? WHERE id=?", ("operator-b", cam_id))
        conn.execute("UPDATE simulation_scenarios SET owner=? WHERE id=?", ("operator-b", scen_id))
    store.remove_artifact("live", sess_id, "admin-main", "recording_purged")

    op_a_identity = Identity("operator-a", "operator", 0)
    forbidden_markers = (
        "east_gate_sensitive_job",
        "South Lobby Cam",
        "Restricted Concourse Scenario",
        f"/analytics?job_id={job_id}",
        f"/reports?session={sess_id}",
    )

    # Every cached conversation must now redact prior answers, citations, and labels
    for cid in (conv_job, conv_cam, conv_rec, conv_scen, conv_implicit):
        http_conv = client.get(f"/api/assistant/conversations/{cid}")
        assert http_conv.status_code == 200, http_conv.text
        http_turn = http_conv.json()["turns"][0]["response"]
        assert http_turn["evidence_status"] == "access_denied"
        assert http_turn["citations"] == []
        assert "redacted" in http_turn["answer_summary"].lower()
        serialized_http = json.dumps(http_turn)
        for marker in forbidden_markers:
            assert marker not in serialized_http

        auth_conv = get_authorized_conversation(op_a_identity, cid)
        assert auth_conv.turns[0].response.evidence_status == "access_denied"
        assert auth_conv.turns[0].response.citations == []

        exported = export_authorized_conversation(op_a_identity, cid)
        assert exported["turns"][0]["response"]["evidence_status"] == "access_denied"
        assert exported["turns"][0]["response"]["citations"] == []
        serialized_export = json.dumps(exported["turns"][0]["response"])
        for marker in forbidden_markers:
            assert marker not in serialized_export

    # Continuing against any transferred/revoked explicit context fails with 404 before running
    for cid, extra in (
        (conv_job, {"job_id": job_id}),
        (conv_cam, {"camera_id": cam_id}),
        (conv_rec, {"session_id": sess_id}),
        (conv_scen, {"scenario_id": scen_id}),
    ):
        cont = client.post(
            "/api/assistant/query",
            headers=op_a_csrf,
            json={"question": "Follow up on this artifact", "conversation_id": cid, **extra},
        )
        assert cont.status_code == 404

    # Continuing without explicit IDs must not feed redacted prior_question into retrieval
    seen_history: list[list[AssistantConversationTurn]] = []
    orig_retrieve = assistant_retrieval.retrieve_evidence

    def spy_retrieve(
        identity: Identity,
        payload: AssistantQueryRequest,
        *,
        history_turns: list[AssistantConversationTurn] | None = None,
        request: Request | None = None,
    ) -> Any:
        seen_history.append(list(history_turns or []))
        return orig_retrieve(identity, payload, history_turns=history_turns, request=request)

    monkeypatch.setattr(assistant_service, "retrieve_evidence", spy_retrieve)
    cont_plain = client.post(
        "/api/assistant/query",
        headers=op_a_csrf,
        json={"question": "What else happened?", "conversation_id": conv_job},
    )
    assert cont_plain.status_code == 200
    assert seen_history == [[]]


def test_inflight_role_downgrade_and_session_revocation_abort_without_persisting(
    conv_auth_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-flight role downgrade or session revocation during retrieve/synthesize must reject (401/403) and never persist."""
    store = security_store()
    conv_id_role = str(uuid4())
    conv_id_session = str(uuid4())
    conv_id_cookie = str(uuid4())

    # Case 1: No request cookie, retrieve_evidence completes with system_health, synthesize_answer triggers downgrade -> 403, not stored
    admin_id = Identity("admin-target", "admin", 0)
    orig_synth = assistant_service.synthesize_answer

    def downgrade_during_synth(
        question: str,
        bundle: Any,
        *,
        allow_external_provider: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> Any:
        store.update_user_role("admin-target", "operator", actor="admin-main")
        return orig_synth(question, bundle, allow_external_provider=allow_external_provider, transport=transport)

    monkeypatch.setattr(assistant_service, "synthesize_answer", downgrade_during_synth)
    with pytest.raises(HTTPException) as exc_info:
        run_assistant_query(
            admin_id,
            AssistantQueryRequest(question="Summarize application health", conversation_id=conv_id_role),
        )
    assert exc_info.value.status_code == 403
    assert conversation_store().get_raw("admin-target", conv_id_role) is None

    # Restore role and verify Case 2: active cookie/session revoked by update_user_role mid-flight -> 401, not stored
    store.update_user_role("admin-target", "admin", actor="admin-main")
    token, logged_in_admin = store.login("admin-target", _PASSWORD) or (None, None)
    assert token is not None and logged_in_admin is not None
    req_with_cookie = _make_request_with_cookie(token)

    def revoke_via_role_update_mid_retrieve(
        identity: Identity,
        payload: AssistantQueryRequest,
        *,
        history_turns: list[AssistantConversationTurn] | None = None,
        request: Request | None = None,
    ) -> Any:
        bundle = assistant_retrieval.retrieve_evidence(identity, payload, history_turns=history_turns, request=request)
        store.update_user_role("admin-target", "viewer", actor="admin-main")
        return bundle

    monkeypatch.setattr(assistant_service, "synthesize_answer", orig_synth)
    monkeypatch.setattr(assistant_service, "retrieve_evidence", revoke_via_role_update_mid_retrieve)
    with pytest.raises(HTTPException) as exc_cookie:
        run_assistant_query(
            logged_in_admin,
            AssistantQueryRequest(question="Summarize application health", conversation_id=conv_id_cookie),
            request=req_with_cookie,
        )
    assert exc_cookie.value.status_code == 401
    assert conversation_store().get_raw("admin-target", conv_id_cookie) is None

    # Case 3: Operator-A session explicitly revoked during synthesize_answer -> 401, turn not stored
    op_token, op_id = store.login("operator-a", _PASSWORD) or (None, None)
    assert op_token is not None and op_id is not None
    monkeypatch.setattr(assistant_service, "retrieve_evidence", assistant_retrieval.retrieve_evidence)

    def revoke_session_mid_synth(
        question: str,
        bundle: Any,
        *,
        allow_external_provider: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> Any:
        store.revoke(op_token, "admin-main", account="operator-a")
        return orig_synth(question, bundle, allow_external_provider=allow_external_provider, transport=transport)

    monkeypatch.setattr(assistant_service, "synthesize_answer", revoke_session_mid_synth)
    with pytest.raises(HTTPException) as exc_revoked:
        run_assistant_query(
            op_id,
            AssistantQueryRequest(question="Check job counts", job_id=conv_auth_env["job_id"], conversation_id=conv_id_session),
            session_token=op_token,
        )
    assert exc_revoked.value.status_code == 401
    assert conversation_store().get_raw("operator-a", conv_id_session) is None


def test_inflight_artifact_transfer_and_account_deletion_prevent_persistence(
    conv_auth_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-flight artifact ownership transfer or account deletion must abort without storing a turn."""
    store = security_store()
    job_id = conv_auth_env["job_id"]
    op_a = Identity("operator-a", "operator", 0)
    conv_id = str(uuid4())
    orig_synth = assistant_service.synthesize_answer

    def transfer_job_mid_synth(
        question: str,
        bundle: Any,
        *,
        allow_external_provider: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> Any:
        with store._connect() as conn:
            conn.execute("UPDATE ownership SET username=? WHERE kind='job' AND artifact=?", ("operator-b", job_id))
        return orig_synth(question, bundle, allow_external_provider=allow_external_provider, transport=transport)

    monkeypatch.setattr(assistant_service, "synthesize_answer", transfer_job_mid_synth)
    with pytest.raises(HTTPException) as exc_xfer:
        run_assistant_query(
            op_a,
            AssistantQueryRequest(question="Check job", job_id=job_id, conversation_id=conv_id),
        )
    assert exc_xfer.value.status_code in {403, 404}
    assert conversation_store().get_raw("operator-a", conv_id) is None

    # Account deleted before context/get/delete/export -> 401
    with store._connect() as conn:
        conn.execute("DELETE FROM sessions WHERE username=?", ("viewer-a",))
        conn.execute("DELETE FROM users WHERE username=?", ("viewer-a",))
    deleted_id = Identity("viewer-a", "viewer", 0)
    for call in (
        lambda: _revalidate_identity(deleted_id),
        lambda: build_assistant_context(deleted_id),
        lambda: get_authorized_conversation(deleted_id, str(uuid4())),
        lambda: delete_authorized_conversation(deleted_id, str(uuid4())),
        lambda: export_authorized_conversation(deleted_id, str(uuid4())),
    ):
        with pytest.raises(HTTPException) as exc_del:
            call()
        assert exc_del.value.status_code == 401


def test_authorized_delete_and_concurrent_conversation_store_isolation(conv_auth_env: dict[str, Any]) -> None:
    """Enforce authorized deletion (404 cross-user) and atomic per-user ConversationStore locking."""
    store_backend = ConversationStore(max_conversations=8, max_turns=8)
    op_a = Identity("operator-a", "operator", 0)
    op_b = Identity("operator-b", "operator", 0)

    shared_conv_id = str(uuid4())
    dummy_resp = AssistantQueryResponse(
        conversation_id=shared_conv_id,
        turn_id=str(uuid4()),
        created_at=1.0,
        answer_summary="summary",
        sections=[AssistantSection(heading="H", epistemic_tag="measured", content="summary", bullets=[])],
        citations=[],
        evidence_status="grounded",
        provider_used=AssistantProviderUsed(
            provider="disabled",
            mode="grounded_deterministic",
            external_data_shared=False,
            disclosure="local",
        ),
    )
    turn_a = AssistantConversationTurn(
        turn_id=dummy_resp.turn_id,
        created_at=1.0,
        question="q",
        context=AssistantTurnContext(),
        response=dummy_resp,
    )
    store_backend.append_turn("operator-a", shared_conv_id, turn_a, now=1.0)

    # Cross-user delete / get / export fail with 404
    with pytest.raises(HTTPException) as exc_get:
        get_authorized_conversation(op_b, shared_conv_id, conv_store=store_backend)
    assert exc_get.value.status_code == 404

    with pytest.raises(HTTPException) as exc_del:
        delete_authorized_conversation(op_b, shared_conv_id, conv_store=store_backend)
    assert exc_del.value.status_code == 404

    # Concurrent attempt by operator-b to claim or append to operator-a's conversation_id is blocked atomically
    barrier = threading.Barrier(4)

    def race_append(user: str) -> str:
        barrier.wait()
        try:
            store_backend.append_turn(user, shared_conv_id, turn_a, now=2.0)
            return "ok"
        except HTTPException as exc:
            return f"http:{exc.status_code}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(race_append, ["operator-a", "operator-b", "operator-b", "operator-b"]))

    assert results[0] == "ok"
    assert results[1:] == ["http:404", "http:404", "http:404"]
    assert store_backend.owner_of(shared_conv_id) == "operator-a"

    # Authorized owner delete succeeds, subsequent access returns 404
    delete_authorized_conversation(op_a, shared_conv_id, conv_store=store_backend)
    with pytest.raises(HTTPException) as exc_after:
        get_authorized_conversation(op_a, shared_conv_id, conv_store=store_backend)
    assert exc_after.value.status_code == 404
