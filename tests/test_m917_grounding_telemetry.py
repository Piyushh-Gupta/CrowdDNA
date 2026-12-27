"""M9.17 grounding, telemetry schema accuracy, and semantic claim validation tests."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from starlette.requests import Request

from crowdflow_dna.api.jobs.manager import JobManager, JobRecord, set_job_manager
from crowdflow_dna.api.routes import live
from crowdflow_dna.api.schemas.inference import (
    CalibrationStatusDTO,
    InferenceResultDTO,
    JobStatusEnum,
    TimelineEntryDTO,
    VideoMetadataDTO,
)
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.assistant import retrieval
from crowdflow_dna.assistant.retrieval import EvidenceBundle, retrieve_evidence, validate_provider_claims
from crowdflow_dna.assistant.schemas import (
    AssistantConversationTurn,
    AssistantProviderUsed,
    AssistantQueryRequest,
    AssistantQueryResponse,
    AssistantTurnContext,
)
from crowdflow_dna.live.camera_registry import CameraCreate
from crowdflow_dna.queueing.schemas import QueueDefinition
from crowdflow_dna.queueing.store import QueueStore
from crowdflow_dna.simulation.schemas import (
    SimulationConfig,
    SimulationLayout,
    SimulationResult,
    SimulationSummary,
)
from crowdflow_dna.simulation.store import ScenarioCreate, SimulationStore


def _dummy_request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/api/assistant/query", "headers": []})


@pytest.fixture()
def grounding_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """Provision isolated storage and identities for grounding & telemetry tests."""
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "recordings"))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))
    replay_root = tmp_path / "replays"
    replay_root.mkdir(parents=True, exist_ok=True)
    (replay_root / "gate_clip.mp4").write_bytes(b"fixture")
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replay_root))
    monkeypatch.setattr(live, "_sessions", {})

    store = security_store()
    store.create_user("admin-g", "admin", "GroundingPass!123", bootstrap=True)
    store.create_user("op-g", "operator", "GroundingPass!123", actor="admin-g")

    manager = JobManager(max_workers=1, storage_dir=tmp_path / "jobs")
    set_job_manager(manager)
    try:
        yield {
            "tmp_path": tmp_path,
            "store": store,
            "manager": manager,
            "admin": Identity("admin-g", "admin", 0),
            "operator": Identity("op-g", "operator", 0),
        }
    finally:
        manager.shutdown()
        set_job_manager(None)


def test_admin_health_telemetry_schema_and_unavailable_formatting(
    grounding_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read authoritative admin_health keys and render missing/NaN values as 'unavailable'."""
    admin = grounding_env["admin"]
    payload = AssistantQueryRequest(question="Summarize system health, workers, database, storage, and CPU.")

    full_overview = {
        "checked_at": 1760000000.0,
        "overall_status": "degraded",
        "degraded_reasons": ["1 offline inference job(s) failed."],
        "database": {"status": "healthy", "quick_check": "ok", "latency_ms": 1.42},
        "storage": {"utilization_pct": 34.5},
        "resources": {
            "system_cpu_pct": 21.5,
            "process_rss_mib": 188.25,
            "ram_available_mib": 4096.0,
        },
        "workers": {
            "offline_jobs": {
                "status": "active",
                "worker_alive": True,
                "processing": 2,
                "pending": 3,
                "completed": 7,
                "failed": 1,
            },
            "live_inference": {"status": "active", "active_sessions": 1, "max_live": 2},
            "simulation": {
                "status": "idle",
                "worker_available": True,
                "running": 0,
                "queued": 0,
                "failed": 0,
            },
        },
        "errors": [{"category": "offline_job"}],
    }
    monkeypatch.setattr(retrieval, "collect_admin_overview", lambda _req: full_overview)
    bundle = retrieve_evidence(admin, payload, request=_dummy_request())

    health_sec = next(s for s in bundle.sections if s.epistemic_tag == "system_health")
    joined = "\n".join(health_sec.bullets)
    assert "processing=2" in joined
    assert "pending=3" in joined
    assert "completed=7" in joined
    assert "failed=1" in joined
    assert "worker_alive=True" in joined
    assert "status=healthy" in joined
    assert "quick_check=ok" in joined
    assert "latency=1.42 ms" in joined
    assert "active_sessions=1" in joined
    assert "max_live=2" in joined
    assert "Storage utilization: 34.5%" in joined
    assert "system_cpu=21.5%" in joined
    assert "process_rss=188.25 MiB" in joined
    assert "ram_available=4096 MiB" in joined
    assert "None" not in joined

    # Metric-value pairing check rejects swapped admin fields (e.g. claiming processing=7 when completed=7)
    ok_claim, err_ok = validate_provider_claims(
        "Offline processing is 2 with pending 3 and system cpu 21.5%.",
        bundle,
    )
    assert ok_claim is True
    assert err_ok is None

    bad_swap, err_swap = validate_provider_claims(
        "Offline processing is 7 and cpu is 34.5%.",
        bundle,
    )
    assert bad_swap is False
    assert err_swap is not None

    # Missing, None, and NaN telemetry fields MUST render as "unavailable", never "None%", "None", or 0
    missing_overview = {
        "checked_at": 1760000001.0,
        "overall_status": "degraded",
        "degraded_reasons": [],
        "database": {"status": "unavailable", "quick_check": None, "latency_ms": None},
        "storage": {"utilization_pct": None},
        "resources": {
            "system_cpu_pct": float("nan"),
            "process_rss_mib": None,
            "ram_available_mib": float("inf"),
        },
        "workers": {
            "offline_jobs": {"status": "unavailable", "worker_alive": False},
            "live_inference": {"status": "idle", "active_sessions": None, "max_live": None},
            "simulation": {"status": "unavailable", "worker_available": False},
        },
        "errors": [],
    }
    monkeypatch.setattr(retrieval, "collect_admin_overview", lambda _req: missing_overview)
    missing_bundle = retrieve_evidence(admin, payload, request=_dummy_request())
    missing_text = "\n".join(missing_bundle.sections[0].bullets)
    assert "None" not in missing_text
    assert "nan" not in missing_text.lower()
    assert "processing=unavailable" in missing_text
    assert "pending=unavailable" in missing_text
    assert "latency=unavailable" in missing_text
    assert "Storage utilization: unavailable" in missing_text
    assert "system_cpu=unavailable" in missing_text
    assert "process_rss=unavailable" in missing_text
    assert "ram_available=unavailable" in missing_text

    # Because cpu was unavailable, pairing cpu with 0 (from errors=0) must be rejected
    bad_cpu, _ = validate_provider_claims("System cpu is 0%.", missing_bundle)
    assert bad_cpu is False


def test_operational_and_simulation_collectors_avoid_fabricated_defaults_and_schema_errors(
    grounding_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify job, live camera, queue, and completed simulation collectors match backend schemas."""
    store = grounding_env["store"]
    manager: JobManager = grounding_env["manager"]
    op = grounding_env["operator"]
    admin = grounding_env["admin"]

    # 1. Job with missing fps (0.0) and calibrated=True with calibrated_area_m2=None
    job_id = str(uuid4())
    store.claim("job", job_id, "op-g")
    with manager._lock:
        manager._jobs[job_id] = JobRecord(
            job_id=job_id,
            status=JobStatusEnum.COMPLETED,
            created_at=datetime.now(timezone.utc),
            source_filename="hallway_9123.mp4",
            counting_mode="hybrid",
            result=InferenceResultDTO(
                timeline=[
                    TimelineEntryDTO(
                        frame_index=0,
                        timestamp_s=0.0,
                        pedestrian_count=11,
                        active_tracks=7,
                        density_assisted_count=13,
                        density_map_count=12.4,
                        density_ped_m2=0.85,
                        mean_speed_mps=1.15,
                    )
                ],
                peak_count=13,
                metadata=VideoMetadataDTO(fps=0.0, width=640, height=480, frame_count=1, duration_seconds=1.0),
                calibration=CalibrationStatusDTO(is_calibrated=True, calibrated_area_m2=None),
            ),
        )

    job_bundle = retrieve_evidence(
        op,
        AssistantQueryRequest(question="Summarize job occupancy", job_id=uuid4() if False else job_id),
    )
    job_text = "\n".join(b for s in job_bundle.sections for b in s.bullets)
    assert "fps=unavailable" in job_text
    assert "25.0 fps" not in job_text
    assert "calibrated area unavailable" in job_text
    assert "uncalibrated pixel-space proxy" not in job_text
    assert job_bundle.calibrated_any is True
    assert "9123" not in job_bundle.allowed_numbers

    # 2. Live camera with empty metrics dict -> frames must say 'unavailable', never 0 or None
    cam = store.cameras.create_camera(
        CameraCreate(display_name="Cam 4444", source_id="replay:gate_clip.mp4", owner_username="op-g"),
        admin,
        source_kind="replay",
    )
    cam_id = str(cam["id"])
    monkeypatch.setattr(
        retrieval,
        "camera_session_snapshot",
        lambda _cid, _sid=None: (
            object(),
            {
                "state": "streaming",
                "metrics": {},
                "metadata": {"calibration": "IMAGE_PROXY"},
                "config": {"counting_mode": "discrete_tracking"},
                "observation": {
                    "fresh": True,
                    "age_ms": None,
                    "estimated_count": 5,
                    "active_tracks": None,
                    "pedestrian_count": 5,
                    "timestamp_s": 2.0,
                },
            },
        ),
    )
    cam_bundle = retrieve_evidence(op, AssistantQueryRequest(question="Check camera status", camera_id=cam_id))
    cam_text = "\n".join(b for s in cam_bundle.sections for b in s.bullets)
    assert "captured=unavailable" in cam_text
    assert "analyzed=unavailable" in cam_text
    assert "dropped=unavailable" in cam_text
    assert "active_tracks=unavailable" in cam_text
    assert "None" not in cam_text
    assert "4444" not in cam_bundle.allowed_numbers

    # 3. Queue with observed_wait_mean_s=0.0 (falsy) and services=None
    fake_defn = QueueDefinition(
        id=uuid4(),
        revision=2,
        name="Entry Queue 3333",
        camera_id=cam_id,
        region={"id": uuid4(), "name": "Queue Zone", "kind": "zone", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]},
        entry_gate={"id": uuid4(), "name": "Entry Gate", "kind": "line", "points": [[0.1, 0.2], [0.4, 0.2]]},
        exit_gate={"id": uuid4(), "name": "Exit Gate", "kind": "line", "points": [[0.1, 0.4], [0.4, 0.4]]},
        created_at=1700000000.0,
        created_by="op-g",
    )

    class _FakeQueueSess:
        session_id = str(uuid4())
        revision = 2
        updated_at = 1700000100.0

    class _FakeQueueReport:
        measurement_status = "observed"
        summary = {
            "estimated_queue_length": 4,
            "arrivals": 6,
            "services": None,
            "observed_wait_mean_s": 0.0,
            "estimated_wait_s": None,
            "arrival_rate_per_min": None,
            "timestamp_s": 12.0,
        }

    monkeypatch.setattr(QueueStore, "list_definitions", lambda *_a, **_kw: [fake_defn])
    monkeypatch.setattr(QueueStore, "sessions", lambda *_a, **_kw: [_FakeQueueSess()])
    monkeypatch.setattr(QueueStore, "session", lambda *_a, **_kw: _FakeQueueReport())

    q_bundle = retrieve_evidence(op, AssistantQueryRequest(question="Check queue metrics"))
    q_sec = next(s for s in q_bundle.sections if "Queue" in s.heading)
    q_line = q_sec.bullets[0]
    assert "wait_s=0" in q_line
    assert "services=unavailable" in q_line
    assert "arrival_rate_per_min=unavailable" in q_line
    assert "None" not in q_line
    assert "3333" not in q_bundle.allowed_numbers

    # 4. Simulation scenario with completed SimulationSummary (uses actual schema attributes!)
    sim_store = SimulationStore(store._connect, store._audit)
    scenario = sim_store.create_scenario(
        op,
        ScenarioCreate(
            name="Concourse Sim 2222",
            config=SimulationConfig(
                layout=SimulationLayout(width_m=12.0, height_m=8.0, entrances=[[1.0, 4.0]], exits=[[11.0, 4.0]]),
            ),
        ),
    )

    class _FakeSimRun:
        id = uuid4()
        scenario_id = scenario.id
        seed = 42
        status = "completed"
        result = SimulationResult(
            engine="pysocialforce",
            assumptions=("Constant inflow",),
            frames=(),
            summary=SimulationSummary(
                spawned_total=20,
                exited_total=18,
                remaining=2,
                peak_occupancy=15,
                peak_density_people_per_m2=0.45,
                average_exit_rate_per_minute=36.0,
                peak_queue_length=3,
                mean_service_wait_s=None,
                mean_slow_fraction=0.1,
            ),
        )

    monkeypatch.setattr(SimulationStore, "runs", lambda *_a, **_kw: [_FakeSimRun()])
    monkeypatch.setattr(SimulationStore, "run", lambda *_a, **_kw: _FakeSimRun())

    sim_bundle = retrieve_evidence(
        op,
        AssistantQueryRequest(question="Summarize synthetic scenario", scenario_id=scenario.id),
    )
    sim_sec = next(s for s in sim_bundle.sections if s.epistemic_tag == "synthetic")
    assert "peak_occupancy=15" in sim_sec.bullets[0]
    assert "exited_total=18/20" in sim_sec.bullets[0]
    assert "mean_service_wait=unavailable" in sim_sec.bullets[0]
    assert "None" not in sim_sec.bullets[0]
    assert sim_bundle.has_synthetic is True
    assert sim_bundle.has_operational is False
    assert "2222" not in sim_bundle.allowed_numbers


def test_validate_provider_claims_excludes_untrusted_numbers_and_enforces_semantics(
    grounding_env: dict[str, Any],
) -> None:
    """Reject untrusted/question numbers, uncalibrated physical units, hallucinated incidents/forecasts, synthetic conflation, and metric swaps."""
    store = grounding_env["store"]
    manager: JobManager = grounding_env["manager"]
    op = grounding_env["operator"]

    job_id = str(uuid4())
    store.claim("job", job_id, "op-g")
    timeline = [
        TimelineEntryDTO(
            frame_index=i,
            timestamp_s=float(i),
            pedestrian_count=10 + (i % 4),  # mean=11.5, peak=13
            active_tracks=8 + (i % 2),      # mean=8.5, peak=9
            density_assisted_count=14,      # mean=14, peak=14
            density_map_count=12.5,
            estimation_method="DENSITY_ASSISTED_HYBRID",
        )
        for i in range(6)  # < 8 points -> forecast will be INSUFFICIENT_DATA
    ]
    with manager._lock:
        manager._jobs[job_id] = JobRecord(
            job_id=job_id,
            status=JobStatusEnum.COMPLETED,
            created_at=datetime.now(timezone.utc),
            source_filename="untrusted_clip_6666.mp4",
            counting_mode="hybrid",
            result=InferenceResultDTO(
                timeline=timeline,
                peak_count=14,
                metadata=VideoMetadataDTO(fps=25.0, width=1280, height=720, frame_count=6, duration_seconds=6.0),
                calibration=CalibrationStatusDTO(is_calibrated=False),
            ),
        )

    prior_turn = AssistantConversationTurn(
        turn_id="t-0",
        created_at=1700000000.0,
        question="Was count 7777 in the prior turn?",
        context=AssistantTurnContext(job_id=job_id),
        response=AssistantQueryResponse(
            conversation_id=str(uuid4()),
            turn_id="t-0",
            created_at=1700000001.0,
            answer_summary="Prior summary.",
            evidence_status="grounded",
            provider_used=AssistantProviderUsed(
                provider="disabled",
                mode="grounded_deterministic",
                external_data_shared=False,
                delivery_status="not_attempted",
                disclosure="Local",
            ),
        ),
    )

    bundle = retrieve_evidence(
        op,
        AssistantQueryRequest(
            question="Is occupancy 8888 and what is the forecast for the next 15 seconds?",
            job_id=job_id,
        ),
        history_turns=[prior_turn],
    )

    # Numbers from question (8888, 15), prior turn (7777), and untrusted filename (6666) MUST be excluded
    for forbidden in ("8888", "7777", "6666", "15"):
        assert forbidden not in bundle.allowed_numbers
        ok, reason = validate_provider_claims(f"Observed count was {forbidden}.", bundle)
        assert ok is False
        assert reason is not None

    # Valid grounded summary passes
    ok_valid, err_valid = validate_provider_claims(
        "Completed hybrid analysis spans 6 frames with mode-selected peak 14, active tracks peak 9, "
        "and no incidents detected. Forecast status INSUFFICIENT_DATA with 6 observations.",
        bundle,
    )
    assert ok_valid is True, err_valid

    # Uncalibrated physical units paired with authoritative numbers MUST be rejected
    for unit_text in (
        "Crowd density reached 9 ped/m^2.",
        "Density was 6 ped/m².",
        "Observed 14 pedestrians/m^2.",
        "Mean flow speed was 6 m/s.",
        "Speed measured at 6 mps.",
    ):
        ok_u, err_u = validate_provider_claims(unit_text, bundle)
        assert ok_u is False, f"Expected rejection for: {unit_text}"
        assert err_u is not None

    # Hallucinated incidents / alerts / critical warnings when has_incidents=False MUST be rejected
    for inc_text in (
        "Detected 6 active incidents in the concourse.",
        "Critical warning triggered during analysis.",
        "An alert was raised at the gate.",
    ):
        ok_i, err_i = validate_provider_claims(inc_text, bundle)
        assert ok_i is False, f"Expected rejection for: {inc_text}"
        assert err_i is not None

    # Hallucinated forecast horizon predictions when has_forecast_points=False MUST be rejected
    for pred_text in (
        "Predicted occupancy is 14 pedestrians.",
        "Forecast reaches 14 at +5s.",
        "Forecasted count of 9 over horizon.",
    ):
        ok_p, err_p = validate_provider_claims(pred_text, bundle)
        assert ok_p is False, f"Expected rejection for: {pred_text}"
        assert err_p is not None

    # Swapped metric-value pairings MUST be rejected
    for swap_text in (
        "active_tracks=14 during peak.",
        "pedestrian_count reached 9.",
        "density_assisted_count was 9.",
    ):
        ok_s, err_s = validate_provider_claims(swap_text, bundle)
        assert ok_s is False, f"Expected rejection for: {swap_text}"
        assert err_s is not None

    # Synthetic-only bundle rejecting operational framing while allowing explicit isolation wording
    syn_bundle = EvidenceBundle(
        evidence_status="grounded",
        answer_summary="Synthetic scenario estimated 14 agents.",
        allowed_numbers={"14"},
        has_synthetic=True,
        has_operational=False,
    )
    assert validate_provider_claims("Measured occupancy was 14.", syn_bundle)[0] is False
    assert validate_provider_claims("Live camera observed 14 pedestrians.", syn_bundle)[0] is False
    assert validate_provider_claims("Observed pedestrians reached 14.", syn_bundle)[0] is False
    assert (
        validate_provider_claims(
            "Synthetic scenario estimated 14 agents; does not represent measured occupancy.",
            syn_bundle,
        )[0]
        is True
    )


def test_adversarial_unit_attached_decimals_parenthetical_metric_swaps_and_clause_edges() -> None:
    """Block unit-attached/decimal/parenthetical bypasses while accepting legitimate formatted spans and negations."""
    span_bundle = EvidenceBundle(
        evidence_status="grounded",
        answer_summary="Completed offline analysis contains 12 frames over 1.25s–4.50s in IMAGE_PROXY mode.",
        allowed_numbers={"5", "7", "12", "18", "1.25", "4.50"},
        authoritative_claims=[
            {"metric": "active_tracks_mean", "value": 5, "tokens": ["5"]},
            {"metric": "active_tracks_peak", "value": 7, "tokens": ["7"]},
            {"metric": "pedestrian_count_mean", "value": 12, "tokens": ["12"]},
            {"metric": "pedestrian_count_peak", "value": 18, "tokens": ["18"]},
        ],
        has_operational=True,
        has_incidents=False,
        has_forecast_points=False,
    )

    # Legitimate unit-attached decimals and passive incident negation MUST pass
    assert validate_provider_claims(span_bundle.answer_summary, span_bundle)[0] is True
    assert validate_provider_claims("Incidents and alerts were not detected over 1.25s–4.50s.", span_bundle)[0] is True

    # Unit-attached / underscore / decimal truncation numbers MUST be rejected
    for bypass_text in (
        "Job latency was 999ms.",
        "Stream cam_999.mp4 had alert_777.",
        "Job span was 12.999s.",
        "Forecast is 999pedestrians.",
        "active_tracks mean=12, peak=18.",
        "active_tracks (persistent tracker IDs): mean=12, peak=18.",
        "active_tracks (tracks): 12.",
        "Without doubt, an incident occurred.",
        "Forecast status is INSUFFICIENT_DATA, and occupancy will reach 12.",
    ):
        ok, _ = validate_provider_claims(bypass_text, span_bundle)
        assert ok is False, f"Expected adversarial claim rejection for: {bypass_text}"
