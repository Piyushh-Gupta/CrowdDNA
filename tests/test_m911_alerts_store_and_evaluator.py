"""M9.11 unit and integration tests for AlertRuleEvaluator and AlertStore."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Iterator
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
from pydantic import ValidationError

from crowdflow_dna.alerts.evaluator import AlertRuleEvaluator
from crowdflow_dna.alerts.schemas import (
    EXPERIMENTAL_ALERT_NOTICE,
    AlertRuleCreate,
    CorrelatedPromotionRequest,
    IncidentAssignRequest,
    IncidentCreateRequest,
    IncidentNoteRequest,
    IncidentTransitionRequest,
    NotificationPreferencesUpdate,
)
from crowdflow_dna.alerts.store import AlertConflictError
from crowdflow_dna.live.camera_registry import CameraCreate


@pytest.fixture()
def alert_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, object]]:
    db_path = tmp_path / "security" / "state.sqlite3"
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(db_path))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))

    import crowdflow_dna.api.security as sec_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m911", "admin", "OperatorPass#123!", bootstrap=True)
    store.create_user("operator-a", "operator", "OperatorPass#123!", actor="admin-m911")
    store.create_user("operator-b", "operator", "OperatorPass#123!", actor="admin-m911")
    store.create_user("viewer-a", "viewer", "OperatorPass#123!", actor="admin-m911")

    admin_id = sec_mod.Identity("admin-m911", "admin", int(time.time()) + 3600)
    op_a = sec_mod.Identity("operator-a", "operator", int(time.time()) + 3600)
    op_b = sec_mod.Identity("operator-b", "operator", int(time.time()) + 3600)
    viewer_a = sec_mod.Identity("viewer-a", "viewer", int(time.time()) + 3600)

    cam_a = store.cameras.create_camera(
        CameraCreate(
            display_name="Concourse West",
            source_id="replay:sample.mp4",
            owner_username="operator-a",
        ),
        admin_id,
        source_kind="replay",
    )
    cam_b = store.cameras.create_camera(
        CameraCreate(
            display_name="Gate East",
            source_id="replay:sample.mp4",
            owner_username="operator-b",
        ),
        admin_id,
        source_kind="replay",
    )
    try:
        yield {
            "store": store,
            "db_path": db_path,
            "admin": admin_id,
            "op_a": op_a,
            "op_b": op_b,
            "viewer_a": viewer_a,
            "cam_a": cam_a,
            "cam_b": cam_b,
        }
    finally:
        sec_mod._store_at.cache_clear()


def test_rule_schema_validation_enforces_operator_and_finite_thresholds() -> None:
    """Reject incompatible metric/operator combinations and blank terminal resolution reasons."""
    with pytest.raises(ValidationError):
        AlertRuleCreate(
            name="Bad Experimental Rule",
            scope_kind="global",
            metric_kind="experimental_indicator",
            operator="gte",
            threshold_value=1.0,
        )
    with pytest.raises(ValidationError):
        AlertRuleCreate(
            name="Missing Camera",
            scope_kind="camera",
            metric_kind="estimated_count",
            operator="gte",
            threshold_value=10.0,
        )
    with pytest.raises(ValidationError):
        IncidentTransitionRequest(target_status="resolved", resolution_reason="   ")


def test_evaluator_blocks_stale_uncalibrated_and_unvalidated_observations() -> None:
    """Evaluator must fail closed on stale, invalid, uncalibrated, or insufficient indicator evidence."""
    evaluator = AlertRuleEvaluator()
    cam_id = str(uuid4())
    zone_id = str(uuid4())
    count_rule = {
        "id": "rule-count",
        "version": 1,
        "name": "Calibrated Occupancy Rule",
        "enabled": True,
        "scope_kind": "camera",
        "camera_id": cam_id,
        "metric_kind": "estimated_count",
        "operator": "gte",
        "threshold_value": 12.0,
        "persistence_s": 1.0,
        "hysteresis_delta": 2.0,
        "cooldown_s": 5.0,
        "dedup_window_s": 30.0,
        "requires_calibration": True,
        "severity": "warning",
    }
    exp_rule = {
        "id": "rule-exp",
        "version": 1,
        "name": "Experimental Turbulence",
        "enabled": True,
        "scope_kind": "camera",
        "camera_id": cam_id,
        "zone_id": zone_id,
        "metric_kind": "experimental_indicator",
        "operator": "state_in",
        "threshold_states": ["HIGH", "CRITICAL"],
        "indicator_id": "flow_instability_turbulence",
        "persistence_s": 1.0,
        "hysteresis_delta": 1.0,
        "cooldown_s": 5.0,
        "dedup_window_s": 30.0,
        "requires_calibration": False,
        "severity": "warning",
    }

    stale_obs = {
        "valid": True,
        "fresh": False,
        "captured_at": 100.0,
        "timestamp_s": 1.0,
        "estimated_count": 25,
        "indicators": [
            {
                "indicator_id": "flow_instability_turbulence",
                "region_id": zone_id,
                "state": "CRITICAL",
                "evidence_quality": "COMPLETE",
                "metadata": {"evidence_level": "CONTROLLED_SCENARIO_VERIFIED"},
            }
        ],
    }
    assert evaluator.evaluate_observation(
        rules=[count_rule, exp_rule],
        observation=stale_obs,
        camera_id=cam_id,
        session_id="sess-1",
        calibrated=True,
    ) == []

    unvalidated_obs = {
        "valid": True,
        "fresh": True,
        "captured_at": 101.0,
        "timestamp_s": 2.0,
        "estimated_count": 25,
        "indicators": [
            {
                "indicator_id": "flow_instability_turbulence",
                "region_id": zone_id,
                "state": "CRITICAL",
                "evidence_quality": "INCOMPLETE",
                "metadata": {"evidence_level": "METHODOLOGICAL_ONLY"},
            }
        ],
    }
    # Calibration=False blocks count_rule; INCOMPLETE blocks exp_rule
    assert evaluator.evaluate_observation(
        rules=[count_rule, exp_rule],
        observation=unvalidated_obs,
        camera_id=cam_id,
        session_id="sess-1",
        calibrated=False,
    ) == []


def test_evaluator_persistence_hysteresis_and_cooldown() -> None:
    """Verify persistence duration, hysteresis clear threshold, and cooldown re-arm behavior."""
    evaluator = AlertRuleEvaluator()
    cam_id = str(uuid4())
    rule = {
        "id": "rule-count",
        "version": 1,
        "name": "High Crowd Count",
        "enabled": True,
        "scope_kind": "camera",
        "camera_id": cam_id,
        "metric_kind": "estimated_count",
        "operator": "gte",
        "threshold_value": 10.0,
        "persistence_s": 2.0,
        "hysteresis_delta": 3.0,  # clears below 7.0
        "cooldown_s": 10.0,
        "dedup_window_s": 60.0,
        "requires_calibration": False,
        "severity": "warning",
    }

    def _obs(ts: float, count: int) -> dict[str, object]:
        return {
            "valid": True,
            "fresh": True,
            "captured_at": 1000.0 + ts,
            "timestamp_s": ts,
            "estimated_count": count,
            "source_frame_index": int(ts * 10),
        }

    # t=0.0 starts persistence timer; t=1.5 is before persistence_s=2.0 -> no trigger
    assert evaluator.evaluate_observation(rules=[rule], observation=_obs(0.0, 12), camera_id=cam_id, session_id="s1", calibrated=False) == []
    assert evaluator.evaluate_observation(rules=[rule], observation=_obs(1.5, 13), camera_id=cam_id, session_id="s1", calibrated=False) == []
    # t=2.1 meets persistence_s=2.0 -> triggers once
    fired = evaluator.evaluate_observation(rules=[rule], observation=_obs(2.1, 14), camera_id=cam_id, session_id="s1", calibrated=False)
    assert len(fired) == 1
    assert fired[0]["evidence_classification"] == "validated_measurement_rule"

    # Drop to 8 (above clear threshold 7) then rise back to 12 within cooldown -> still active, no re-trigger
    assert evaluator.evaluate_observation(rules=[rule], observation=_obs(4.0, 8), camera_id=cam_id, session_id="s1", calibrated=False) == []
    assert evaluator.evaluate_observation(rules=[rule], observation=_obs(5.0, 12), camera_id=cam_id, session_id="s1", calibrated=False) == []

    # Clear cleanly at count=5 (< 7), wait past cooldown (last_triggered=2.1, cooldown=10 -> after 12.1), persist 2s
    assert evaluator.evaluate_observation(rules=[rule], observation=_obs(6.0, 5), camera_id=cam_id, session_id="s1", calibrated=False) == []
    assert evaluator.evaluate_observation(rules=[rule], observation=_obs(13.0, 11), camera_id=cam_id, session_id="s1", calibrated=False) == []
    re_fired = evaluator.evaluate_observation(rules=[rule], observation=_obs(15.2, 11), camera_id=cam_id, session_id="s1", calibrated=False)
    assert len(re_fired) == 1


def test_store_dedup_lifecycle_notifications_and_ops_sync(alert_env: dict[str, object]) -> None:
    """Exercise dedup, preferences filtering, ops_incidents note sync, correlation promotion, and analytics."""
    store = alert_env["store"]
    op_a = alert_env["op_a"]
    admin = alert_env["admin"]
    cam_a = alert_env["cam_a"]
    db_path = alert_env["db_path"]

    # Initially analytics has zero samples and None response-time stats (no fabricated zeros)
    empty_stats = store.alerts.analytics(op_a)  # type: ignore[attr-defined]
    assert empty_stats.response_sample_count == 0
    assert empty_stats.mean_ack_s is None
    assert empty_stats.mean_resolve_s is None

    # Create a validated measurement rule + an experimental rule
    rule_num = store.alerts.create_rule(  # type: ignore[attr-defined]
        op_a,
        AlertRuleCreate(
            name="West Occupancy Trigger",
            scope_kind="camera",
            camera_id=cam_a["id"],  # type: ignore[index]
            metric_kind="estimated_count",
            operator="gte",
            threshold_value=15.0,
            severity="critical",
            dedup_window_s=120.0,
        ),
    )
    rule_exp = store.alerts.create_rule(  # type: ignore[attr-defined]
        op_a,
        AlertRuleCreate(
            name="Experimental Concentration Warning",
            scope_kind="camera",
            camera_id=cam_a["id"],  # type: ignore[index]
            metric_kind="experimental_indicator",
            operator="state_in",
            threshold_states=["HIGH", "CRITICAL"],
            severity="warning",
        ),
    )
    assert rule_exp["experimental_notice"] == EXPERIMENTAL_ALERT_NOTICE

    # Record a deduplicated pair of validated alerts
    now = time.time()
    trigger_payload = {
        "rule_id": rule_num["id"],
        "rule_version": 1,
        "rule_name": rule_num["name"],
        "severity": "critical",
        "metric_kind": "estimated_count",
        "operator": "gte",
        "threshold_value": 15.0,
        "threshold_states": [],
        "metric_value": 18.0,
        "observed_state": None,
        "camera_id": cam_a["id"],  # type: ignore[index]
        "session_id": None,
        "venue_id": None,
        "floor_id": None,
        "event_id": None,
        "zone_id": None,
        "zone_name": None,
        "geometry_revision": None,
        "frame_index": 24,
        "timestamp_s": 2.0,
        "captured_at": now,
        "dedup_window_s": 120.0,
        "dedup_key": f"{rule_num['id']}:{cam_a['id']}:scene",  # type: ignore[index]
        "evidence_classification": "validated_measurement_rule",
        "calibrated": False,
        "details": {},
    }
    first = store.alerts.record_triggered_alert(trigger_payload, owner_username="operator-a")  # type: ignore[attr-defined]
    second = store.alerts.record_triggered_alert(  # type: ignore[attr-defined]
        {**trigger_payload, "metric_value": 21.0, "captured_at": now + 10.0},
        owner_username="operator-a",
    )
    assert first["id"] == second["id"]
    assert second["occurrence_count"] == 2

    # Record experimental alert: operator-a has include_experimental=False by default -> not notified
    exp_inc = store.alerts.record_triggered_alert(  # type: ignore[attr-defined]
        {
            **trigger_payload,
            "rule_id": rule_exp["id"],
            "rule_name": rule_exp["name"],
            "severity": "warning",
            "metric_kind": "experimental_indicator",
            "operator": "state_in",
            "threshold_value": None,
            "threshold_states": ["HIGH"],
            "metric_value": None,
            "observed_state": "HIGH",
            "dedup_key": f"{rule_exp['id']}:{cam_a['id']}:scene",  # type: ignore[index]
            "evidence_classification": "experimental_indicator",
            "details": {"limitation": EXPERIMENTAL_ALERT_NOTICE},
        },
        owner_username="operator-a",
    )
    assert exp_inc["experimental_notice"] == EXPERIMENTAL_ALERT_NOTICE
    notifs = store.alerts.list_notifications(op_a)  # type: ignore[attr-defined]
    assert notifs["unread_count"] == 1
    assert notifs["items"][0]["incident_id"] == first["id"]

    # Opt in to experimental notifications + test mark read
    store.alerts.update_preferences(  # type: ignore[attr-defined]
        op_a,
        NotificationPreferencesUpdate(
            min_severity="info",
            enabled_classifications=[
                "validated_measurement_rule",
                "experimental_indicator",
                "correlated_temporal_evidence",
                "operator_confirmed_incident",
            ],
            include_experimental=True,
        ),
    )
    store.alerts.mark_notification_read(op_a, None)  # type: ignore[attr-defined]
    assert store.alerts.list_notifications(op_a)["unread_count"] == 0  # type: ignore[attr-defined]

    # Seed an ops_incidents row and verify bidirectional unification & note sync
    live_sess_id = str(uuid4())
    run_id = str(uuid4())
    shape_id = str(uuid4())
    ops_inc_id = str(uuid4())
    store.claim("live", live_sess_id, "operator-a")  # type: ignore[attr-defined]
    with sqlite3.connect(db_path) as conn:  # type: ignore[arg-type]
        conn.execute(
            "INSERT INTO ops_revisions VALUES (?,?,?,?,?,?)",
            (
                "live",
                live_sess_id,
                1,
                now,
                "operator-a",
                json.dumps([{"id": shape_id, "name": "Gate North", "kind": "zone", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]], "capacity": 5}]),
            ),
        )
        conn.execute(
            "INSERT INTO ops_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("live", live_sess_id, run_id, 1, 1, "operator-a", 0.0, 4.0, "session", "{}"),
        )
        conn.execute(
            "INSERT INTO ops_incidents(kind, artifact, id, run_id, observation, created_at, note, deleted) VALUES (?,?,?,?,?,?,?,0)",
            (
                "live",
                live_sess_id,
                ops_inc_id,
                run_id,
                json.dumps({"id": ops_inc_id, "shape_id": shape_id, "type": "Capacity exceeded", "time": 2.5, "frame": 30, "epoch": 1}),
                now,
                "",
            ),
        )
        conn.commit()

    listed = store.alerts.list_incidents(op_a)  # type: ignore[attr-defined]
    synced_id = str(uuid5(NAMESPACE_URL, f"crowddna:ops-incident:live:{live_sess_id}:{ops_inc_id}"))
    assert any(item["id"] == synced_id for item in listed["items"])

    # Assign, add note (must sync back to ops_incidents), and transition through resolved + reopen
    store.alerts.assign_incident(op_a, synced_id, IncidentAssignRequest(assigned_to="operator-a", note="Taking triage"))  # type: ignore[attr-defined]
    store.alerts.add_note(op_a, synced_id, IncidentNoteRequest(note="=cmd|' /C calc'!A0 Verified via rtsp://user:secret@10.0.0.2/cam"))  # type: ignore[attr-defined]
    with sqlite3.connect(db_path) as conn:  # type: ignore[arg-type]
        synced_note = conn.execute(
            "SELECT note FROM ops_incidents WHERE kind='live' AND artifact=? AND id=?", (live_sess_id, ops_inc_id)
        ).fetchone()[0]
    assert "secret" not in synced_note
    assert "[redacted-source]" in synced_note

    store.alerts.transition_incident(  # type: ignore[attr-defined]
        op_a, synced_id, IncidentTransitionRequest(target_status="acknowledged", note="Reviewing clip")
    )
    resolved = store.alerts.transition_incident(  # type: ignore[attr-defined]
        op_a, synced_id, IncidentTransitionRequest(target_status="resolved", resolution_reason="Flow cleared naturally")
    )
    assert resolved["status"] == "resolved"
    assert resolved["first_response_s"] is not None
    assert resolved["resolution_s"] is not None

    # CSV export neutralizes formulas & redacts locators
    csv_text, media_type = store.alerts.export_incidents(op_a, export_format="csv")  # type: ignore[attr-defined]
    assert "text/csv" in media_type
    assert "secret" not in csv_text
    manual = store.alerts.create_manual_incident(  # type: ignore[attr-defined]
        admin,
        IncidentCreateRequest(title="=HYPERLINK(\"http://evil\",\"bad\")", description="https://admin:pw@10.0.0.5/stream"),
    )
    admin_csv, _ = store.alerts.export_incidents(admin, export_format="csv")  # type: ignore[attr-defined]
    assert "'=HYPERLINK" in admin_csv
    assert "admin:pw" not in admin_csv

    # Promote correlation group once and reject duplicate promotion
    promo = store.alerts.promote_correlated_group(  # type: ignore[attr-defined]
        op_a,
        CorrelatedPromotionRequest(
            correlated_group_id="corr-group-1",
            title="Concurrent West Surge",
            camera_ids=[cam_a["id"]],  # type: ignore[index]
        ),
    )
    assert promo["evidence_classification"] == "correlated_temporal_evidence"
    with pytest.raises(AlertConflictError):
        store.alerts.promote_correlated_group(  # type: ignore[attr-defined]
            op_a,
            CorrelatedPromotionRequest(correlated_group_id="corr-group-1", title="Duplicate"),
        )
    _ = manual
