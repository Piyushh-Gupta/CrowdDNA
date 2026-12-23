"""M9.11 API integration tests for alert rules, incidents, RBAC, CSRF, exports, and notifications."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


def _write_clip(path: Path, *, frames: int = 12, width: int = 96, height: int = 72, fps: float = 12.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            x = 10 + (idx * 2) % 48
            cv2.rectangle(img, (x, 12), (x + 18, 56), (220, 220, 220), -1)
            writer.write(img)
    finally:
        writer.release()


def _login(client: TestClient, username: str, password: str = "OperatorPass#123!") -> dict[str, str]:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


@pytest.fixture()
def alerts_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    replay_root = tmp_path / "replays"
    _write_clip(replay_root / "gate_a.mp4")

    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replay_root))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(tmp_path / "live"))
    monkeypatch.setenv("CROWDDNA_JOBS_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")

    import crowdflow_dna.api.app as app_mod
    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.security as sec_mod
    import crowdflow_dna.live.admission as adm_mod
    import crowdflow_dna.live.session as sess_mod

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m911", "admin", "OperatorPass#123!", bootstrap=True)
    store.create_user("operator-a", "operator", "OperatorPass#123!", actor="admin-m911")
    store.create_user("operator-b", "operator", "OperatorPass#123!", actor="admin-m911")
    store.create_user("viewer-a", "viewer", "OperatorPass#123!", actor="admin-m911")

    monkeypatch.setattr(live_mod, "inference_admission", adm_mod.InferenceAdmission())
    monkeypatch.setattr(sess_mod, "inference_admission", live_mod.inference_admission)
    live_mod._sessions.clear()
    live_mod._active_ws_per_session.clear()
    live_mod._active_ws_total = 0

    app = app_mod.create_app()
    try:
        with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
            yield client
    finally:
        live_mod.stop_live_sessions()
        live_mod._sessions.clear()
        sec_mod._store_at.cache_clear()


def test_alert_rules_incidents_rbac_csrf_and_analytics_api(alerts_api_env: TestClient) -> None:
    """Verify full M9.11 REST API endpoints, RBAC boundaries, CSRF enforcement, and exports."""
    client = alerts_api_env
    admin_csrf = _login(client, "admin-m911")

    sources_res = client.get("/api/live/sources")
    assert sources_res.status_code == 200, sources_res.text
    replay_source = next(s["id"] for s in sources_res.json() if s.get("kind") == "replay")

    cam_res = client.post(
        "/api/cameras",
        headers=admin_csrf,
        json={
            "display_name": "South Atrium",
            "source_id": replay_source,
            "owner_username": "operator-a",
        },
    )
    assert cam_res.status_code == 201, cam_res.text
    cam_id = cam_res.json()["id"]

    # Operator-A logs in and creates a rule
    op_a_csrf = _login(client, "operator-a")
    # Missing CSRF rejected
    no_csrf = client.post(
        "/api/alerts/rules",
        json={
            "name": "Occupancy Check",
            "scope_kind": "camera",
            "camera_id": cam_id,
            "metric_kind": "estimated_count",
            "operator": "gte",
            "threshold_value": 10.0,
        },
    )
    assert no_csrf.status_code == 403

    rule_res = client.post(
        "/api/alerts/rules",
        headers=op_a_csrf,
        json={
            "name": "South Atrium Threshold",
            "scope_kind": "camera",
            "camera_id": cam_id,
            "metric_kind": "estimated_count",
            "operator": "gte",
            "threshold_value": 12.0,
            "severity": "warning",
            "persistence_s": 2.0,
        },
    )
    assert rule_res.status_code == 201, rule_res.text
    rule = rule_res.json()
    assert rule["version"] == 1

    # Patch rule with stale expected_version returns 409; valid version returns 200 v2
    stale_patch = client.patch(
        f"/api/alerts/rules/{rule['id']}",
        headers=op_a_csrf,
        json={"expected_version": 99, "threshold_value": 14.0},
    )
    assert stale_patch.status_code == 409
    good_patch = client.patch(
        f"/api/alerts/rules/{rule['id']}",
        headers=op_a_csrf,
        json={"expected_version": 1, "threshold_value": 14.0},
    )
    assert good_patch.status_code == 200
    assert good_patch.json()["version"] == 2

    # Create manual incident + promote correlated group
    manual_res = client.post(
        "/api/alerts/incidents",
        headers=op_a_csrf,
        json={
            "title": "Blocked Exit Doorway",
            "description": "Manual verification requested",
            "severity": "critical",
            "camera_id": cam_id,
        },
    )
    assert manual_res.status_code == 201, manual_res.text
    inc_id = manual_res.json()["id"]
    assert manual_res.json()["evidence_classification"] == "operator_confirmed_incident"

    promo_res = client.post(
        "/api/alerts/incidents/promote-correlation",
        headers=op_a_csrf,
        json={
            "correlated_group_id": "corr-west-01",
            "title": "Simultaneous Corridor Spike",
            "camera_ids": [cam_id],
        },
    )
    assert promo_res.status_code == 201, promo_res.text
    assert promo_res.json()["evidence_classification"] == "correlated_temporal_evidence"

    # Cross-owner isolation: operator-b gets 404 on operator-a rule & incident
    op_b_csrf = _login(client, "operator-b")
    assert client.get(f"/api/alerts/rules/{rule['id']}").status_code == 404
    assert client.get(f"/api/alerts/incidents/{inc_id}").status_code == 404
    assert client.post(
        f"/api/alerts/incidents/{inc_id}/transition",
        headers=op_b_csrf,
        json={"target_status": "acknowledged"},
    ).status_code == 404

    # Viewer receives 403 on all mutations (strict read-only boundary)
    viewer_csrf = _login(client, "viewer-a")
    assert client.post(
        "/api/alerts/incidents",
        headers=viewer_csrf,
        json={"title": "Viewer attempt"},
    ).status_code == 403
    assert client.put(
        "/api/alerts/preferences",
        headers=viewer_csrf,
        json={"min_severity": "critical", "include_experimental": False},
    ).status_code == 403
    assert client.get("/api/alerts/notifications").status_code == 200

    # Operator-a updates notification preferences, completes lifecycle transition, note, analytics, notification read & exports
    op_a_csrf = _login(client, "operator-a")
    assert client.put(
        "/api/alerts/preferences",
        headers=op_a_csrf,
        json={"min_severity": "info", "include_experimental": True},
    ).status_code == 200
    tr_ack = client.post(
        f"/api/alerts/incidents/{inc_id}/transition",
        headers=op_a_csrf,
        json={"target_status": "acknowledged", "note": "Investigating camera view"},
    )
    assert tr_ack.status_code == 200
    assert tr_ack.json()["status"] == "acknowledged"
    assert tr_ack.json()["first_response_s"] is not None

    note_res = client.post(
        f"/api/alerts/incidents/{inc_id}/notes",
        headers=op_a_csrf,
        json={"note": "Dispatched marshals to doorway"},
    )
    assert note_res.status_code == 200
    assert any(entry["action"] == "note_added" for entry in note_res.json()["audit_trail"])

    tr_res = client.post(
        f"/api/alerts/incidents/{inc_id}/transition",
        headers=op_a_csrf,
        json={"target_status": "resolved", "resolution_reason": "Doorway cleared"},
    )
    assert tr_res.status_code == 200
    assert tr_res.json()["status"] == "resolved"
    assert tr_res.json()["resolution_s"] is not None

    analytics_res = client.get("/api/alerts/incidents/analytics")
    assert analytics_res.status_code == 200
    summary = analytics_res.json()
    assert summary["total_incidents"] == 2
    assert summary["resolved_count"] == 1
    assert summary["response_sample_count"] == 1
    assert summary["mean_ack_s"] is not None

    notif_res = client.get("/api/alerts/notifications")
    assert notif_res.status_code == 200
    assert notif_res.json()["unread_count"] >= 1
    read_all = client.post("/api/alerts/notifications/read-all", headers=op_a_csrf)
    assert read_all.status_code == 200
    assert client.get("/api/alerts/notifications").json()["unread_count"] == 0

    csv_export = client.get("/api/alerts/incidents/export?format=csv")
    assert csv_export.status_code == 200
    assert "Blocked Exit Doorway" in csv_export.text
    json_export = client.get("/api/alerts/incidents/export?format=json")
    assert json_export.status_code == 200
    assert json_export.json()["total"] == 2

    del_rule = client.delete(f"/api/alerts/rules/{rule['id']}", headers=op_a_csrf)
    assert del_rule.status_code == 204
    # Historical incident remains intact after rule deletion
    assert client.get(f"/api/alerts/incidents/{inc_id}").status_code == 200


def test_live_session_observation_sink_evaluates_rules_end_to_end(alerts_api_env: TestClient) -> None:
    """Verify LiveSession allocated via API routes evaluates enabled alert rules through observation_sink."""
    import time

    import crowdflow_dna.api.routes.live as live_mod
    from crowdflow_dna.alerts.evaluator import alert_evaluator

    client = alerts_api_env
    admin_csrf = _login(client, "admin-m911")
    sources_res = client.get("/api/live/sources")
    assert sources_res.status_code == 200
    replay_source = next(s["id"] for s in sources_res.json() if s.get("kind") == "replay")

    cam = client.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Concourse Live Hook", "source_id": replay_source, "owner_username": "operator-a"},
    ).json()

    op_a_csrf = _login(client, "operator-a")
    rule = client.post(
        "/api/alerts/rules",
        headers=op_a_csrf,
        json={
            "name": "Concourse Count Spike",
            "scope_kind": "camera",
            "camera_id": cam["id"],
            "metric_kind": "estimated_count",
            "operator": "gte",
            "threshold_value": 5.0,
            "persistence_s": 0.0,
            "cooldown_s": 10.0,
            "severity": "critical",
        },
    ).json()

    try:
        src = live_mod._source(replay_source)
        with live_mod._lock:
            from crowdflow_dna.live.schemas import SessionConfig

            sess = live_mod._allocate_session_locked(
                SessionConfig(source_id=replay_source),
                src,
                owner_username="operator-a",
                actor_username="operator-a",
                camera_id=cam["id"],
            )
        assert sess._observation_sink is not None
        now = time.time()
        # Stale observation must not trigger
        sess._observation_sink(
            {
                "valid": True,
                "fresh": False,
                "captured_at": now,
                "timestamp_s": 1.0,
                "estimated_count": 20,
                "source_frame_index": 1,
            },
            {},
        )
        assert client.get("/api/alerts/incidents").json()["total"] == 0

        # Fresh valid observation triggers rule and fans out notification
        sess._observation_sink(
            {
                "valid": True,
                "fresh": True,
                "captured_at": now + 1.0,
                "timestamp_s": 2.0,
                "estimated_count": 9,
                "source_frame_index": 2,
            },
            {},
        )
        listed = client.get("/api/alerts/incidents").json()
        assert listed["total"] == 1
        assert listed["items"][0]["rule_id"] == rule["id"]
        assert client.get("/api/alerts/notifications").json()["unread_count"] == 1
    finally:
        alert_evaluator.clear_rule(rule["id"])
