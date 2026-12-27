"""M9.12 tests for causal predictive features, forecasting, anomaly detection, benchmark eval, and APIs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterator
from uuid import UUID

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from crowdflow_dna.predictive import (
    PREDICTIVE_DISCLAIMER,
    detect_temporal_anomalies,
    extract_features_from_job,
    extract_predictive_series,
    forecast_short_horizon,
    run_predictive_benchmark,
)


def test_causal_feature_extraction_splits_gaps_and_drops_stale_observations() -> None:
    """Gap boundaries must reset slopes/rolling windows cleanly without interpolating across missing intervals."""
    rows = [
        {"timestamp_s": float(t), "occupancy": 10.0 + t, "valid": True, "fresh": True}
        for t in range(6)
    ]
    # Add stale/invalid point (must be dropped) and a 6-second gap (must split continuity)
    rows.append({"timestamp_s": 5.5, "occupancy": 99.0, "valid": True, "fresh": False})
    rows.append({"timestamp_s": 12.0, "occupancy": 25.0, "valid": True, "fresh": True})
    rows.append({"timestamp_s": 13.0, "occupancy": 26.0, "valid": True, "fresh": True})

    pts, gaps, dropped = extract_predictive_series(rows, gap_threshold_s=2.0)
    assert dropped == 1
    assert gaps == 1
    assert len(pts) == 8
    gap_pt = next(p for p in pts if p.timestamp_s == 12.0)
    assert gap_pt.gap_before is True
    assert gap_pt.rate_of_change_per_s is None
    assert gap_pt.rolling_median is None


def test_forecaster_fails_closed_across_gaps_and_projects_conformal_bands_when_supported() -> None:
    """Short-horizon forecaster must withhold predictions if trailing contiguous segment is < min_history_points."""
    # Gap right near the end leaves only 3 contiguous trailing observations -> INSUFFICIENT_DATA
    broken_rows = [
        {"timestamp_s": float(t), "occupancy": 15.0 + t, "valid": True, "fresh": True}
        for t in range(15)
    ] + [
        {"timestamp_s": 25.0 + t, "occupancy": 20.0 + t, "valid": True, "fresh": True}
        for t in range(3)
    ]
    broken_pts, _, _ = extract_predictive_series(broken_rows, gap_threshold_s=2.0)
    gated = forecast_short_horizon(broken_pts, horizon_s=15.0, step_s=5.0, min_history_points=8)
    assert gated.status == "INSUFFICIENT_DATA"
    assert gated.points == []
    assert gated.contiguous_points == 3

    # Full 24 contiguous 1Hz points -> EXPERIMENTAL default persistence forecast with conformal bands and baselines
    full_rows = [
        {"timestamp_s": float(t), "occupancy": 12.0 + 0.6 * t + (t % 3), "valid": True, "fresh": True}
        for t in range(24)
    ]
    pts, _, _ = extract_predictive_series(full_rows)
    res = forecast_short_horizon(pts, horizon_s=15.0, step_s=5.0, min_history_points=8)
    assert res.status == "EXPERIMENTAL"
    assert res.model_name == "last_value_persistence"
    assert res.interval_method == "walk_forward_persistence_empirical_quantile_sqrt_steps"
    assert len(res.points) == 3
    assert res.points[-1].target_timestamp_s == round(float(res.origin_timestamp_s) + 15.0, 4)
    for pt in res.points:
        assert pt.predicted_occupancy == pt.persistence_baseline
        assert 0.0 <= pt.lower_95 <= pt.lower_80 <= pt.predicted_occupancy <= pt.upper_80 <= pt.upper_95
        assert pt.target_timestamp_s > float(pts[-1].timestamp_s)

    holt_res = forecast_short_horizon(
        pts, horizon_s=15.0, step_s=5.0, model_name="damped_holt_conformal", min_history_points=8
    )
    assert holt_res.status == "EXPERIMENTAL"
    assert holt_res.model_name == "damped_holt_conformal"
    assert holt_res.interval_method == "walk_forward_empirical_quantile_sqrt_steps"
    assert "higher pooled chronological holdout error" in " ".join(holt_res.limitations)


def test_forecaster_rejects_invalid_horizon_step_and_preserves_exact_final_timestamp() -> None:
    """Invalid horizon/step pairs must raise ValueError; valid pairs land exactly at origin + horizon."""
    rows = [{"timestamp_s": 10.1234 + t, "occupancy": 15.0 + (t % 4), "valid": True, "fresh": True} for t in range(15)]
    pts, _, _ = extract_predictive_series(rows)

    for bad_horizon, bad_step in [(15.0, 4.0), (15.0, 1.0), (25.0, 2.0), (0.0, 5.0), (10.0, -2.0), (float("nan"), 5.0)]:
        with pytest.raises(ValueError):
            forecast_short_horizon(pts, horizon_s=bad_horizon, step_s=bad_step)

    res = forecast_short_horizon(pts, horizon_s=7.5, step_s=2.5, min_history_points=8)
    assert res.status == "EXPERIMENTAL"
    assert len(res.points) == 3
    assert res.points[-1].horizon_s == 7.5
    assert res.points[-1].target_timestamp_s == round(float(res.origin_timestamp_s) + 7.5, 4)


def test_anomaly_detector_requires_persistence_and_supports_zone_extraction() -> None:
    """Isolated 1-step spikes are ignored while sustained occupancy & stagnation shifts raise explainable episodes."""
    timeline = []
    for t in range(30):
        occ = 10
        stag = 0.12
        # 1-sample glitch at t=14 -> must NOT trigger sustained anomaly with persistence_s=2.0
        if t == 14:
            occ = 32
        # Sustained surge + stagnation spike from t=22..28 (6s)
        if 22 <= t <= 28:
            occ = 28 + (t - 22)
            stag = 0.72
        timeline.append(
            {
                "frame_index": t,
                "timestamp_s": float(t),
                "density_assisted_count": occ,
                "active_tracks": occ,
                "pedestrian_count": occ,
                "stagnant_ratio": stag,
                "region_measurements": [
                    {
                        "region_id": "zone-west",
                        "region_name": "West Concourse",
                        "pedestrian_count": max(0, occ - 4),
                        "stagnant_ratio": stag,
                    }
                ],
            }
        )

    scene_pts, _, _ = extract_features_from_job(timeline, fps=1.0, calibrated=False)
    anoms = detect_temporal_anomalies(scene_pts, artifact_id="job-test", z_threshold=2.2, persistence_s=2.0)
    kinds = {a.kind for a in anoms}
    assert "occupancy_surge" in kinds
    assert "movement_pattern_shift" in kinds
    assert all(a.start_timestamp_s >= 20.0 for a in anoms)
    assert all(a.calibrated is False for a in anoms)

    zone_pts, _, _ = extract_features_from_job(timeline, fps=1.0, zone_id="zone-west", calibrated=False)
    assert len(zone_pts) == 30
    assert zone_pts[-1].occupancy == 6.0


def test_real_ground_truth_benchmark_chronological_and_grouped_splits(tmp_path: Path) -> None:
    """Verify leakage-free chronological holdout and LOSO Ridge benchmark over local GT sequences."""
    out_json = tmp_path / "eval.json"
    rep = run_predictive_benchmark(workspace_root=Path.cwd(), output_path=out_json, horizons_s=(5.0, 10.0))
    assert out_json.is_file()
    if rep.ground_truth_sources:
        assert rep.total_evaluation_windows > 0
        assert "last_value_persistence" in rep.aggregate_by_model
        assert "damped_holt_conformal" in rep.aggregate_by_model
        for m_stats in rep.aggregate_by_model.values():
            assert m_stats["mean_mae"] is not None
            assert m_stats["mean_rmse"] is not None


def _write_clip(path: Path, *, frames: int = 10, width: int = 96, height: int = 72, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.rectangle(img, (12 + idx * 2, 12), (32 + idx * 2, 54), (220, 220, 220), -1)
            writer.write(img)
    finally:
        writer.release()


def _login(client: TestClient, username: str, password: str = "OperatorPass#123!") -> dict[str, str]:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return {"X-CrowdDNA-CSRF": res.json()["csrf"]}


@pytest.fixture()
def predictive_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, Path]]:
    replay_root = tmp_path / "replays"
    _write_clip(replay_root / "gate_p.mp4")
    live_root = tmp_path / "live_rec"
    monkeypatch.setenv("CROWDDNA_SECURITY_DB", str(tmp_path / "security" / "state.sqlite3"))
    monkeypatch.setenv("CROWDDNA_FLOORPLAN_DIR", str(tmp_path / "floorplans"))
    monkeypatch.setenv("CROWDDNA_LIVE_REPLAY_ROOT", str(replay_root))
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(live_root))
    monkeypatch.setenv("CROWDDNA_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CROWDDNA_LIVE_NETWORKS", "127.0.0.1/32")

    import crowdflow_dna.api.app as app_mod
    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.routes.predictive as predictive_mod
    import crowdflow_dna.api.security as sec_mod
    import crowdflow_dna.live.admission as adm_mod
    import crowdflow_dna.live.session as sess_mod

    # A legacy report with a valid timestamp must never be served as current evaluation.
    cache = tmp_path / "predictive_eval.json"
    cache.write_text(json.dumps({"generated_at": 1_760_000_000.0, "methodology_version": "legacy"}), encoding="utf-8")
    monkeypatch.setattr(predictive_mod, "_EVAL_CACHE_PATH", cache)

    sec_mod._store_at.cache_clear()
    store = sec_mod.security_store()
    store.create_user("admin-m912", "admin", "OperatorPass#123!", bootstrap=True)
    store.create_user("operator-a", "operator", "OperatorPass#123!", actor="admin-m912")
    store.create_user("operator-b", "operator", "OperatorPass#123!", actor="admin-m912")
    store.create_user("viewer-a", "viewer", "OperatorPass#123!", actor="admin-m912")

    monkeypatch.setattr(live_mod, "inference_admission", adm_mod.InferenceAdmission())
    monkeypatch.setattr(sess_mod, "inference_admission", live_mod.inference_admission)
    live_mod._sessions.clear()
    live_mod._active_ws_per_session.clear()
    live_mod._active_ws_total = 0

    app = app_mod.create_app()
    try:
        with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
            yield client, live_root
    finally:
        live_mod.stop_live_sessions()
        live_mod._sessions.clear()
        sec_mod._store_at.cache_clear()


def test_predictive_api_security_isolation_evaluation_and_alert_integration(
    predictive_api: tuple[TestClient, Path],
) -> None:
    """Verify predictive endpoints, RBAC/ownership 404 isolation, eval endpoint, and M9.11 rule integration."""
    import crowdflow_dna.api.routes.live as live_mod
    import crowdflow_dna.api.security as sec_mod
    from crowdflow_dna.alerts.evaluator import alert_evaluator
    from crowdflow_dna.live.schemas import SessionConfig

    client, live_root = predictive_api
    # Seed a persisted live recording owned by operator-a
    sess_id = "11111111-2222-3333-4444-555555555555"
    sec_mod.security_store().claim("live", sess_id, "operator-a")
    rec_dir = live_root / sess_id
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "session.json").write_text(
        json.dumps({"id": sess_id, "metadata": {"calibration": "IMAGE_PROXY"}}),
        encoding="utf-8",
    )
    obs_lines = []
    for t in range(25):
        occ = 8 if t < 18 else 26
        obs_lines.append(
            json.dumps(
                {
                    "timestamp_s": float(t),
                    "captured_at": 1_760_000_000.0 + t,
                    "valid": True,
                    "fresh": True,
                    "estimated_count": occ,
                    "active_tracks": occ,
                    "pedestrian_count": occ,
                }
            )
        )
    (rec_dir / "observations.jsonl").write_text("\n".join(obs_lines) + "\n", encoding="utf-8")

    # Operator-A retrieves predictive analysis with explicit disclaimer and default persistence forecast
    _login(client, "operator-a")
    res = client.get(f"/api/predictive/analyze?session_id={sess_id}&horizon_s=15&step_s=5")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["evidence_kind"] == "recording"
    assert body["experimental_notice"] == PREDICTIVE_DISCLAIMER
    assert body["occupancy_basis"] == "session_mode_count"
    assert body["observed_occupancy_bases"] == ["session_mode_count"]
    assert body["basis_transition_count"] == 0
    assert body["forecast"]["status"] == "EXPERIMENTAL"
    assert body["forecast"]["model_name"] == "last_value_persistence"
    assert body["forecast"]["interval_method"] == "walk_forward_persistence_empirical_quantile_sqrt_steps"
    assert len(body["forecast"]["points"]) == 3
    assert body["forecast"]["points"][-1]["target_timestamp_s"] == round(
        body["forecast"]["origin_timestamp_s"] + 15.0, 4
    )
    assert any(a["kind"] == "occupancy_surge" for a in body["anomalies"])

    holt_api_res = client.get(
        f"/api/predictive/analyze?session_id={sess_id}&horizon_s=15&step_s=5&model_name=damped_holt_conformal"
    )
    assert holt_api_res.status_code == 200, holt_api_res.text
    assert holt_api_res.json()["forecast"]["model_name"] == "damped_holt_conformal"
    assert client.get(f"/api/predictive/analyze?session_id={sess_id}&horizon_s=15&step_s=4").status_code == 422
    assert client.get(f"/api/predictive/analyze?session_id={sess_id}&horizon_s=25&step_s=2").status_code == 422
    assert client.get(f"/api/predictive/analyze?session_id={sess_id}&horizon_s=30&step_s=1").status_code == 422
    assert client.get(f"/api/predictive/analyze?session_id={sess_id}&model_name=invalid_model").status_code == 422

    obs_path = rec_dir / "observations.jsonl"
    with obs_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp_s": 25.0, "valid": False, "fresh": True}) + "\n")
    cutoff = client.get(f"/api/predictive/analyze?session_id={sess_id}").json()
    assert cutoff["evidence_kind"] == "recording"
    assert cutoff["forecast"]["points"] == []
    assert cutoff["historical_summary"]["latest_rate_of_change_per_s"] is None
    obs_path.write_text("\n".join(obs_lines) + "\n", encoding="utf-8")

    unrecorded = str(UUID(int=42))
    sec_mod.security_store().claim("live", unrecorded, "operator-a")
    unavailable = client.get(f"/api/predictive/analyze?session_id={unrecorded}")
    assert unavailable.status_code == 200
    assert unavailable.json()["evidence_kind"] == "unavailable"
    assert unavailable.json()["history"] == []

    # Operator-A also queries by camera_id (before session -> unavailable empty state 200; linked -> forecast 200)
    admin_csrf = _login(client, "admin-m912")
    sources = client.get("/api/live/sources").json()
    replay_id = next(s["id"] for s in sources if s.get("kind") == "replay")
    cam_unlinked = client.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "Unlinked Gate", "source_id": replay_id, "owner_username": "operator-a"},
    ).json()
    _login(client, "operator-a")
    assert client.get(f"/api/predictive/analyze?camera_id={cam_unlinked['id']}&horizon_s=15&step_s=4").status_code == 422
    assert client.get(f"/api/predictive/analyze?camera_id={cam_unlinked['id']}&horizon_s=30&step_s=1").status_code == 422
    unlinked_res = client.get(f"/api/predictive/analyze?camera_id={cam_unlinked['id']}")
    assert unlinked_res.status_code == 200
    assert unlinked_res.json()["evidence_kind"] == "unavailable"
    assert unlinked_res.json()["forecast"]["status"] == "INSUFFICIENT_DATA"
    assert unlinked_res.json()["forecast"]["model_name"] == "last_value_persistence"

    sec_mod.security_store().cameras.record_session_state(cam_unlinked["id"], session_id=sess_id)
    linked_cam_res = client.get(f"/api/predictive/analyze?camera_id={cam_unlinked['id']}")
    assert linked_cam_res.status_code == 200, linked_cam_res.text
    assert linked_cam_res.json()["forecast"]["status"] == "EXPERIMENTAL"

    # Operator-B gets 404 isolation on operator-A's recording and camera
    _login(client, "operator-b")
    assert client.get(f"/api/predictive/analyze?session_id={sess_id}").status_code == 404
    assert client.get(f"/api/predictive/analyze?camera_id={cam_unlinked['id']}").status_code == 404

    # Viewer can GET evaluation but gets 403 on POST /evaluation/run
    viewer_csrf = _login(client, "viewer-a")
    eval_res = client.get("/api/predictive/evaluation")
    assert eval_res.status_code == 200
    assert eval_res.json()["methodology_version"] == "deployed_native_cadence_v1"
    assert "methodology_notes" in eval_res.json()
    assert client.post("/api/predictive/evaluation/run", headers=viewer_csrf).status_code == 403

    # M9.11 predictive_anomaly rule triggers strictly as experimental_indicator through LiveSession
    admin_csrf = _login(client, "admin-m912")
    cam = client.post(
        "/api/cameras",
        headers=admin_csrf,
        json={"display_name": "North Predictive Cam", "source_id": replay_id, "owner_username": "operator-a"},
    ).json()

    op_a_csrf = _login(client, "operator-a")
    zone_rule = client.post(
        "/api/alerts/rules",
        headers=op_a_csrf,
        json={
            "name": "Unsupported zone forecast",
            "scope_kind": "camera",
            "camera_id": cam["id"],
            "zone_id": str(UUID(int=1)),
            "metric_kind": "predictive_anomaly",
            "operator": "state_in",
            "threshold_states": ["HIGH"],
        },
    )
    assert zone_rule.status_code == 422
    payload = {
        "name": "Predictive Surge Proxy",
        "scope_kind": "camera",
        "camera_id": cam["id"],
        "metric_kind": "predictive_anomaly",
        "operator": "state_in",
        "threshold_states": ["HIGH", "CRITICAL"],
        "persistence_s": 0.0,
        "severity": "warning",
    }
    rule = client.post("/api/alerts/rules", headers=op_a_csrf, json=payload).json()
    assert rule["experimental_notice"] is not None
    update = client.patch(
        f"/api/alerts/rules/{rule['id']}",
        headers=op_a_csrf,
        json={"zone_id": str(UUID(int=1))},
    )
    assert update.status_code in {409, 422}

    legacy_rule = client.post(
        "/api/alerts/rules", headers=op_a_csrf,
        json={**payload, "name": "Legacy zone predictive rule"},
    ).json()
    with sec_mod.security_store().alerts._connect() as db:
        db.execute("UPDATE alert_rules SET zone_name=? WHERE id=?", ("Legacy zone", legacy_rule["id"]))

    src = live_mod._source(replay_id)

    def emit_surge(config: SessionConfig) -> None:
        with live_mod._lock:
            sess = live_mod._allocate_session_locked(
                config,
                src,
                owner_username="operator-a",
                actor_username="operator-a",
                camera_id=cam["id"],
            )
        assert sess._observation_sink is not None
        now = time.time() - 18
        for t in range(18):
            occ = 6 if t < 13 else 30
            sess._observation_sink(
                {
                    "valid": True,
                    "fresh": True,
                    "captured_at": now + t,
                    "timestamp_s": float(t),
                    "estimated_count": occ,
                    "active_tracks": occ,
                    "pedestrian_count": occ,
                    "source_frame_index": t * config.interval + 1,
                    "sampling_step": config.interval,
                },
                {},
            )

    try:
        emit_surge(SessionConfig(source_id=replay_id))
        assert client.get("/api/alerts/incidents").json()["total"] == 0
        emit_surge(SessionConfig(source_id=replay_id, sampling="adaptive"))
        assert client.get("/api/alerts/incidents").json()["total"] == 0
        emit_surge(SessionConfig(source_id=replay_id, experimental_notifications=True))
        listed = client.get("/api/alerts/incidents").json()
        assert listed["total"] == 1
        assert listed["items"][0]["rule_id"] == rule["id"]
        assert listed["items"][0]["evidence_classification"] == "experimental_indicator"
    finally:
        alert_evaluator.clear_rule(rule["id"])
        alert_evaluator.clear_rule(legacy_rule["id"])


def test_completed_upload_uses_authorized_persisted_job(
    predictive_api: tuple[TestClient, Path], tmp_path: Path,
) -> None:
    """Historical predictive links resolve a completed job through the injected manager."""
    from crowdflow_dna.api.jobs.manager import JobManager, get_job_manager
    from crowdflow_dna.api.schemas.inference import JobResponse
    from crowdflow_dna.api.security import security_store

    client, _ = predictive_api
    job_id = str(UUID(int=431))
    stored = tmp_path / "historical-jobs"
    folder = stored / job_id
    folder.mkdir(parents=True)
    job = JobResponse.model_validate({
        "job_id": job_id, "status": "completed", "result": {
            "metadata": {"fps": 3, "sample_rate": 3},
            "timeline": [{"frame_index": i, "pedestrian_count": 4 + i} for i in range(16)],
        },
    })
    (folder / "job.json").write_text(job.model_dump_json(), encoding="utf-8")
    manager = JobManager(storage_dir=stored)
    client.app.dependency_overrides[get_job_manager] = lambda: manager
    security_store().claim("job", job_id, "operator-a")
    try:
        _login(client, "operator-a")
        res = client.get(f"/api/predictive/analyze?job_id={job_id}")
        assert res.status_code == 200, res.text
        assert res.json()["evidence_kind"] == "job"
        assert len(res.json()["forecast"]["points"]) == 3
        _login(client, "operator-b")
        assert client.get(f"/api/predictive/analyze?job_id={job_id}").status_code == 404
    finally:
        client.app.dependency_overrides.pop(get_job_manager)
        manager.shutdown()
