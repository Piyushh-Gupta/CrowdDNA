"""Regression coverage for predictive continuity on historical and live observations."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from crowdflow_dna.api.routes import predictive
from crowdflow_dna.api.security import Identity, SecurityStore
from crowdflow_dna.predictive import (
    detect_temporal_anomalies,
    extract_features_from_job,
    extract_features_from_live_rows,
    extract_predictive_series,
    forecast_short_horizon,
)
from crowdflow_dna.predictive.forecaster import count_basis_transitions


def test_legacy_job_fallback_preserves_sampled_frame_cadence() -> None:
    """Processed ordinals preserve old jobs and reveal a missing sampled frame."""
    rows = [{"frame_index": i, "pedestrian_count": 8} for i in (*range(12), 13)]
    points, gaps, dropped = extract_features_from_job(rows, fps=10.0, sampling_step=3)

    assert dropped == 0
    assert gaps == 1
    assert points[11].timestamp_s == 3.3
    assert points[12].timestamp_s == 3.9
    assert points[-1].gap_before
    assert forecast_short_horizon(points[:-1]).points
    assert forecast_short_horizon(points).points == []


@pytest.mark.parametrize("sampling", ["fixed", "adaptive"])
def test_recording_uses_only_proven_fixed_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sampling: str,
) -> None:
    """Only a fixed recording manifest is evidence of the legacy sampling step."""
    session_id = uuid4()
    root = tmp_path / "recordings" / str(session_id)
    root.mkdir(parents=True)
    (root / "session.json").write_text(json.dumps({
        "id": str(session_id), "config": {"sampling": sampling, "interval": 3},
    }), encoding="utf-8")
    rows = [
        {
            "timestamp_s": (ordinal - 1) / 10.0, "source_frame_index": ordinal,
            "observation": i + 1, "valid": True, "fresh": True, "estimated_count": 12,
        }
        for i, ordinal in enumerate([*range(1, 34, 3), 37])
    ]
    (root / "observations.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    store = SecurityStore(tmp_path / "auth.db")
    store.create_user("owner", "admin", "TestingPassword123!", bootstrap=True)
    store.claim("live", str(session_id), "owner")
    monkeypatch.setattr(predictive, "security_store", lambda: store)
    monkeypatch.setenv("CROWDDNA_LIVE_RECORDING_ROOT", str(root.parent))

    archived, _, _, evidence = predictive._live_rows_for_session(session_id, Identity("owner", "admin", 0))
    points, gaps, dropped = extract_features_from_live_rows(archived)

    assert evidence == "recording"
    assert dropped == 0
    if sampling == "fixed":
        assert gaps == 1
        assert points[-1].gap_before
        assert forecast_short_horizon(points).points == []
    else:
        assert gaps == 0
        assert all("sampling_step" not in row for row in archived)


@pytest.mark.parametrize("change", ["epoch", "geometry_revision", "observation", "sampling_step", "valid"])
def test_live_temporal_features_reset_at_continuity_boundary(change: str) -> None:
    """Even sub-second discontinuities reset baselines and prevent a fresh forecast."""
    rows = [
        {
            "timestamp_s": i * 0.5, "source_frame_index": i * 3 + 1, "observation": i + 1,
            "sampling_step": 3, "epoch": 1, "geometry_revision": 1, "estimated_count": 8 + i,
            "valid": True, "fresh": True,
        }
        for i in range(14)
    ]
    last = rows[-1]
    last[change] = False if change == "valid" else int(last[change]) + 1
    points, gaps, dropped = extract_features_from_live_rows(rows)

    if change == "valid":
        assert dropped == 1
        assert points[-1].continuity_ended
    else:
        assert dropped == 0
        assert gaps == 1
        assert points[-1].gap_before
        assert points[-1].rolling_median is None
        assert points[-1].rate_of_change_per_s is None
    assert forecast_short_horizon(points).points == []


def test_occupancy_basis_switch_resets_job_and_live_continuity_anomalies_and_forecast() -> None:
    """Mid-stream occupancy_basis switches must reset rolling/EMA/anomalies and gate trailing forecasts."""
    job_timeline = [
        {"frame_index": i, "timestamp_s": float(i), "density_assisted_count": 10 + i, "active_tracks": 9, "pedestrian_count": 8}
        for i in range(10)
    ] + [
        {"frame_index": 10 + i, "timestamp_s": float(10 + i), "active_tracks": 20 + i, "pedestrian_count": 18}
        for i in range(4)
    ] + [
        {"frame_index": 14 + i, "timestamp_s": float(14 + i), "pedestrian_count": 14 + (i % 3)}
        for i in range(9)
    ]
    pts, gaps, dropped = extract_features_from_job(job_timeline, fps=1.0)
    assert dropped == 0
    assert gaps == 2
    assert count_basis_transitions(pts) == 2
    assert pts[9].occupancy_basis == "density_assisted"
    assert pts[10].occupancy_basis == "active_tracks"
    assert pts[10].gap_before is True
    assert pts[10].rolling_median is None
    assert pts[10].rate_of_change_per_s is None
    assert pts[10].ema == pts[10].occupancy
    assert pts[14].occupancy_basis == "raw_detections"
    assert pts[14].gap_before is True

    # Short trailing basis segment (< 8 points) fails closed; 9-point trailing segment forecasts using ONLY raw_detections
    gated = forecast_short_horizon(pts[:18], min_history_points=8)
    assert gated.status == "INSUFFICIENT_DATA"
    assert gated.contiguous_points == 4
    assert gated.occupancy_basis == "raw_detections"
    assert gated.basis_transition_count == 2

    res = forecast_short_horizon(pts, min_history_points=8)
    assert res.status == "EXPERIMENTAL"
    assert res.contiguous_points == 9
    assert res.occupancy_basis == "raw_detections"
    assert res.basis_transition_count == 2

    # Live rows switching from session_mode_count -> active_tracks with a step jump must not trigger a false anomaly across bases
    live_rows = [
        {"timestamp_s": float(i), "valid": True, "fresh": True, "estimated_count": 8, "active_tracks": 8, "pedestrian_count": 8}
        for i in range(10)
    ] + [
        {"timestamp_s": float(10 + i), "valid": True, "fresh": True, "active_tracks": 25, "pedestrian_count": 25}
        for i in range(6)
    ]
    live_pts, live_gaps, _ = extract_features_from_live_rows(live_rows)
    assert live_gaps == 1
    assert live_pts[0].occupancy_basis == "session_mode_count"
    assert live_pts[10].occupancy_basis == "active_tracks"
    assert live_pts[10].gap_before is True
    assert detect_temporal_anomalies(live_pts, artifact_id="live-switch", z_threshold=2.0, persistence_s=1.0) == []

    # Explicit occupancy_basis strings normalize canonically and split raw series
    raw_rows = [
        {"timestamp_s": float(i), "occupancy": 12.0, "occupancy_basis": "Standalone-Density"}
        for i in range(5)
    ] + [
        {"timestamp_s": float(5 + i), "occupancy": 18.0, "occupancy_basis": "active_tracks"}
        for i in range(5)
    ]
    raw_pts, raw_gaps, _ = extract_predictive_series(raw_rows)
    assert raw_gaps == 1
    assert raw_pts[0].occupancy_basis == "standalone_density"
    assert raw_pts[5].occupancy_basis == "active_tracks"
    assert raw_pts[5].gap_before is True


def test_uniform_legacy_artifacts_and_zone_basis_remain_compatible() -> None:
    """Legacy timelines without explicit occupancy_basis remain uniform and forecastable."""
    legacy_job = [{"frame_index": i, "pedestrian_count": 10 + (i % 4)} for i in range(16)]
    pts, gaps, dropped = extract_features_from_job(legacy_job, fps=2.0, sampling_step=2)
    assert dropped == 0
    assert gaps == 0
    assert count_basis_transitions(pts) == 0
    assert {pt.occupancy_basis for pt in pts} == {"raw_detections"}
    assert forecast_short_horizon(pts).status == "EXPERIMENTAL"

    zone_job = [
        {
            "frame_index": i,
            "timestamp_s": float(i),
            "pedestrian_count": 20,
            "occupancy_basis": "density_assisted",
            "region_measurements": [{"region_id": "z1", "pedestrian_count": 6 + (i % 2)}],
        }
        for i in range(12)
    ]
    z_pts, z_gaps, _ = extract_features_from_job(zone_job, fps=1.0, zone_id="z1")
    assert z_gaps == 0
    assert {pt.occupancy_basis for pt in z_pts} == {"zone_detections"}
    assert forecast_short_horizon(z_pts, scope_kind="zone", scope_id="z1").occupancy_basis == "zone_detections"


def test_hybrid_job_transition_between_discrete_track_and_density_assisted_breaks_continuity() -> None:
    """Real hybrid job estimation_method transitions trigger continuity breaks just like investigation timelines."""
    rows = [
        {
            "frame_index": i,
            "timestamp_s": float(i),
            "density_assisted_count": 10 + i,
            "active_tracks": 10 + i,
            "pedestrian_count": 10 + i,
            "estimation_method": "DISCRETE_TRACK" if i < 10 else "DENSITY_ASSISTED_HYBRID",
        }
        for i in range(14)
    ]
    pts, gaps, _ = extract_features_from_job(rows, fps=1.0)
    assert gaps == 1
    assert pts[0].occupancy_basis == "active_tracks"
    assert pts[10].occupancy_basis == "density_assisted"
    assert pts[10].gap_before is True
    assert forecast_short_horizon(pts, min_history_points=8).status == "INSUFFICIENT_DATA"
