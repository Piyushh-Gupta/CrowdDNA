"""Regression coverage for predictive continuity on historical and live observations."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from crowdflow_dna.api.routes import predictive
from crowdflow_dna.api.security import Identity, SecurityStore
from crowdflow_dna.predictive import extract_features_from_job, extract_features_from_live_rows, forecast_short_horizon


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
