"""Predictive benchmark regressions for deployed parity and held-out evidence."""

import json
from pathlib import Path

import numpy as np
import pytest

from crowdflow_dna.predictive import evaluation
from crowdflow_dna.predictive.evaluation import AlignedDetectorInput, AnnotatedSequence


def test_runtime_forecast_and_bounds_are_scored_at_native_cadence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Score actual runtime predictions on causal issues, with the recorded cadence."""
    counts = tuple([12] * 160 + [42] * 160)
    source = AnnotatedSequence(4.0, counts)
    series = evaluation._ground_truth("control", source)
    actual_forecast = evaluation.forecast_short_horizon
    recorded = []

    def spy(points, **kwargs):
        forecast = actual_forecast(points, **kwargs)
        recorded.append((points, forecast, kwargs))
        return forecast

    monkeypatch.setattr(evaluation, "forecast_short_horizon", spy)
    rows, _, windows = evaluation._evaluate(series, (5.0,), {}, cross_sequence=False)
    row = next(item for item in rows if item.model_name == "damped_holt_conformal")
    assert row.observation_sample_stride == 3
    assert row.observation_fps == 4.0
    assert row.interval_method == recorded[0][1].interval_method
    assert all(
        kwargs == {"horizon_s": 5.0, "step_s": 5.0, "model_name": evaluation._HOLT}
        for _, _, kwargs in recorded
    )
    assert all(len(points) <= evaluation.FORECAST_WINDOW_POINTS + 1 for points, _, _ in recorded)
    assert all(points[-1].timestamp_s == forecast.origin_timestamp_s for points, forecast, _ in recorded)
    assert all(points[-1].timestamp_s - points[-2].timestamp_s == 0.75 for points, _, _ in recorded)
    outcomes = [
        (series.target(forecast.points[0].target_timestamp_s), forecast.points[0])
        for _, forecast, _ in recorded if forecast.points
    ]
    outcomes = [(truth, point) for truth, point in outcomes if truth is not None]
    assert row.n_samples == windows == len(outcomes)
    assert row.mae == round(sum(abs(truth - point.predicted_occupancy) for truth, point in outcomes) / windows, 3)
    assert row.pi80_coverage_pct == round(sum(point.lower_80 <= truth <= point.upper_80
                                             for truth, point in outcomes) / windows * 100, 1)
    assert row.pi95_coverage_pct == round(sum(point.lower_95 <= truth <= point.upper_95
                                             for truth, point in outcomes) / windows * 100, 1)
    assert all(item.pi80_coverage_pct is None for item in rows if item.model_name != row.model_name)


def test_paired_estimates_use_independent_targets_without_mixing_aggregates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A controlled biased count timeline is scored against the annotations."""
    monkeypatch.setattr(evaluation, "discover_authentic_sequences",
                        lambda _: {"control": AnnotatedSequence(4.0, (10,) * 240)})
    job_path = tmp_path / "job.json"
    timeline = [
        {"source_frame_index": ordinal, "timestamp_s": (ordinal - 1) / 4,
         "density_assisted_count": 30, "pedestrian_count": 10}
        for ordinal in range(1, 241, 3)
    ]
    payload = {"status": "completed", "result": {
        "metadata": {"fps": 4.0, "sample_rate": 3, "frame_count": 240},
        "timeline": timeline,
    }}
    job_path.write_text(json.dumps(payload), encoding="utf-8")
    pairing = AlignedDetectorInput(job_path, 1)
    report = evaluation.run_predictive_benchmark(horizons_s=(5.0,), detector_inputs={"control": pairing})
    assert report.methodology_version == "deployed_native_cadence_v1"
    assert report.detector_estimate_sources == ["control"]
    detector = next(row for row in report.results if row.input_kind == "detector_estimates")
    assert detector.mae == 20.0
    assert report.aggregate_by_model["damped_holt_conformal"]["mean_mae"] == 0.0
    unavailable = evaluation.run_predictive_benchmark(horizons_s=(30.0,), detector_inputs={"control": pairing})
    assert unavailable.total_evaluation_windows == 0
    assert len(unavailable.results) == 6
    assert all(row.n_samples == 0 and row.mae is None for row in unavailable.results)

    timeline[4]["timestamp_s"] = 100.0
    job_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="timestamps do not align"):
        evaluation.run_predictive_benchmark(horizons_s=(5.0,), detector_inputs={"control": pairing})


def test_cross_sequence_ridge_excludes_every_frame_from_held_out_sequence() -> None:
    """Scores on the unseen sequence cannot retroactively fit its ridge model."""
    def series(name: str, rate: int) -> evaluation._Series:
        return evaluation._ground_truth(name, AnnotatedSequence(4.0, tuple(i % 21 * rate for i in range(240))))

    held_in = [series("a", 1), series("b", 2)]
    before = evaluation._leave_one_out_models([*held_in, series("heldout", 3)], (5.0,))
    after = evaluation._leave_one_out_models([*held_in, series("heldout", 55)], (5.0,))
    np.testing.assert_array_equal(before["heldout", 5.0], after["heldout", 5.0])
    assert not np.array_equal(before["a", 5.0], after["a", 5.0])


def test_annotation_parser_respects_dataset_class_format_and_counts_identities(tmp_path: Path) -> None:
    """MOT20 labels carry a class column, and PETS coordinates use a different format."""
    gt = tmp_path / "gt.txt"
    gt.write_text("1,1,10,10,12,12,1,1,1\n1,2,5,5,12,12,1,3,1\n1,1,10,10,12,12,1,1,1\n", encoding="utf-8")
    assert evaluation._annotation_counts(gt, frames=2, mot20=True) == (1, 0)
    gt.write_text("1,1,10,10,12,12,1,-4.12,-7.35,0\n2,1,10,10,12,12,0,-4,-7,0\n", encoding="utf-8")
    assert evaluation._annotation_counts(gt, mot20=False) == (1, 0)
