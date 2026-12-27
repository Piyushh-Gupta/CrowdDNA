"""Measure the deployed forecaster on time-aligned annotated sequences."""

from __future__ import annotations

import configparser
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile
import time
from typing import Literal

import numpy as np

from crowdflow_dna.predictive.features import extract_features_from_job
from crowdflow_dna.predictive.forecaster import FORECAST_WINDOW_POINTS, forecast_short_horizon
from crowdflow_dna.predictive.schemas import BaselineModelComparison, PredictiveEvaluationReport

FORECAST_STEP_S = 5.0
BENCHMARK_HORIZONS_S = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
DEFAULT_SAMPLE_STRIDE = 3
_HOLT = "damped_holt_conformal"
_RIDGE = "ridge_ar_lags"
_STATISTICAL_MODELS = (_HOLT, "last_value_persistence", "damped_linear_trend")
_Split = Literal["chronological_holdout", "leave_one_sequence_out"]
_Input = Literal["ground_truth_counts", "detector_estimates"]


@dataclass(frozen=True)
class AnnotatedSequence:
    """Pedestrian counts on the dataset's native, one-based frame grid."""

    fps: float
    counts: tuple[int, ...]


@dataclass(frozen=True)
class AlignedDetectorInput:
    """Explicit local mapping from a retained completed job to a dataset clip."""

    job_path: Path
    first_gt_frame: int


@dataclass(frozen=True)
class _Series:
    sequence_id: str
    input_kind: _Input
    fps: float
    stride: int
    timeline: list[dict]
    targets: tuple[int, ...]

    def target(self, timestamp_s: float) -> int | None:
        index = round(timestamp_s * self.fps)
        return self.targets[index] if 0 <= index < len(self.targets) else None


def _annotation_counts(gt_path: Path, *, frames: int | None = None, mot20: bool) -> tuple[int, ...]:
    occupants: dict[int, set[int]] = defaultdict(set)
    last_frame = 0
    with gt_path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(",")
            if not line.strip():
                continue
            ordinal, identity = int(parts[0]), int(parts[1])
            last_frame = max(last_frame, ordinal)
            if float(parts[6]) > 0 and (not mot20 or int(parts[7]) == 1):
                occupants[ordinal].add(identity)
    return tuple(len(occupants.get(i, ())) for i in range(1, (frames or last_frame) + 1))


def discover_authentic_sequences(workspace_root: Path | None = None) -> dict[str, AnnotatedSequence]:
    """Read local native-cadence MOT20 and PETS2009 annotations."""

    root = workspace_root or Path.cwd()
    sequences: dict[str, AnnotatedSequence] = {}
    for base in (root / "data/raw/mot20/train", root.parent / "MOT20/MOT20/train"):
        if not base.is_dir():
            continue
        for seq_dir in sorted(base.glob("MOT20-*")):
            gt_path, metadata = seq_dir / "gt/gt.txt", seq_dir / "seqinfo.ini"
            if seq_dir.name in sequences or not gt_path.is_file() or not metadata.is_file():
                continue
            parser = configparser.ConfigParser()
            parser.read(metadata, encoding="utf-8")
            config = parser["Sequence"]
            counts = _annotation_counts(gt_path, frames=config.getint("seqLength"), mot20=True)
            if counts:
                sequences[seq_dir.name] = AnnotatedSequence(config.getfloat("frameRate"), counts)

    pets_gt = root / "data/raw/pets2009/gt/gt.txt"
    if pets_gt.is_file() and (counts := _annotation_counts(pets_gt, mot20=False)):
        sequences["PETS2009-S2L1"] = AnnotatedSequence(7.0, counts)
    return sequences


def _ground_truth(sequence_id: str, source: AnnotatedSequence) -> _Series:
    stride = DEFAULT_SAMPLE_STRIDE
    rows = [
        {"source_frame_index": i + 1, "timestamp_s": i / source.fps, "pedestrian_count": source.counts[i]}
        for i in range(0, len(source.counts), stride)
    ]
    return _Series(sequence_id, "ground_truth_counts", source.fps, stride, rows, source.counts)


def _detector_estimates(sequence_id: str, source: AnnotatedSequence, pairing: AlignedDetectorInput) -> _Series:
    raw = json.loads(pairing.job_path.read_bytes())
    if raw.get("status") != "completed":
        raise ValueError(f"{sequence_id} requires an explicitly aligned completed inference job.")
    result = raw["result"]
    metadata = result["metadata"]
    fps = float(metadata["fps"])
    stride = int(metadata["sample_rate"])
    length = int(metadata["frame_count"])
    offset = pairing.first_gt_frame - 1
    rows = result["timeline"]
    if (not math.isclose(fps, source.fps, rel_tol=1e-6) or stride < 1 or length < 1
            or offset < 0 or offset + length > len(source.counts) or not rows):
        raise ValueError(f"{sequence_id} job metadata and dataset alignment disagree.")
    previous = 0
    for row in rows:
        ordinal = row.get("source_frame_index")
        if not isinstance(ordinal, int) or not previous < ordinal <= length:
            raise ValueError(f"{sequence_id} requires strictly increasing source frame ordinals.")
        timestamp = row.get("timestamp_s")
        if timestamp is None or not math.isclose(float(timestamp), (ordinal - 1) / fps, abs_tol=0.5 / fps):
            raise ValueError(f"{sequence_id} job timestamps do not align to the native dataset frame grid.")
        previous = ordinal
    return _Series(sequence_id, "detector_estimates", fps, stride, rows, source.counts[offset:offset + length])


@dataclass
class _Scores:
    error: list[float] = field(default_factory=list)
    smape: list[float] = field(default_factory=list)
    coverage80: list[bool] = field(default_factory=list)
    coverage95: list[bool] = field(default_factory=list)

    def add(self, actual: float, estimate: float, bounds: tuple[float, float, float, float] | None = None) -> None:
        difference = abs(actual - estimate)
        self.error.append(difference)
        self.smape.append(200.0 * difference / (actual + estimate) if actual + estimate else 0.0)
        if bounds is not None:
            lower80, upper80, lower95, upper95 = bounds
            self.coverage80.append(lower80 <= actual <= upper80)
            self.coverage95.append(lower95 <= actual <= upper95)

    def measurements(self) -> dict[str, float | int | None]:
        return {
            "n_samples": len(self.error),
            "mae": round(statistics.fmean(self.error), 3) if self.error else None,
            "rmse": round(math.sqrt(statistics.fmean(e * e for e in self.error)), 3) if self.error else None,
            "smape_pct": round(statistics.fmean(self.smape), 2) if self.smape else None,
            "pi80_coverage_pct": round(100 * statistics.fmean(self.coverage80), 1) if self.coverage80 else None,
            "pi95_coverage_pct": round(100 * statistics.fmean(self.coverage95), 1) if self.coverage95 else None,
        }


def _lag_vector(occupancy: Sequence[float]) -> list[float]:
    return [1.0, *(b - a for a, b in zip(occupancy[-6:-1], occupancy[-5:]))]


def _ridge_examples(series: _Series, horizon: float) -> tuple[list[list[float]], list[float]]:
    features: list[list[float]] = []
    targets: list[float] = []
    counts = [float(row["pedestrian_count"]) for row in series.timeline]
    for index in range(5, len(counts)):
        target = series.target(float(series.timeline[index]["timestamp_s"]) + horizon)
        if target is None:
            break
        features.append(_lag_vector(counts[index - 5:index + 1]))
        targets.append(target - counts[index])
    return features, targets


def _leave_one_out_models(
    series: list[_Series], horizons_s: tuple[float, ...],
) -> dict[tuple[str, float], np.ndarray]:
    models: dict[tuple[str, float], np.ndarray] = {}
    for horizon in horizons_s:
        training = {item.sequence_id: _ridge_examples(item, horizon) for item in series}
        for held_out in training:
            x_rows: list[list[float]] = []
            targets: list[float] = []
            for other, (rows, outcome) in training.items():
                if other != held_out:
                    x_rows.extend(rows)
                    targets.extend(outcome)
            if len(targets) < 20:
                continue
            x = np.asarray(x_rows)
            penalty = np.eye(x.shape[1]) * 5.0
            penalty[0, 0] = 0.0
            models[held_out, horizon] = np.linalg.solve(x.T @ x + penalty, x.T @ np.asarray(targets))
    return models


def _evaluate(
    series: _Series, horizons_s: tuple[float, ...], ridge_models: Mapping[tuple[str, float], np.ndarray],
    *, cross_sequence: bool,
) -> tuple[list[BaselineModelComparison], dict[str, _Scores], int]:
    eligible_splits: list[_Split] = ["chronological_holdout"]
    if cross_sequence:
        eligible_splits.append("leave_one_sequence_out")
    scores = {
        (split, horizon, model): _Scores()
        for split in eligible_splits
        for horizon in horizons_s
        for model in (
            (*_STATISTICAL_MODELS, _RIDGE)
            if split == "leave_one_sequence_out" and series.input_kind == "ground_truth_counts"
            else _STATISTICAL_MODELS
        )
    }
    chronological: dict[str, _Scores] = defaultdict(_Scores)
    windows = 0
    interval_method: str | None = None
    cutoff = len(series.targets) / (2 * series.fps)

    for index, origin in enumerate(series.timeline):
        timestamp = float(origin["timestamp_s"])
        splits: list[_Split] = []
        if timestamp >= cutoff:
            splits.append("chronological_holdout")
        if cross_sequence:
            splits.append("leave_one_sequence_out")
        if not splits or series.target(timestamp + min(horizons_s)) is None:
            continue
        # Include only observations knowable at issue time. The extra row preserves
        # boundary detection at the start of the deployed forecaster's bounded window.
        history = series.timeline[max(0, index - FORECAST_WINDOW_POINTS):index + 1]
        features, _, _ = extract_features_from_job(history, fps=series.fps, sampling_step=series.stride)
        forecast = forecast_short_horizon(
            features,
            horizon_s=max(horizons_s),
            step_s=FORECAST_STEP_S,
            model_name=_HOLT,
        )
        if not forecast.points or forecast.origin_timestamp_s is None:
            continue
        if abs(forecast.origin_timestamp_s - timestamp) > 0.0001:
            continue
        interval_method = forecast.interval_method
        for point in forecast.points:
            if point.horizon_s not in horizons_s:
                continue
            actual = series.target(point.target_timestamp_s)
            if actual is None:
                continue
            windows += 1
            bounds = (point.lower_80, point.upper_80, point.lower_95, point.upper_95)
            for split in splits:
                estimates = {
                    _HOLT: point.predicted_occupancy,
                    "last_value_persistence": point.persistence_baseline,
                    "damped_linear_trend": point.damped_trend_baseline,
                }
                if split == "leave_one_sequence_out" and series.input_kind == "ground_truth_counts":
                    weights = ridge_models.get((series.sequence_id, point.horizon_s))
                    if weights is not None:
                        history_counts = [row.occupancy for row in features[-6:]]
                        estimates[_RIDGE] = max(0.0, history_counts[-1] + float(_lag_vector(history_counts) @ weights))
                for name, estimate in estimates.items():
                    band = bounds if name == _HOLT else None
                    key = split, point.horizon_s, name
                    scores[key].add(actual, estimate, band)
                    if series.input_kind == "ground_truth_counts" and split == "chronological_holdout":
                        chronological[name].add(actual, estimate, band)

    results = [
        BaselineModelComparison(
            model_name=name, split_kind=split, sequence_id=series.sequence_id, horizon_s=horizon,
            input_kind=series.input_kind, observation_sample_stride=series.stride, observation_fps=series.fps,
            interval_method=interval_method if name == _HOLT and metric.error else None,
            **metric.measurements(),
        )
        for (split, horizon, name), metric in sorted(scores.items())
    ]
    return results, chronological, windows


def run_predictive_benchmark(
    *,
    workspace_root: Path | None = None,
    output_path: Path | None = None,
    horizons_s: tuple[float, ...] = BENCHMARK_HORIZONS_S,
    detector_inputs: Mapping[str, AlignedDetectorInput] | None = None,
) -> PredictiveEvaluationReport:
    """Score runtime forecasts and interval coverage against native annotated frames."""

    if not horizons_s or not set(horizons_s) <= set(BENCHMARK_HORIZONS_S):
        raise ValueError("Benchmark horizons must be selected from 5, 10, 15, 20, 25, and 30 seconds.")
    annotations = discover_authentic_sequences(workspace_root)
    ground_truth = [_ground_truth(name, source) for name, source in sorted(annotations.items())]
    paired: list[_Series] = []
    for name, pairing in sorted((detector_inputs or {}).items()):
        if name not in annotations:
            raise ValueError(f"Annotations unavailable for paired input {name}.")
        paired.append(_detector_estimates(name, annotations[name], pairing))
    ridge = _leave_one_out_models(ground_truth, horizons_s)
    results: list[BaselineModelComparison] = []
    windows = 0
    aggregate: dict[str, _Scores] = defaultdict(_Scores)
    for series in ground_truth + paired:
        rows, chronological, n_windows = _evaluate(series, horizons_s, ridge, cross_sequence=len(ground_truth) >= 2)
        results.extend(rows)
        windows += n_windows
        for name, metrics in chronological.items():
            total = aggregate[name]
            total.error.extend(metrics.error)
            total.smape.extend(metrics.smape)
            total.coverage80.extend(metrics.coverage80)
            total.coverage95.extend(metrics.coverage95)

    report = PredictiveEvaluationReport(
        methodology_version="deployed_native_cadence_v1",
        generated_at=time.time(),
        ground_truth_sources=sorted(annotations),
        detector_estimate_sources=[item.sequence_id for item in paired],
        step_s=FORECAST_STEP_S,
        horizons_s=sorted(set(horizons_s)),
        total_evaluation_windows=windows,
        methodology_notes=[
            "Originate forecasts at every supported native analyzed frame, using the job feature adapter and deployed history, forecast, and interval code. Ground truth uses the default stride of three source frames. Paired jobs retain their recorded cadence.",
            "Chronological scores use origins in the latter half of each clip. Cross-sequence scores use each unseen sequence after local causal warm-up. Ridge fits exclusively to the other annotated sequences and is scored on ground-truth inputs. The deployed statistical forecast has no cross-sequence training.",
            "Targets are independent annotation counts at the corresponding native source frame. A window counts once per sequence, input kind, origin, and forecast horizon. The aggregate table pools only chronological ground-truth scores, including squared errors before computing RMSE.",
        ],
        limitations=[
            "Ground-truth counts isolate forecast error. Paired detector timelines include inference error and require verified alignment to the annotated clip. Unavailable paired evidence produces no detector-estimate scores.",
            "The damped_holt_conformal rows report empirical holdout coverage of the exploratory damped Holt bands; last_value_persistence also emits walk-forward persistence residual bands at runtime, while trend and Ridge comparison rows have no deployed uncertainty bounds.",
            "Rows with zero samples have insufficient eligible history or targets for that sequence, split and horizon.",
            "These offline clips evaluate occupancy extrapolation. Behavioral warning and safety validity remain unverified.",
        ],
        aggregate_by_model={
            name: {
                ("total_samples" if key == "n_samples" else f"mean_{key}"): value
                for key, value in scores.measurements().items()
            }
            for name, scores in sorted(aggregate.items())
        },
        results=results,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent, delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(report.model_dump_json(indent=2))
        try:
            temp_path.replace(output_path)
        finally:
            temp_path.unlink(missing_ok=True)
    return report
