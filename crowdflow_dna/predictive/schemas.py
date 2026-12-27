"""Strict Pydantic v2 schemas for M9.12 predictive forecasting, anomalies, and benchmarks."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

PREDICTIVE_DISCLAIMER = (
    "EXPERIMENTAL PREDICTIVE ANALYTICS — Short-horizon statistical extrapolations and "
    "anomaly indicators reflect recent observed trends only. They are NOT confirmed future "
    "incidents, causal models, or certified crowd-safety recommendations."
)

AvailabilityStatus = Literal["AVAILABLE", "EXPERIMENTAL", "INSUFFICIENT_DATA", "UNAVAILABLE"]
PredictiveEvidenceKind = Literal["job", "recording", "live", "stale", "unavailable"]
ForecastModelName = Literal["last_value_persistence", "damped_holt_conformal"]


class TemporalFeaturePoint(BaseModel):
    """Single timestamped historical observation and derived causal temporal features."""

    model_config = ConfigDict(allow_inf_nan=False)

    index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0.0)
    occupancy: float = Field(ge=0.0)
    occupancy_basis: str | None = None
    active_tracks: float | None = Field(default=None, ge=0.0)
    raw_detections: float | None = Field(default=None, ge=0.0)
    rate_of_change_per_s: float | None = None
    rolling_mean: float | None = None
    rolling_std: float | None = None
    ema: float | None = None
    rolling_median: float | None = None
    rolling_mad: float | None = None
    robust_z: float | None = None
    stagnant_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    counterflow_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    flow_order_param: float | None = Field(default=None, ge=0.0, le=1.0)
    bbox_coverage_proxy: float | None = Field(default=None, ge=0.0, le=1.0)
    physical_density_m2: float | None = Field(default=None, ge=0.0)
    mean_speed_mps: float | None = Field(default=None, ge=0.0)
    gap_before: bool = False
    valid: bool = True
    continuity_ended: bool = False


class PredictiveHorizonPoint(BaseModel):
    """Single short-horizon extrapolation point separated strictly from historical observations."""

    horizon_s: float = Field(gt=0.0)
    target_timestamp_s: float = Field(ge=0.0)
    predicted_occupancy: float = Field(ge=0.0)
    lower_80: float = Field(ge=0.0)
    upper_80: float = Field(ge=0.0)
    lower_95: float = Field(ge=0.0)
    upper_95: float = Field(ge=0.0)
    persistence_baseline: float = Field(ge=0.0)
    damped_trend_baseline: float = Field(ge=0.0)


class OccupancyForecastResult(BaseModel):
    """Short-horizon trend extrapolation with uncertainty bounds and availability gating."""

    status: AvailabilityStatus
    model_name: str
    scope_kind: Literal["scene", "zone"] = "scene"
    scope_id: str | None = None
    horizon_s: float = Field(gt=0.0)
    step_s: float = Field(gt=0.0)
    origin_timestamp_s: float | None = None
    origin_occupancy: float | None = None
    recent_slope_per_s: float | None = None
    contiguous_points: int = Field(ge=0)
    occupancy_basis: str | None = None
    basis_transition_count: int = Field(default=0, ge=0)
    residual_mae: float | None = None
    residual_rmse: float | None = None
    interval_method: str
    unavailable_reason: str | None = None
    limitations: list[str] = Field(default_factory=list)
    points: list[PredictiveHorizonPoint] = Field(default_factory=list)


class AnomalyFinding(BaseModel):
    """Explainable temporal anomaly detected relative to the artifact's historical baseline."""

    anomaly_id: str
    kind: Literal["occupancy_surge", "accumulation_spike", "movement_pattern_shift"]
    severity: Literal["info", "warning", "critical"]
    evidence_classification: Literal["experimental_indicator"] = "experimental_indicator"
    start_timestamp_s: float = Field(ge=0.0)
    end_timestamp_s: float = Field(ge=0.0)
    peak_timestamp_s: float = Field(ge=0.0)
    duration_s: float = Field(ge=0.0)
    metric_name: str
    metric_unit: str
    observed_value: float
    baseline_median: float
    baseline_mad: float
    robust_z: float
    calibrated: bool = False
    explanation: str
    limitations: list[str] = Field(default_factory=list)


class PredictiveAnalysisResponse(BaseModel):
    """Combined camera/job/zone predictive analytics response separated into history vs forecast."""

    source_kind: Literal["job", "live", "series"]
    evidence_kind: PredictiveEvidenceKind
    artifact_id: str
    camera_id: str | None = None
    zone_id: str | None = None
    calibrated: bool = False
    experimental_notice: str = PREDICTIVE_DISCLAIMER
    contiguous_observations: int = Field(ge=0)
    gap_count: int = Field(ge=0)
    stale_or_invalid_dropped: int = Field(ge=0)
    occupancy_basis: str | None = None
    observed_occupancy_bases: list[str] = Field(default_factory=list)
    basis_transition_count: int = Field(default=0, ge=0)
    historical_summary: dict[str, float | int | None]
    history: list[TemporalFeaturePoint]
    forecast: OccupancyForecastResult
    anomalies: list[AnomalyFinding]
    disclosures: list[str]


class BaselineModelComparison(BaseModel):
    """Leakage-free benchmark metrics for one model on a chronological or grouped split."""

    model_name: str
    split_kind: Literal["chronological_holdout", "leave_one_sequence_out"]
    sequence_id: str
    input_kind: Literal["ground_truth_counts", "detector_estimates"]
    observation_sample_stride: int = Field(ge=1)
    observation_fps: float = Field(gt=0)
    interval_method: str | None = None
    horizon_s: float
    n_samples: int = Field(ge=0)
    mae: float | None
    rmse: float | None
    smape_pct: float | None
    pi80_coverage_pct: float | None
    pi95_coverage_pct: float | None


class PredictiveEvaluationReport(BaseModel):
    """Reproducible chronological & cross-sequence evaluation report over real benchmark data."""

    methodology_version: Literal["deployed_native_cadence_v1"]
    generated_at: float
    ground_truth_sources: list[str]
    detector_estimate_sources: list[str] = Field(default_factory=list)
    step_s: float
    horizons_s: list[float]
    total_evaluation_windows: int
    methodology_notes: list[str]
    limitations: list[str]
    aggregate_by_model: dict[str, dict[str, float | int | None]]
    results: list[BaselineModelComparison]
