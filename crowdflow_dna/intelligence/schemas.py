"""Typed schemas for M9.5 crowd intelligence, frame explanations, episodes, and PDF reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class MeasurementCitation(BaseModel):
    """Exact traceable metric value supporting a generated statement."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    value: str
    unit: str = ""
    scope: str = "scene"


class EpistemicStatement(BaseModel):
    """Statement tagged by epistemic category to separate facts from hypotheses."""

    model_config = ConfigDict(extra="forbid")

    category: Literal["measured_fact", "supported_interpretation", "possible_cause", "unknown"]
    statement: str


class FrameExplanation(BaseModel):
    """Structured natural-language explanation for a single analyzed frame observation."""

    model_config = ConfigDict(extra="forbid")

    frame_index: int
    source_frame_index: int
    timestamp_s: float
    what_happening: str
    what_changed: str
    supporting_measurements: list[MeasurementCitation] = Field(default_factory=list)
    why_it_matters: str
    limitations: list[str] = Field(default_factory=list)
    sampling_note: str
    temporal_sufficiency: Literal["SUFFICIENT", "WARMUP_OR_GAP", "UNAVAILABLE", "EMPTY_SCENE"]
    regime_note: str
    epistemic_statements: list[EpistemicStatement] = Field(default_factory=list)


class TemporalEpisode(BaseModel):
    """Aggregated temporal indicator episode with onset, peak, duration, and recovery."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str
    indicator_id: str
    indicator_name: str
    category: str
    peak_state: str
    onset_frame: int
    onset_sample_index: int
    onset_s: float
    peak_frame: int
    peak_sample_index: int
    peak_s: float
    end_frame: int
    end_sample_index: int
    end_s: float
    duration_s: float
    recovered: bool
    recovery_s: float | None = None
    peak_value: float
    unit: str
    affected_regions: list[str] = Field(default_factory=list)
    supporting_observations: int
    validation_status: str
    evidence_level: str
    summary: str
    caveat: str


class SpatialCellSummary(BaseModel):
    """One grid cell of spatial crowd concentration and net image-space flow."""

    model_config = ConfigDict(extra="forbid")

    row: int
    col: int
    label: str
    mean_occupancy: float
    peak_occupancy: int
    mean_dx_px_s: float | None = None
    mean_dy_px_s: float | None = None
    mean_speed_px_s: float | None = None
    sample_vectors: int = 0


class SpatialAnalysisSummary(BaseModel):
    """Spatial concentration heatmap, directional flow vectors, and region summary."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    grid_rows: int = 0
    grid_cols: int = 0
    coordinate_regime: str = "IMAGE_PROXY"
    cells: list[SpatialCellSummary] = Field(default_factory=list)
    hotspots: list[str] = Field(default_factory=list)
    dominant_flow_description: str
    region_summaries: list[dict[str, Any]] = Field(default_factory=list)
    virtual_lines: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ChartSeriesInsight(BaseModel):
    """Plain-language summary and scientific interpretation for one time-series chart."""

    model_config = ConfigDict(extra="forbid")

    chart_id: str
    title: str
    unit: str
    supported: bool
    unavailable_reason: str | None = None
    valid_points: int = 0
    missing_points: int = 0
    min_value: float | None = None
    mean_value: float | None = None
    peak_value: float | None = None
    peak_s: float | None = None
    peak_frame: int | None = None
    interpretation: str
    limitation: str


class SelectedEvidenceFrame(BaseModel):
    """Representative frame highlight linked to timeline navigation and PDF output."""

    model_config = ConfigDict(extra="forbid")

    role: str
    sample_index: int
    source_frame_index: int
    timestamp_s: float
    explanation: FrameExplanation


class QuantitativeFindings(BaseModel):
    """Duration-aware video-level counts and kinematics distinguishing each counting concept."""

    model_config = ConfigDict(extra="forbid")

    analyzed_frames: int
    expected_duration_s: float
    observed_span_s: float
    sampling_gaps: int
    insufficient_frames: int
    empty_frames: int
    counting_mode: str
    calibration_mode: str
    mean_selected_headcount: float
    peak_selected_headcount: int
    peak_selected_frame: int | None = None
    peak_selected_s: float | None = None
    mean_raw_detections: float | None = None
    peak_raw_detections: int | None = None
    mean_active_tracks: float | None = None
    peak_active_tracks: int | None = None
    cumulative_unique_identities: int | None = None
    mean_density_map_count: float | None = None
    peak_density_map_count: float | None = None
    mean_union_coverage_pct: float | None = None
    peak_union_coverage_pct: float | None = None
    mean_stagnant_pct: float | None = None
    peak_stagnant_pct: float | None = None
    mean_counterflow_pct: float | None = None
    peak_counterflow_pct: float | None = None
    mean_flow_order: float | None = None
    min_flow_order: float | None = None
    mean_speed_px_s: float | None = None
    mean_speed_mps: float | None = None
    peak_density_ped_m2: float | None = None
    note_occupancy_vs_unique: str


class CombinedDiagnosticReport(BaseModel):
    """Comprehensive video- or recording-level CrowdDNA intelligence report."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    source_type: Literal["offline_job", "live_recording"]
    generated_at: str
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    analysis_configuration: dict[str, Any] = Field(default_factory=dict)
    executive_summary: str
    quantitative_findings: QuantitativeFindings
    chronological_narrative: list[str] = Field(default_factory=list)
    significant_intervals: list[TemporalEpisode] = Field(default_factory=list)
    spatial_findings: SpatialAnalysisSummary
    chart_insights: list[ChartSeriesInsight] = Field(default_factory=list)
    selected_evidence_frames: list[SelectedEvidenceFrame] = Field(default_factory=list)
    possible_explanations: list[str] = Field(default_factory=list)
    investigation_recommendations: list[str] = Field(default_factory=list)
    reliability_and_limitations: list[str] = Field(default_factory=list)
    epistemic_notice: str
    operational_review: dict[str, Any] = Field(default_factory=dict)


class LiveObservationInsight(BaseModel):
    """Low-latency insight attached to a single live monitoring snapshot."""

    model_config = ConfigDict(extra="forbid")

    headline: str
    what_changed: str
    supporting_metrics: list[str] = Field(default_factory=list)
    temporal_status: str
    caveat: str
