"""Validated Pydantic v2 response contracts for M9.9D cross-camera analytics."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EventCategory = Literal[
    "zone_alert",
    "line_crossing",
    "bookmark",
    "experimental_indicator",
    "session_lifecycle",
    "connectivity",
]
EventSeverity = Literal["critical", "warning", "info"]
EventSourceKind = Literal["camera_live", "live_unassigned", "offline_job"]
ClockProvenance = Literal[
    "wall_clock_receipt",
    "session_aligned_replay",
    "checkpoint_ingest_time",
    "source_media_clock",
]
CorrelationRuleId = Literal[
    "R1_multi_camera_temporal_window",
    "R2_location_or_tag_cluster",
    "R3_concurrent_stream_degradation",
]
FreshnessBasis = Literal[
    "recorded_frame_level",
    "session_counters",
    "unavailable_unrecorded",
]


class CrossCameraEventItem(BaseModel):
    """Normalized chronological event from live camera streams, unassigned live sessions, or offline jobs."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    event_id: str
    category: EventCategory
    severity: EventSeverity
    event_type: str
    source_kind: EventSourceKind
    camera_id: str | None = None
    camera_name: str | None = None
    camera_deleted: bool = False
    artifact_kind: Literal["live", "job"]
    artifact_id: str
    session_state: str | None = None
    occurred_at_unix: float | None = None
    clock_provenance: ClockProvenance
    stream_time_s: float | None = None
    frame: int | None = None
    epoch: int | None = None
    revision: int | None = None
    experimental: bool = False
    summary: str
    note: str | None = None
    incident_path: str | None = None
    drilldown: dict[str, str | None] = Field(
        default_factory=lambda: {
            "monitoring_url": None,
            "wall_url": None,
            "report_url": None,
            "analytics_url": None,
        }
    )
    evidence_url: str | None = None


class AvailableCameraSummary(BaseModel):
    """Permitted camera summary for timeline filter controls."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str
    display_name: str
    location: str = ""
    tags: list[str] = Field(default_factory=list)
    status: str


class CrossCameraTimelineResponse(BaseModel):
    """Authorized cross-camera event timeline with explicit clock provenance notes."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    events: list[CrossCameraEventItem]
    total: int = Field(ge=0)
    available_cameras: list[AvailableCameraSummary]
    clock_provenance_notes: list[str]


class CorrelationMember(BaseModel):
    """Individual live camera event participating in a temporal correlation group."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    event_id: str
    camera_id: str
    camera_name: str
    camera_deleted: bool = False
    category: EventCategory
    severity: EventSeverity
    event_type: str
    artifact_id: str
    occurred_at_unix: float
    clock_provenance: ClockProvenance
    stream_time_s: float | None = None
    experimental: bool = False
    summary: str
    drilldown: dict[str, str | None] = Field(
        default_factory=lambda: {
            "monitoring_url": None,
            "wall_url": None,
            "report_url": None,
            "analytics_url": None,
        }
    )


class CrossCameraCorrelationGroup(BaseModel):
    """Deterministic multi-camera temporal evidence cluster without Re-ID identity claims."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    correlation_id: str
    rule_id: CorrelationRuleId
    rule_name: str
    classification: Literal["correlated_temporal_evidence"] = "correlated_temporal_evidence"
    window_start_unix: float
    window_end_unix: float
    span_s: float = Field(ge=0.0)
    camera_ids: list[str]
    camera_names: list[str]
    shared_location: str | None = None
    shared_tags: list[str] = Field(default_factory=list)
    evidence_note: str
    clock_provenance_summary: dict[str, Any]
    members: list[CorrelationMember]


class CrossCameraCorrelationResponse(BaseModel):
    """Rule-based cross-camera correlation output with explicit scientific exclusions."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    window_s: float = Field(ge=5.0, le=300.0)
    groups: list[CrossCameraCorrelationGroup]
    excluded_offline_count: int = Field(ge=0)
    stale_excluded_count: int = Field(ge=0)
    clock_provenance_summary: str
    limitations: list[str]


class ObservationGapInterval(BaseModel):
    """Recorded temporal gap interval within a camera monitoring session."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    start_at_unix: float
    end_at_unix: float
    duration_s: float = Field(ge=0.0)
    session_id: str
    reason: str


class CameraLastTestSummary(BaseModel):
    """Redacted summary of the latest persisted connection probe."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    at: float
    ok: bool
    summary: str
    latency_ms: float | None = None


class CameraAvailabilityMetrics(BaseModel):
    """Strictly per-camera temporal monitoring availability, frame yield, gaps, and counts."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    camera_id: str
    camera_name: str
    camera_deleted: bool = False
    location: str = ""
    tags: list[str] = Field(default_factory=list)
    source_kind: str
    status: str
    availability_pct: float = Field(ge=0.0, le=100.0)
    monitored_span_s: float = Field(ge=0.0)
    downtime_or_unmonitored_s: float = Field(ge=0.0)
    freshness_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    freshness_basis: FreshnessBasis
    captured_frames: int = Field(default=0, ge=0)
    analyzed_frames: int = Field(default=0, ge=0)
    dropped_frames: int = Field(default=0, ge=0)
    overwritten_before_analysis: int = Field(default=0, ge=0)
    expired_before_analysis: int = Field(default=0, ge=0)
    yield_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    source_fps: float | None = Field(default=None, ge=0.0)
    avg_analyzed_fps: float | None = Field(default=None, ge=0.0)
    observation_gaps: int = Field(default=0, ge=0)
    max_gap_s: float | None = Field(default=None, ge=0.0)
    total_gap_s: float = Field(default=0.0, ge=0.0)
    gaps: list[ObservationGapInterval] = Field(default_factory=list)
    session_count: int = Field(default=0, ge=0)
    failed_sessions: int = Field(default=0, ge=0)
    reconnect_events: int = Field(default=0, ge=0)
    event_counts_by_severity: dict[EventSeverity, int] = Field(
        default_factory=lambda: {"critical": 0, "warning": 0, "info": 0}
    )
    latest_fresh_count: int | None = Field(default=None, ge=0)
    peak_observed_count: int | None = Field(default=None, ge=0)
    mean_observed_count: float | None = Field(default=None, ge=0.0)
    last_observed_at: float | None = None
    last_test: CameraLastTestSummary | None = None
    drilldown: dict[str, str | None] = Field(
        default_factory=lambda: {
            "monitoring_url": None,
            "wall_url": None,
            "report_url": None,
            "analytics_url": None,
        }
    )


class CrossCameraCoverageResponse(BaseModel):
    """Per-camera temporal monitoring availability without global cross-camera occupancy sums."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    coverage_basis: Literal["observed_monitoring_availability"] = "observed_monitoring_availability"
    label: Literal["Observed Monitoring Availability (Temporal)"] = (
        "Observed Monitoring Availability (Temporal)"
    )
    window_start: float
    window_end: float
    window_duration_s: float = Field(ge=0.0)
    scientific_disclosures: list[str]
    cameras: list[CameraAvailabilityMetrics]
