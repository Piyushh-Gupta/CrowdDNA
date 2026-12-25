"""Strict Pydantic v2 schemas for M9.11 alert rules, incidents, notifications, and analytics."""

from __future__ import annotations

import math
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

AlertRuleScope = Literal["camera", "venue", "floor", "event", "global"]
AlertMetricKind = Literal[
    "estimated_count",
    "active_tracks",
    "zone_occupancy",
    "queue_occupancy",
    "experimental_indicator",
    "predictive_anomaly",
]
AlertOperator = Literal["gt", "gte", "lt", "lte", "state_in"]
AlertSeverity = Literal["info", "warning", "critical"]
IncidentLifecycleStatus = Literal["open", "acknowledged", "investigating", "resolved", "dismissed"]
EvidenceClassification = Literal[
    "validated_measurement_rule",
    "experimental_indicator",
    "correlated_temporal_evidence",
    "operator_confirmed_incident",
]

EXPERIMENTAL_ALERT_NOTICE = (
    "Experimental indicator alert: behavioral risk classifications remain unvalidated against external human ground truth."
)
QUEUE_ALERT_NOTICE = "Experimental queue alert based on visible tracker occupancy. Real-world queue accuracy remains unverified."
SUPPORTED_INDICATOR_STATES = {"NORMAL", "ELEVATED", "HIGH", "CRITICAL"}
TERMINAL_INCIDENT_STATUSES = {"resolved", "dismissed"}


def normalize_alert_text(value: str, *, max_length: int | None = None) -> str:
    """Strip unsafe control characters and collapse bounded surrounding whitespace."""
    cleaned = "".join(ch for ch in value if ch >= " " or ch in "\n\t").strip()
    if max_length is not None:
        return cleaned[:max_length]
    return cleaned


class AlertRuleCreate(BaseModel):
    """Create payload for a persistent camera/zone/venue-scoped alert rule."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=400)
    enabled: bool = True
    scope_kind: AlertRuleScope = "camera"
    camera_id: UUID | None = None
    venue_id: UUID | None = None
    floor_id: UUID | None = None
    event_id: UUID | None = None
    zone_id: UUID | None = None
    zone_name: str = Field(default="", max_length=64)
    queue_id: UUID | None = None
    metric_kind: AlertMetricKind = "estimated_count"
    operator: AlertOperator = "gte"
    threshold_value: float | None = Field(default=None, ge=-1_000_000.0, le=1_000_000.0)
    threshold_states: list[str] = Field(default_factory=lambda: ["HIGH", "CRITICAL"], max_length=4)
    indicator_id: str | None = Field(default=None, max_length=64)
    severity: AlertSeverity = "warning"
    persistence_s: float = Field(default=2.0, ge=0.0, le=3600.0)
    hysteresis_delta: float = Field(default=1.0, ge=0.0, le=100_000.0)
    cooldown_s: float = Field(default=30.0, ge=0.0, le=86_400.0)
    dedup_window_s: float = Field(default=60.0, ge=0.0, le=86_400.0)
    requires_calibration: bool = False
    owner_username: str | None = Field(default=None, min_length=3, max_length=64)

    @model_validator(mode="after")
    def _validate_rule(self) -> AlertRuleCreate:
        self.name = normalize_alert_text(self.name, max_length=120)
        self.description = normalize_alert_text(self.description, max_length=400)
        self.zone_name = normalize_alert_text(self.zone_name, max_length=64)
        if not self.name:
            raise ValueError("Alert rule name is required.")
        if self.scope_kind == "camera" and self.camera_id is None:
            raise ValueError("Camera-scoped alert rule requires camera_id.")
        if self.scope_kind == "venue" and self.venue_id is None:
            raise ValueError("Venue-scoped alert rule requires venue_id.")
        if self.scope_kind == "floor" and (self.venue_id is None or self.floor_id is None):
            raise ValueError("Floor-scoped alert rule requires venue_id and floor_id.")
        if self.scope_kind == "event" and (self.venue_id is None or self.event_id is None):
            raise ValueError("Event-scoped alert rule requires venue_id and event_id.")
        if self.metric_kind == "zone_occupancy" and self.zone_id is None:
            raise ValueError("Zone occupancy rules require zone_id.")
        if self.metric_kind == "queue_occupancy":
            if self.scope_kind != "camera" or self.queue_id is None or self.zone_id or self.zone_name:
                raise ValueError("Queue occupancy rules require a camera and queue, with no zone scope.")
            if self.requires_calibration or (self.threshold_value is not None and self.threshold_value < 0):
                raise ValueError("Queue occupancy thresholds must be non-negative tracked-person counts.")
        elif self.queue_id is not None:
            raise ValueError("Only queue occupancy rules can specify a queue.")
        if self.metric_kind == "predictive_anomaly" and (self.zone_id is not None or self.zone_name):
            raise ValueError("Predictive anomaly alerts support scene-wide observations only.")
        if self.metric_kind in {"experimental_indicator", "predictive_anomaly"}:
            if self.operator != "state_in":
                raise ValueError("Experimental or predictive indicator rules must use operator 'state_in'.")
            normalized_states = [s.strip().upper() for s in self.threshold_states if s.strip()]
            if not normalized_states or any(s not in SUPPORTED_INDICATOR_STATES for s in normalized_states):
                raise ValueError("Invalid experimental indicator state threshold.")
            self.threshold_states = list(dict.fromkeys(normalized_states))
            self.threshold_value = None
        else:
            if self.operator == "state_in":
                raise ValueError("Numeric metric rules require a numeric comparison operator.")
            if self.threshold_value is None or not math.isfinite(self.threshold_value):
                raise ValueError("Numeric metric rules require a finite threshold_value.")
            self.threshold_states = []
        if self.indicator_id is not None:
            self.indicator_id = normalize_alert_text(self.indicator_id, max_length=64) or None
        return self


class AlertRuleUpdate(BaseModel):
    """Partial update payload for an existing alert rule."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    expected_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=400)
    enabled: bool | None = None
    severity: AlertSeverity | None = None
    operator: AlertOperator | None = None
    threshold_value: float | None = Field(default=None, ge=-1_000_000.0, le=1_000_000.0)
    threshold_states: list[str] | None = Field(default=None, max_length=4)
    persistence_s: float | None = Field(default=None, ge=0.0, le=3600.0)
    hysteresis_delta: float | None = Field(default=None, ge=0.0, le=100_000.0)
    cooldown_s: float | None = Field(default=None, ge=0.0, le=86_400.0)
    dedup_window_s: float | None = Field(default=None, ge=0.0, le=86_400.0)
    requires_calibration: bool | None = None

    @model_validator(mode="after")
    def _normalize_fields(self) -> AlertRuleUpdate:
        if self.name is not None:
            self.name = normalize_alert_text(self.name, max_length=120)
            if not self.name:
                raise ValueError("Alert rule name cannot be blank.")
        if self.description is not None:
            self.description = normalize_alert_text(self.description, max_length=400)
        if self.threshold_states is not None:
            cleaned = [s.strip().upper() for s in self.threshold_states if s.strip()]
            if not cleaned or any(s not in SUPPORTED_INDICATOR_STATES for s in cleaned):
                raise ValueError("Invalid experimental indicator state threshold.")
            self.threshold_states = list(dict.fromkeys(cleaned))
        return self


class IncidentCreateRequest(BaseModel):
    """Operator-created or confirmed manual incident tied to authorized context."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    title: str = Field(min_length=1, max_length=140)
    description: str = Field(default="", max_length=1000)
    severity: AlertSeverity = "warning"
    camera_id: UUID | None = None
    session_id: UUID | None = None
    job_id: UUID | None = None
    venue_id: UUID | None = None
    floor_id: UUID | None = None
    event_id: UUID | None = None
    zone_id: UUID | None = None
    geometry_revision: int | None = Field(default=None, ge=1)
    frame_index: int | None = Field(default=None, ge=0)
    timestamp_s: float | None = Field(default=None, ge=0.0)
    note: str = Field(default="", max_length=600)

    @model_validator(mode="after")
    def _normalize_fields(self) -> IncidentCreateRequest:
        self.title = normalize_alert_text(self.title, max_length=140)
        if not self.title:
            raise ValueError("Incident title is required.")
        self.description = normalize_alert_text(self.description, max_length=1000)
        self.note = normalize_alert_text(self.note, max_length=600)
        return self


class CorrelatedPromotionRequest(BaseModel):
    """Promote an M9.9D correlated temporal group into an operator-confirmed incident."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    correlated_group_id: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=140)
    severity: AlertSeverity = "warning"
    venue_id: UUID | None = None
    floor_id: UUID | None = None
    event_id: UUID | None = None
    camera_ids: list[UUID] = Field(default_factory=list, max_length=16)
    summary: str = Field(default="", max_length=1000)
    note: str = Field(default="", max_length=600)

    @model_validator(mode="after")
    def _normalize(self) -> CorrelatedPromotionRequest:
        self.correlated_group_id = normalize_alert_text(self.correlated_group_id, max_length=120)
        self.title = normalize_alert_text(self.title, max_length=140)
        self.summary = normalize_alert_text(self.summary, max_length=1000)
        self.note = normalize_alert_text(self.note, max_length=600)
        if not self.title:
            raise ValueError("Promoted incident title is required.")
        return self


class IncidentTransitionRequest(BaseModel):
    """Transition an incident through the M9.11 investigation lifecycle."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    target_status: IncidentLifecycleStatus
    resolution_reason: str = Field(default="", max_length=500)
    note: str = Field(default="", max_length=600)

    @model_validator(mode="after")
    def _validate_transition(self) -> IncidentTransitionRequest:
        self.resolution_reason = normalize_alert_text(self.resolution_reason, max_length=500)
        self.note = normalize_alert_text(self.note, max_length=600)
        if self.target_status in TERMINAL_INCIDENT_STATUSES and not self.resolution_reason:
            raise ValueError("Resolution reason is required when resolving or dismissing an incident.")
        return self


class IncidentAssignRequest(BaseModel):
    """Assign an incident to an authorized account or clear assignment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    assigned_to: str | None = Field(default=None, min_length=3, max_length=64)
    note: str = Field(default="", max_length=400)

    @model_validator(mode="after")
    def _normalize(self) -> IncidentAssignRequest:
        if self.assigned_to is not None:
            self.assigned_to = normalize_alert_text(self.assigned_to, max_length=64) or None
        self.note = normalize_alert_text(self.note, max_length=400)
        return self


class IncidentNoteRequest(BaseModel):
    """Append an investigation note to an incident audit trail."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    note: str = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def _normalize(self) -> IncidentNoteRequest:
        self.note = normalize_alert_text(self.note, max_length=600)
        if not self.note:
            raise ValueError("Investigation note cannot be blank.")
        return self


class NotificationPreferencesUpdate(BaseModel):
    """Per-user in-app alert notification preferences."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    min_severity: AlertSeverity = "warning"
    enabled_classifications: list[EvidenceClassification] = Field(
        default_factory=lambda: [
            "validated_measurement_rule",
            "correlated_temporal_evidence",
            "operator_confirmed_incident",
        ],
        max_length=4,
    )
    include_experimental: bool = False
    muted_camera_ids: list[UUID] = Field(default_factory=list, max_length=64)
    muted_venue_ids: list[UUID] = Field(default_factory=list, max_length=32)
    quiet_hours_enabled: bool = False
    desktop_badge_enabled: bool = True


class AlertAnalyticsSummary(BaseModel):
    """Incident volume and response-time analytics without fabricated zeros."""

    total_incidents: int
    open_count: int
    acknowledged_count: int
    investigating_count: int
    resolved_count: int
    dismissed_count: int
    by_severity: dict[str, int]
    by_classification: dict[str, int]
    response_sample_count: int
    resolved_sample_count: int
    mean_ack_s: float | None
    median_ack_s: float | None
    p95_ack_s: float | None
    mean_resolve_s: float | None
    median_resolve_s: float | None
    disclosures: list[str]
