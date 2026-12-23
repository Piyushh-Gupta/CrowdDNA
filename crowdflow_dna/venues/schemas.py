"""Validated Pydantic v2 contracts and scientific disclaimers for venue and floorplan management."""

from __future__ import annotations

import math
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crowdflow_dna.spatial.polygon import Point, Unit, validate_polygon as _validate_polygon

FOV_DISCLAIMER: Literal["Manual visual operator reference — not measured spatial coverage"] = (
    "Manual visual operator reference — not measured spatial coverage"
)
VENUE_MONITORING_NOTICE = (
    "Per-camera observations remain isolated in each camera's calibration frame; "
    "occupancy is never summed across cameras and floorplan overlays do not measure physical spatial overlap."
)

VenueType = Literal[
    "stadium",
    "transit_station",
    "airport",
    "mall",
    "plaza",
    "campus",
    "event_hall",
    "corridor",
    "other",
]
FloorplanZoneKind = Literal[
    "entry",
    "exit",
    "concourse",
    "queue",
    "restricted",
    "staging",
    "corridor",
    "other",
]
EventStatus = Literal["planned", "active", "completed", "cancelled"]


def normalize_text(value: str, *, max_length: int | None = None) -> str:
    """Reject control characters, normalize surrounding whitespace, and enforce optional length bounds."""
    if any(ord(ch) < 32 and ch not in "\t " for ch in value):
        raise ValueError("Text fields cannot contain control characters.")
    cleaned = value.strip()
    if max_length is not None and len(cleaned) > max_length:
        raise ValueError(f"Text fields must be {max_length} characters or shorter.")
    return cleaned


def normalize_tags(raw: list[str]) -> list[str]:
    """Deduplicate and bound descriptive tags case-insensitively."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw:
        tag = normalize_text(item)
        if not tag:
            continue
        if len(tag) > 40:
            raise ValueError("Tags must be 40 characters or shorter.")
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(tag)
    return cleaned


class VenueCreate(BaseModel):
    """Administrator payload for creating a persistent venue."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=120)
    venue_type: VenueType = "other"
    address: str = Field(default="", max_length=240)
    timezone: str = Field(default="UTC", min_length=1, max_length=64)
    description: str = Field(default="", max_length=500)
    tags: list[str] = Field(default_factory=list, max_length=16)
    owner_username: str | None = Field(default=None, min_length=3, max_length=64)

    @model_validator(mode="after")
    def _normalize_fields(self) -> VenueCreate:
        self.name = normalize_text(self.name)
        if not self.name:
            raise ValueError("Venue name is required.")
        self.address = normalize_text(self.address)
        self.timezone = normalize_text(self.timezone) or "UTC"
        self.description = normalize_text(self.description)
        self.tags = normalize_tags(self.tags)
        return self


class VenueUpdate(BaseModel):
    """Administrator partial/versioned update for an existing venue."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    expected_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    venue_type: VenueType | None = None
    address: str | None = Field(default=None, max_length=240)
    timezone: str | None = Field(default=None, min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=500)
    tags: list[str] | None = Field(default=None, max_length=16)
    owner_username: str | None = Field(default=None, min_length=3, max_length=64)

    @model_validator(mode="after")
    def _normalize_fields(self) -> VenueUpdate:
        if self.name is not None:
            self.name = normalize_text(self.name)
            if not self.name:
                raise ValueError("Venue name cannot be blank.")
        if self.address is not None:
            self.address = normalize_text(self.address)
        if self.timezone is not None:
            self.timezone = normalize_text(self.timezone)
            if not self.timezone:
                raise ValueError("Timezone cannot be blank.")
        if self.description is not None:
            self.description = normalize_text(self.description)
        if self.tags is not None:
            self.tags = normalize_tags(self.tags)
        return self


class FloorCreate(BaseModel):
    """Administrator payload for adding a floor or level to a venue."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=120)
    level_order: int = Field(default=0, ge=-20, le=200)
    description: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _normalize_fields(self) -> FloorCreate:
        self.name = normalize_text(self.name)
        if not self.name:
            raise ValueError("Floor name is required.")
        self.description = normalize_text(self.description)
        return self


class FloorUpdate(BaseModel):
    """Administrator partial/versioned update for a venue floor."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    expected_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    level_order: int | None = Field(default=None, ge=-20, le=200)
    description: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _normalize_fields(self) -> FloorUpdate:
        if self.name is not None:
            self.name = normalize_text(self.name)
            if not self.name:
                raise ValueError("Floor name cannot be blank.")
        if self.description is not None:
            self.description = normalize_text(self.description)
        return self


class FloorplanZone(BaseModel):
    """Normalized simple polygon drawn by an operator/admin on a floorplan."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    id: UUID
    name: str = Field(min_length=1, max_length=64)
    kind: FloorplanZoneKind = "other"
    points: list[Point] = Field(min_length=3, max_length=24)
    capacity: int = Field(default=0, ge=0, le=100_000)
    restricted: bool = False
    color: str = Field(default="#38bdf8", max_length=16)
    notes: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _validate_zone_geometry(self) -> FloorplanZone:
        self.name = normalize_text(self.name)
        if not self.name:
            raise ValueError("Zone name is required.")
        self.notes = normalize_text(self.notes)
        self.color = normalize_text(self.color) or "#38bdf8"
        _validate_polygon(self.points)
        return self


class FloorplanFovCone(BaseModel):
    """Schematic visual camera field-of-view wedge without physical distance calibration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    heading_deg: float = Field(ge=0.0, lt=360.0)
    spread_deg: float = Field(default=60.0, gt=0.0, le=180.0)
    radius_norm: float = Field(default=0.15, gt=0.0, le=1.0)
    disclaimer: Literal["Manual visual operator reference — not measured spatial coverage"] = FOV_DISCLAIMER


class FloorplanCameraMarker(BaseModel):
    """Normalized camera icon placement and optional manual FOV cone on a floorplan."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    camera_id: UUID
    x: Unit
    y: Unit
    label: str = Field(default="", max_length=64)
    fov: FloorplanFovCone | None = None
    fov_disclaimer: Literal["Manual visual operator reference — not measured spatial coverage"] = FOV_DISCLAIMER

    @model_validator(mode="after")
    def _normalize_marker(self) -> FloorplanCameraMarker:
        self.label = normalize_text(self.label)
        return self


class FloorplanCountingLine(BaseModel):
    """Normalized directional counting line drawn on a floorplan."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    x1: Unit
    y1: Unit
    x2: Unit
    y2: Unit
    direction_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    camera_id: UUID | None = None

    @model_validator(mode="after")
    def _validate_counting_line(self) -> FloorplanCountingLine:
        self.id = normalize_text(self.id, max_length=64)
        if not self.id:
            raise ValueError("Counting line identifier is required.")
        self.label = normalize_text(self.label, max_length=64)
        if not self.label:
            raise ValueError("Counting line label is required.")
        if math.hypot(self.x2 - self.x1, self.y2 - self.y1) < 0.016:
            raise ValueError("Counting line must have non-degenerate length.")
        return self


class FloorplanAnnotationsUpdate(BaseModel):
    """Immutable annotation revision payload guarded by expected_revision_id."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    expected_revision_id: str | None = Field(default=None, min_length=1, max_length=64)
    zones: list[FloorplanZone] = Field(default_factory=list, max_length=64)
    camera_markers: list[FloorplanCameraMarker] = Field(default_factory=list, max_length=64)
    counting_lines: list[FloorplanCountingLine] = Field(default_factory=list, max_length=32)
    scale_reference: str = Field(default="", max_length=200)
    note: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _validate_uniqueness(self) -> FloorplanAnnotationsUpdate:
        if len({zone.id for zone in self.zones}) != len(self.zones):
            raise ValueError("Floorplan zone identifiers must be unique.")
        if len({marker.camera_id for marker in self.camera_markers}) != len(self.camera_markers):
            raise ValueError("Floorplan camera marker identifiers must be unique.")
        if len({line.id for line in self.counting_lines}) != len(self.counting_lines):
            raise ValueError("Floorplan counting line identifiers must be unique.")
        self.scale_reference = normalize_text(self.scale_reference)
        self.note = normalize_text(self.note)
        return self


class CameraAssignmentCreate(BaseModel):
    """Administrator payload for assigning a registered camera to a venue floor."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    camera_id: UUID
    event_id: UUID | None = None
    label: str = Field(default="", max_length=64)
    notes: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _normalize_fields(self) -> CameraAssignmentCreate:
        self.label = normalize_text(self.label)
        self.notes = normalize_text(self.notes)
        return self


class OperationalEventCreate(BaseModel):
    """Administrator payload for scheduling or declaring an operational event."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=120)
    floor_id: UUID | None = None
    description: str = Field(default="", max_length=500)
    starts_at: float | None = Field(default=None, ge=0.0)
    ends_at: float | None = Field(default=None, ge=0.0)
    expected_attendance: int | None = Field(default=None, ge=0, le=5_000_000)

    @model_validator(mode="after")
    def _validate_event(self) -> OperationalEventCreate:
        self.name = normalize_text(self.name)
        if not self.name:
            raise ValueError("Event name is required.")
        self.description = normalize_text(self.description)
        if self.starts_at is not None and self.ends_at is not None and self.ends_at < self.starts_at:
            raise ValueError("ends_at must be greater than or equal to starts_at.")
        return self


class OperationalEventUpdate(BaseModel):
    """Administrator partial/versioned update for an operational event."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    expected_version: int | None = Field(default=None, ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    floor_id: UUID | None = None
    description: str | None = Field(default=None, max_length=500)
    starts_at: float | None = Field(default=None, ge=0.0)
    ends_at: float | None = Field(default=None, ge=0.0)
    expected_attendance: int | None = Field(default=None, ge=0, le=5_000_000)

    @model_validator(mode="after")
    def _validate_update(self) -> OperationalEventUpdate:
        if self.name is not None:
            self.name = normalize_text(self.name)
            if not self.name:
                raise ValueError("Event name cannot be blank.")
        if self.description is not None:
            self.description = normalize_text(self.description)
        if self.starts_at is not None and self.ends_at is not None and self.ends_at < self.starts_at:
            raise ValueError("ends_at must be greater than or equal to starts_at.")
        return self


class OperationalEventTransition(BaseModel):
    """Lifecycle status transition for an operational event."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    status: Literal["active", "completed", "cancelled"]
    expected_version: int | None = Field(default=None, ge=1)


class EventSessionBind(BaseModel):
    """Bind a live monitoring session to an operational event."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    session_id: UUID
    camera_id: UUID | None = None
