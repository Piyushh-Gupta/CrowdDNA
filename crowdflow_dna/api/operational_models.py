"""Validated payloads for operator-configured geometry and archived observations."""

from math import hypot
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

ArtifactKind = Literal["job", "live"]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Counter = Annotated[int, Field(ge=0, le=100_000_000)]
Seconds = Annotated[float, Field(ge=0, le=1_000_000_000, allow_inf_nan=False)]
Point = tuple[Unit, Unit]
IncidentType = Literal["A → B", "B → A", "Entry", "Exit", "Capacity exceeded", "Restricted entry",
                       "Restricted presence", "Bookmark"]


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _validate_polygon(points: list[Point]) -> None:
    edges = list(zip(points, points[1:] + points[:1]))
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)
    if len(edges) < 3 or abs(area) <= 0.0002:
        raise ValueError("A zone needs a nondegenerate polygon.")
    for i, (a, b) in enumerate(edges):
        if hypot(a[0] - b[0], a[1] - b[1]) < 0.008:
            raise ValueError("Zone vertices must be distinct.")
        for j, (c, d) in enumerate(edges[i + 2:], i + 2):
            if i == 0 and j == len(edges) - 1:
                continue
            overlaps = all(max(min(a[k], b[k]), min(c[k], d[k])) <= min(max(a[k], b[k]), max(c[k], d[k]))
                           for k in (0, 1))
            if overlaps and _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0:
                raise ValueError("Zone edges must not intersect.")


class Shape(BaseModel):
    """One normalized finite line or simple polygon."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: UUID
    name: str = Field(min_length=1, max_length=48)
    kind: Literal["line", "zone"]
    points: list[Point] = Field(min_length=2, max_length=24)
    capacity: int = Field(default=0, ge=0, le=10_000)
    restricted: bool = False

    @model_validator(mode="after")
    def validate_geometry(self) -> "Shape":
        """Reject degenerate lines and self-intersecting polygons from every client."""
        if self.kind == "line":
            if len(self.points) != 2 or self.capacity or self.restricted or hypot(
                self.points[0][0] - self.points[1][0], self.points[0][1] - self.points[1][1],
            ) < 0.016:
                raise ValueError("A line needs two distinct endpoints and no zone controls.")
            return self
        _validate_polygon(self.points)
        return self


class SceneArea(BaseModel):
    """An image-normalized visual surface, with optional schematic occupancy."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: UUID
    name: str = Field(min_length=1, max_length=48)
    kind: Literal["road", "crossing", "sidewalk", "platform", "floor", "wall", "boundary", "grass", "path", "obstacle"]
    points: list[Point] = Field(min_length=3, max_length=12)
    zone: bool = False

    @model_validator(mode="after")
    def validate_area(self) -> "SceneArea":
        """Validate the visual footprint without creating measurement geometry."""
        _validate_polygon(self.points)
        return self


class SceneLayoutChange(BaseModel):
    """Replace the presentation layout using an optimistic revision."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    expected_revision: int | None = Field(ge=1)
    title: str = Field(min_length=1, max_length=64)
    areas: list[SceneArea] = Field(max_length=24)

    @model_validator(mode="after")
    def unique_areas(self) -> "SceneLayoutChange":
        """Keep editor selections unambiguous across updates."""
        if len({area.id for area in self.areas}) != len(self.areas):
            raise ValueError("Scene area identifiers must be unique.")
        return self


class GeometryChange(BaseModel):
    """Replace the active geometry using optimistic revision control."""

    expected_revision: int | None
    shapes: list[Shape] = Field(max_length=12)

    @model_validator(mode="after")
    def unique_shapes(self) -> "GeometryChange":
        """Keep shape references unambiguous inside a revision."""
        if len({shape.id for shape in self.shapes}) != len(self.shapes):
            raise ValueError("Shape identifiers must be unique.")
        return self


class Measurement(BaseModel):
    """Cumulative observations for one shape in one review run."""

    shape_id: UUID
    occupancy: Counter = 0
    peak_occupancy: Counter = 0
    entries: Counter = 0
    exits: Counter = 0
    person_seconds: Seconds = 0
    forward: Counter = 0
    reverse: Counter = 0
    entries_60s: Counter = 0
    exits_60s: Counter = 0


class Incident(BaseModel):
    """Observation provenance independent of the investigation note."""

    id: UUID
    shape_id: UUID | None = None
    type: IncidentType
    time: Seconds
    frame: Annotated[int, Field(ge=1, le=1_000_000_000)]
    epoch: Counter = 0
    track: int | None = None


class Checkpoint(BaseModel):
    """Internal snapshot for one operational or bookmark run."""

    revision: int
    run_id: UUID
    serial: Annotated[int, Field(ge=1, le=1_000_000_000)]
    first_time: Seconds
    last_time: Seconds
    clock: Literal["session", "source"]
    metrics: list[Measurement] = Field(max_length=12)
    incidents: list[Incident] = Field(max_length=100)

    @model_validator(mode="after")
    def validate_checkpoint(self) -> "Checkpoint":
        """Reject duplicate metrics and timestamps inconsistent with the checkpoint."""
        if self.last_time < self.first_time or len({row.shape_id for row in self.metrics}) != len(self.metrics):
            raise ValueError("Invalid checkpoint range or repeated metrics.")
        if any(not self.first_time <= row.time <= self.last_time for row in self.incidents):
            raise ValueError("Incident is outside the run interval.")
        return self


class NoteChange(BaseModel):
    """Replace an incident note without altering observation provenance."""

    note: str = Field(max_length=500)


class Bookmark(BaseModel):
    """Operator-supplied frame reference, separate from measured operational incidents."""

    model_config = ConfigDict(extra="forbid")
    id: UUID
    expected_revision: int | None
    frame: Annotated[int, Field(ge=1, le=1_000_000_000)]
    time: Seconds
    epoch: Counter = 0


class PassageGateChange(BaseModel):
    """Assign entry, midpoint, and exit passage roles to shapes in an active revision."""

    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1)
    expected_gate_revision: int | None = Field(default=None, ge=1)
    entry_ids: list[UUID] = Field(default_factory=list, max_length=12)
    midpoint_ids: list[UUID] = Field(default_factory=list, max_length=12)
    exit_ids: list[UUID] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def distinct_roles(self) -> "PassageGateChange":
        """Ensure gate roles contain unique shapes with no cross-role collisions."""
        roles = [self.entry_ids, self.midpoint_ids, self.exit_ids]
        combined = [shape_id for group in roles for shape_id in group]
        if len(set(combined)) != len(combined):
            raise ValueError("Each gate or zone can be assigned to at most one passage role.")
        return self

