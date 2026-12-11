"""Operational geometry over consecutive tracked observations on the source clock."""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import hypot, isfinite
from typing import Any
from uuid import UUID, uuid5

from crowdflow_dna.api.operational_models import Incident, IncidentType, Measurement, Point, Shape, _cross

EDGE_BAND = 0.008
GRID_WIDTH, GRID_HEIGHT = 24, 14


def _continuous_elapsed(
    previous: tuple[int, int, float] | None, epoch: int, ordinal: int, time: float, step: int, max_gap: float,
) -> float:
    if previous and epoch == previous[0] and ordinal == previous[1] + step:
        elapsed = time - previous[2]
        if 0 < elapsed <= max_gap:
            return elapsed
    return 0.0


class SpatialHeatmaps:
    """Accumulate bounded image-space concentration and observed person-seconds."""

    def __init__(self) -> None:
        self.visits = [0] * (GRID_WIDTH * GRID_HEIGHT)
        self.dwell = [0.0] * (GRID_WIDTH * GRID_HEIGHT)
        self._previous: tuple[int, int, float] | None = None
        self._step: int | None = None
        self._visible: Mapping[int, Point] = {}

    def observe(
        self, *, ordinal: int, epoch: int, time: float, step: int, max_gap: float,
        points: Mapping[int, Point], valid: bool,
    ) -> None:
        """Count each valid footpoint and integrate only supported adjacent intervals."""
        if not valid:
            self._previous = None
            self._visible = {}
            return
        elapsed = (
            _continuous_elapsed(self._previous, epoch, ordinal, time, step, max_gap)
            if self._step == step else 0.0
        )
        self.accumulate(points, elapsed)
        self._previous = (epoch, ordinal, time)
        self._step = step

    def accumulate(self, points: Mapping[int, Point], elapsed: float) -> None:
        """Add footpoints using an interval verified by the caller."""
        for identity, point in points.items():
            cell = min(GRID_HEIGHT - 1, int(point[1] * GRID_HEIGHT)) * GRID_WIDTH + min(
                GRID_WIDTH - 1, int(point[0] * GRID_WIDTH),
            )
            self.visits[cell] += 1
            if elapsed and identity in self._visible:
                self.dwell[cell] += elapsed
        self._visible = points

    def snapshot(self) -> dict[str, list[int] | list[float]]:
        """Return a detached copy for transport or persistence."""
        return {"concentration": self.visits.copy(), "dwell": [round(cell, 4) for cell in self.dwell]}


def footpoints(tracks: Sequence[Mapping[str, Any]], width: int, height: int) -> dict[int, Point]:
    """Use finite detector-supported track feet, excluding ambiguous duplicate IDs."""
    points: dict[int, Point] = {}
    seen: set[int] = set()
    duplicates: set[int] = set()
    for row in tracks:
        identity = int(row["track_id"])
        if identity in seen:
            duplicates.add(identity)
        seen.add(identity)
        confidence = row.get("conf")
        if confidence is not None and (not isfinite(confidence) or confidence <= 0):
            continue
        x, y = (row["x"] + row["w"] / 2) / width, (row["y"] + row["h"]) / height
        if isfinite(x) and isfinite(y):
            points[identity] = (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
    for identity in duplicates:
        points.pop(identity)
    return points


def _edge_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    fraction = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy or 1)))
    return hypot(p[0] - a[0] - fraction * dx, p[1] - a[1] - fraction * dy)


def _zone_side(point: Point, vertices: list[Point]) -> int:
    inside = False
    for a, b in zip(vertices[-1:] + vertices[:-1], vertices):
        if _edge_distance(point, a, b) <= EDGE_BAND:
            return 0
        if (a[1] > point[1]) != (b[1] > point[1]) and point[0] < (
            (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0]
        ):
            inside = not inside
    return 1 if inside else -1


@dataclass
class TrackState:
    """Last observed point, latched side and direction of a finite crossing candidate."""

    point: Point
    side: int
    pending: bool = False


@dataclass
class ShapeState:
    """Bounded tracking continuity and rolling entry and exit evidence."""

    metric: Measurement
    tracks: dict[int, TrackState] = field(default_factory=dict)
    entries: deque[float] = field(default_factory=lambda: deque(maxlen=4096))
    exits: deque[float] = field(default_factory=lambda: deque(maxlen=4096))


def _side(distance: float) -> int:
    return (distance > 0) - (distance < 0)


def _line_state(a: Point, b: Point, point: Point, prior: TrackState | None) -> tuple[TrackState, int]:
    signed = _cross(a, b, point)
    raw_side = _side(signed)
    stable = abs(signed) >= EDGE_BAND * hypot(b[0] - a[0], b[1] - a[1])
    if prior is None or not prior.side:
        return TrackState(point, raw_side if stable else 0), 0
    previous_signed = _cross(a, b, prior.point)
    pending = prior.pending
    if raw_side == prior.side:
        pending = False
    elif raw_side and raw_side != _side(previous_signed):
        # Only the segment bracketed by consecutive observed points can establish a crossing.
        fraction = previous_signed / (previous_signed - signed)
        x = prior.point[0] + fraction * (point[0] - prior.point[0])
        y = prior.point[1] + fraction * (point[1] - prior.point[1])
        pending = min(a[0], b[0]) - 1e-12 <= x <= max(a[0], b[0]) + 1e-12 and (
            min(a[1], b[1]) - 1e-12 <= y <= max(a[1], b[1]) + 1e-12
        )
    if not stable:
        return TrackState(point, prior.side, pending), 0
    return TrackState(point, raw_side), raw_side if raw_side != prior.side and pending else 0


class OperationalEvaluator:
    """Measure one immutable geometry revision without spanning observation gaps."""

    def __init__(self, shapes: Sequence[Shape], run_id: UUID) -> None:
        self.shapes = tuple(shapes)
        self.run_id = run_id
        self.states = {shape.id: ShapeState(Measurement(shape_id=shape.id)) for shape in shapes}
        self.previous: tuple[int, int, float] | None = None
        self.heatmaps = SpatialHeatmaps()
        self.visits = self.heatmaps.visits
        self.dwell = self.heatmaps.dwell

    @property
    def metrics(self) -> list[Measurement]:
        """Read cumulative measurements for persistence and presentation."""
        return [state.metric for state in self.states.values()]

    def observe(
        self, *, frame: int, ordinal: int, epoch: int, time: float, step: int,
        max_gap: float, points: Mapping[int, Point], valid: bool = True,
    ) -> list[Incident]:
        """Evaluate an analyzed observation, resetting continuity across skipped or invalid input."""
        elapsed = _continuous_elapsed(self.previous, epoch, ordinal, time, step, max_gap) if valid else 0.0
        contiguous = bool(elapsed)
        self.previous = (epoch, ordinal, time) if valid else None
        self.heatmaps.accumulate(points if valid else {}, elapsed)
        result: list[Incident] = []
        for shape in self.shapes:
            state = self.states[shape.id]
            prior_tracks = state.tracks if contiguous else {}
            state.tracks = {}
            metric = state.metric
            prior_occupancy = metric.occupancy if contiguous else 0
            metric.occupancy = 0

            def emit(kind: IncidentType, identity: int | None = None) -> None:
                key = f"{epoch}:{frame}:{shape.id}:{kind}:{identity}"
                result.append(Incident(id=uuid5(self.run_id, key), shape_id=shape.id, type=kind,
                                       time=time, frame=frame, epoch=epoch, track=identity))

            for identity, point in points.items() if valid else ():
                prior = prior_tracks.get(identity)
                if shape.kind == "line":
                    a, b = shape.points
                    state.tracks[identity], direction = _line_state(a, b, point, prior)
                    if direction > 0:
                        metric.forward += 1
                        emit("A → B", identity)
                    elif direction < 0:
                        metric.reverse += 1
                        emit("B → A", identity)
                    continue
                prior_side = prior.side if prior else 0
                side = _zone_side(point, shape.points) or prior_side
                state.tracks[identity] = TrackState(point, side)
                if side == 1:
                    metric.occupancy += 1
                    if prior_side == 1:
                        metric.person_seconds += elapsed
                    elif shape.restricted:
                        emit("Restricted entry" if prior_side == -1 else "Restricted presence", identity)
                if prior_side == -1 and side == 1:
                    metric.entries += 1
                    state.entries.append(time)
                    emit("Entry", identity)
                elif prior_side == 1 and side == -1:
                    metric.exits += 1
                    state.exits.append(time)
                    emit("Exit", identity)
            for history in (state.entries, state.exits):
                while history and time - history[0] > 60:
                    history.popleft()
            metric.entries_60s, metric.exits_60s = len(state.entries), len(state.exits)
            metric.peak_occupancy = max(metric.peak_occupancy, metric.occupancy)
            if shape.kind == "zone" and shape.capacity and prior_occupancy <= shape.capacity < metric.occupancy:
                emit("Capacity exceeded")
        return result
