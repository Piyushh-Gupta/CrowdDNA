"""Bounded inputs and reproducible results for the synthetic simulator."""

from __future__ import annotations

from itertools import combinations
from math import dist
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_Coordinate = Annotated[float, Field(ge=0, le=100)]
SimulationPoint = tuple[_Coordinate, _Coordinate]
SimulationSegment = tuple[SimulationPoint, SimulationPoint]
_PORTAL_CLEARANCE_M = 1e-5


def _point_segment_distance(point: SimulationPoint, segment: SimulationSegment) -> float:
    (ax, ay), (bx, by) = segment
    dx, dy = bx - ax, by - ay
    projection = ((point[0] - ax) * dx + (point[1] - ay) * dy) / (dx * dx + dy * dy)
    fraction = min(1.0, max(0.0, projection))
    return dist(point, (ax + fraction * dx, ay + fraction * dy))


class SimulationLayout(BaseModel):
    """An assumed metric rectangle with explicit points and barrier segments."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    width_m: float = Field(ge=4, le=100)
    height_m: float = Field(ge=4, le=100)
    entrances: tuple[SimulationPoint, ...] = Field(min_length=1, max_length=4)
    exits: tuple[SimulationPoint, ...] = Field(min_length=1, max_length=4)
    obstacles: tuple[SimulationSegment, ...] = Field(default=(), max_length=12)
    service_points: tuple[SimulationPoint, ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def validate_geometry(self) -> SimulationLayout:
        """Keep geometry inside its envelope and bound obstacle sampling work."""
        portals = (*self.entrances, *self.exits, *self.service_points)
        points = (*portals, *(point for segment in self.obstacles for point in segment))
        if any(x > self.width_m or y > self.height_m for x, y in points):
            raise ValueError("Layout coordinates must be inside the assumed dimensions.")
        if any(dist(a, b) < 1.0 for a, b in combinations(portals, 2)):
            raise ValueError("Entrances, exits and service points must be at least 1 m apart.")
        lengths = [dist(a, b) for a, b in self.obstacles]
        if any(length < 0.5 for length in lengths) or sum(lengths) > 350:
            raise ValueError("Obstacle segments must be at least 0.5 m and total at most 350 m.")
        if any(_point_segment_distance(portal, segment) < _PORTAL_CLEARANCE_M
               for portal in portals for segment in self.obstacles):
            raise ValueError("Entrances, exits and service points cannot be placed on an obstacle.")
        return self


class SimulationParameters(BaseModel):
    """Input assumptions with fixed CPU, trajectory and time limits."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    population: int = Field(default=20, ge=1, le=80)
    duration_s: int = Field(default=30, ge=5, le=60)
    seed: int = Field(default=1, ge=0, le=4_294_967_295)
    arrival_rate_per_s: float = Field(default=2, ge=0.05, le=12)
    desired_speed_mps: float = Field(default=1.3, ge=0.3, le=2.5)
    service_time_s: float = Field(default=3.0, ge=0, le=15)


class SimulationConfig(BaseModel):
    """The complete engine input for one independent run."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    layout: SimulationLayout
    parameters: SimulationParameters = Field(default_factory=SimulationParameters)


class SimulatedAgent(BaseModel):
    """One local synthetic pedestrian position at a sampled time."""

    id: int
    x_m: float
    y_m: float


class SimulationFrame(BaseModel):
    """Synthetic positions and counters sampled on the fixed model clock."""

    time_s: float
    agents: tuple[SimulatedAgent, ...]
    occupancy: int
    density_people_per_m2: float
    arrivals_total: int
    exits_total: int
    served_total: int
    queue_length: int
    mean_speed_mps: float | None
    slow_fraction: float | None


class SimulationSummary(BaseModel):
    """Aggregate synthetic counts, modeled rates and descriptive proxies."""

    spawned_total: int
    exited_total: int
    remaining: int
    peak_occupancy: int
    peak_density_people_per_m2: float
    average_exit_rate_per_minute: float
    peak_queue_length: int
    mean_service_wait_s: float | None
    mean_slow_fraction: float | None


class SimulationResult(BaseModel):
    """Self-labeled playback data that stays separate from observed evidence."""

    evidence_kind: Literal["synthetic_simulation"] = "synthetic_simulation"
    engine: str
    assumptions: tuple[str, ...]
    frames: tuple[SimulationFrame, ...]
    summary: SimulationSummary
