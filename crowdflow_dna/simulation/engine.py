"""Run controlled scenario inputs through the existing PySocialForce solver."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
import logging
from math import ceil, floor
from statistics import fmean
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .schemas import (
    _PORTAL_CLEARANCE_M,
    SimulatedAgent,
    SimulationConfig,
    SimulationFrame,
    SimulationPoint,
    SimulationResult,
    SimulationSummary,
)


_DT = 0.25
_SAMPLE_STEPS = 2
_REACH_M = 0.5
_OBSTACLE_SAMPLES_PER_M = 4.0
_IMPORT_LOCK = Lock()
_ASSUMPTIONS = (
    "Synthetic what-if scenario. Coordinates and density use assumed layout dimensions.",
    "PySocialForce integrates at 0.25 s. Positions are retained at 0.5 s. Arrivals are scheduled from time zero.",
    "Portals and service assignments are seeded. Goals are reached within 0.5 m of their point.",
    "Each service point serves one arrival at a time in arrival order. Queue length excludes agents in service.",
    "Waiting time measures arrivals through the start of service. Unstarted waits are excluded from the mean.",
    "Slow fraction describes traveling agents below half the requested speed. It is a congestion proxy only.",
    "Barriers constrain model steps. There is no route planner, calibrated pedestrian behavior or safety certification.",
)


class SimulationCancelled(RuntimeError):
    """A requested cancellation stopped the run before a complete result."""


def _load_solver() -> type[Any]:
    """Import the pinned solver on demand and undo its import-time logger changes."""
    with _IMPORT_LOCK:
        logger = logging.getLogger()
        level, handlers = logger.level, tuple(logger.handlers)
        try:
            from pysocialforce import Simulator
        except ImportError as exc:
            raise RuntimeError("PySocialForce is unavailable in the simulation runtime.") from exc
        finally:
            logger.setLevel(level)
            for handler in tuple(logger.handlers):
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
    return Simulator


@dataclass
class _Pedestrian:
    identity: int
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    exit_point: SimulationPoint
    service_index: int | None
    waiting_since: int | None = None
    service_until: int | None = None

    def goal(self, service_points: Sequence[SimulationPoint]) -> SimulationPoint:
        if self.service_index is None:
            return self.exit_point
        return service_points[self.service_index]


def _spawn(
    identity: int, config: SimulationConfig, random: np.random.Generator, segments: NDArray[np.float64],
) -> _Pedestrian:
    layout = config.layout
    portal = np.asarray(layout.entrances[random.integers(len(layout.entrances))])
    lower = np.maximum(portal - 0.18, 0.04)
    upper = np.minimum(portal + 0.18, np.asarray((layout.width_m, layout.height_m)) - 0.04)
    position = random.uniform(lower, upper)
    # Geometry validation guarantees a nonzero clear neighborhood at the portal.
    while np.linalg.norm(position - portal) >= _PORTAL_CLEARANCE_M:
        if not _barrier_hits(portal[None, :], position[None, :], segments)[0]:
            break
        position = (position + portal) / 2
    exit_point = layout.exits[random.integers(len(layout.exits))]
    service_index = int(random.integers(len(layout.service_points))) if layout.service_points else None
    goal = exit_point if service_index is None else layout.service_points[service_index]
    direction = np.asarray(goal) - position
    velocity = direction * (config.parameters.desired_speed_mps / float(np.linalg.norm(direction)))
    return _Pedestrian(identity, position, velocity, exit_point, service_index)


def _cross(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def _barrier_hits(
    start: NDArray[np.float64], end: NDArray[np.float64], segments: NDArray[np.float64],
) -> NDArray[np.bool_]:
    if not segments.size:
        return np.zeros(len(start), dtype=bool)
    a, b = segments[:, 0], segments[:, 1]
    start, end = start[:, None, :], end[:, None, :]
    move, wall = end - start, b - a
    overlaps = np.all(
        (np.maximum(start, end) >= np.minimum(a, b)) & (np.maximum(a, b) >= np.minimum(start, end)), axis=2,
    )
    crosses_wall = _cross(wall, start - a) * _cross(wall, end - a) <= 0
    crosses_path = _cross(move, a - start) * _cross(move, b - start) <= 0
    return np.any(overlaps & crosses_wall & crosses_path, axis=1)


def _move(
    solver: Any, active: Sequence[_Pedestrian], config: SimulationConfig, segments: NDArray[np.float64],
) -> None:
    if not active:
        return
    starts = np.stack([agent.position for agent in active])
    velocity = np.stack([agent.velocity for agent in active])
    holding = np.asarray([agent.waiting_since is not None for agent in active])
    goals = np.asarray([agent.goal(config.layout.service_points) for agent in active])
    goals[holding] = starts[holding]
    solver.peds.initial_speeds = np.full(len(active), config.parameters.desired_speed_mps)
    solver.peds.update(np.column_stack((starts, velocity, goals)), None)
    # PySocialForce stores whole-state history. Dynamic membership and playback
    # snapshots are managed here, so its per-step buffers do not need to grow.
    with np.errstate(divide="ignore", invalid="ignore"):
        solver.step()
    ends = solver.peds.pos()
    if not np.isfinite(ends).all():
        raise RuntimeError("The solver returned a non-finite simulated position.")
    ends = np.clip(ends, (0, 0), (config.layout.width_m, config.layout.height_m))
    constrained = holding | _barrier_hits(starts, ends, segments)
    ends[constrained] = starts[constrained]
    for agent, start, end in zip(active, starts, ends, strict=True):
        agent.position = end.copy()
        agent.velocity = (end - start) / _DT
    solver.peds.ped_states.clear()
    solver.peds.group_states.clear()


def _arrive(
    active: list[_Pedestrian], config: SimulationConfig, step: int, segments: NDArray[np.float64],
) -> tuple[list[_Pedestrian], int]:
    if not active:
        return active, 0
    positions = np.stack([agent.position for agent in active])
    goals = np.asarray([agent.goal(config.layout.service_points) for agent in active])
    reached = (np.linalg.norm(positions - goals, axis=1) <= _REACH_M) & ~_barrier_hits(positions, goals, segments)
    remaining: list[_Pedestrian] = []
    exits = 0
    for agent, at_goal in zip(active, reached, strict=True):
        if agent.waiting_since is None and at_goal:
            if agent.service_index is None:
                exits += 1
                continue
            agent.waiting_since = step
            agent.velocity.fill(0)
        remaining.append(agent)
    return remaining, exits


def _serve(active: Sequence[_Pedestrian], config: SimulationConfig, step: int, waits: list[float]) -> int:
    serviced = 0
    for index in range(len(config.layout.service_points)):
        queue = [agent for agent in active if agent.service_index == index and agent.waiting_since is not None]
        attending = next((agent for agent in queue if agent.service_until is not None), None)
        if attending is not None:
            assert attending.service_until is not None
            if attending.service_until > step:
                continue
            attending.service_index = attending.waiting_since = attending.service_until = None
            queue.remove(attending)
            serviced += 1
        steps = ceil(config.parameters.service_time_s / _DT)
        queue.sort(key=lambda agent: (agent.waiting_since, agent.identity))
        for agent in queue if steps == 0 else queue[:1]:
            assert agent.waiting_since is not None
            waits.append((step - agent.waiting_since) * _DT)
            if steps == 0:
                agent.service_index = agent.waiting_since = None
                serviced += 1
            else:
                agent.service_until = step + steps
    return serviced


def run_simulation(
    config: SimulationConfig,
    *,
    cancelled: Callable[[], bool] | None = None,
    progress: Callable[[float], None] | None = None,
) -> SimulationResult:
    """Run the bounded synthetic scene, checking cancellation at each time step.

    Args:
        config: Explicit geometry and repeatable assumptions.
        cancelled: Optional callback that requests cancellation when true.
        progress: Optional callback receiving a completed fraction from zero to one.
    """
    if cancelled is not None and cancelled():
        raise SimulationCancelled("Simulation cancelled.")
    simulator = _load_solver()
    params, layout = config.parameters, config.layout
    random = np.random.default_rng(params.seed)
    segments = np.asarray(layout.obstacles)
    solver = simulator(state=np.zeros((1, 6)), groups=None)
    solver.peds.step_width = _DT
    solver.peds.max_speed_multiplier = 1.0
    solver.env.resolution = _OBSTACLE_SAMPLES_PER_M
    solver.env.obstacles = [[a[0], b[0], a[1], b[1]] for a, b in layout.obstacles]
    solver.peds.ped_states.clear()
    solver.peds.group_states.clear()
    area, total_steps = layout.width_m * layout.height_m, int(params.duration_s / _DT)
    active: list[_Pedestrian] = []
    frames: list[SimulationFrame] = []
    waits: list[float] = []
    slow_fractions: list[float] = []
    spawned = exited = serviced = peak_occupancy = peak_queue = 0
    for step in range(total_steps + 1):
        if cancelled is not None and cancelled():
            raise SimulationCancelled("Simulation cancelled.")
        stamp = step * _DT
        _move(solver, active, config, segments)
        active, exits_now = _arrive(active, config, step, segments)
        exited += exits_now
        serviced += _serve(active, config, step, waits)

        scheduled = min(params.population, 1 + floor(params.arrival_rate_per_s * stamp + 1e-9))
        active.extend(_spawn(agent, config, random, segments) for agent in range(spawned + 1, scheduled + 1))
        spawned = scheduled
        occupancy = len(active)
        queue_length = sum(agent.waiting_since is not None and agent.service_until is None for agent in active)
        speeds = [float(np.linalg.norm(agent.velocity)) for agent in active if agent.waiting_since is None]
        slow_fraction = sum(speed < params.desired_speed_mps / 2 for speed in speeds) / len(speeds) if speeds else None
        if slow_fraction is not None:
            slow_fractions.append(slow_fraction)
        peak_occupancy, peak_queue = max(peak_occupancy, occupancy), max(peak_queue, queue_length)
        if step % _SAMPLE_STEPS == 0:
            frames.append(SimulationFrame(
                time_s=stamp,
                agents=tuple(
                    SimulatedAgent(id=agent.identity, x_m=round(float(agent.position[0]), 4),
                                   y_m=round(float(agent.position[1]), 4)) for agent in active
                ),
                occupancy=occupancy,
                density_people_per_m2=round(occupancy / area, 6),
                arrivals_total=spawned,
                exits_total=exited,
                served_total=serviced,
                queue_length=queue_length,
                mean_speed_mps=round(fmean(speeds), 6) if speeds else None,
                slow_fraction=round(slow_fraction, 6) if slow_fraction is not None else None,
            ))
            if progress is not None:
                progress(step / total_steps)

    return SimulationResult(
        engine=f"PySocialForce {version('PySocialForce')}",
        assumptions=_ASSUMPTIONS,
        frames=tuple(frames),
        summary=SimulationSummary(
            spawned_total=spawned,
            exited_total=exited,
            remaining=len(active),
            peak_occupancy=peak_occupancy,
            peak_density_people_per_m2=round(peak_occupancy / area, 6),
            average_exit_rate_per_minute=round(exited * 60 / params.duration_s, 6),
            peak_queue_length=peak_queue,
            mean_service_wait_s=round(fmean(waits), 6) if waits else None,
            mean_slow_fraction=round(fmean(slow_fractions), 6) if slow_fractions else None,
        ),
    )
