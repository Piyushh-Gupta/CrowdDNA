"""Focused checks against the actual PySocialForce simulation engine."""

from __future__ import annotations

import numpy as np
from pydantic import ValidationError
import pytest

from crowdflow_dna.simulation.engine import SimulationCancelled, _arrive, _Pedestrian, run_simulation
from crowdflow_dna.simulation.schemas import SimulationConfig, SimulationLayout, SimulationParameters


def _scenario(*, service: bool = False, seed: int = 17) -> SimulationConfig:
    return SimulationConfig(
        layout=SimulationLayout(
            width_m=12,
            height_m=8,
            entrances=((1.0, 4.0),),
            exits=((11.0, 4.0),),
            service_points=((4.0, 4.0),) if service else (),
        ),
        parameters=SimulationParameters(population=8, duration_s=25, seed=seed, service_time_s=2.0),
    )


def test_model_clock_conservation_and_seeded_reproducibility() -> None:
    """Keep exact same-seed outputs and preserve the active population on each sample."""
    config = _scenario()
    result = run_simulation(config)
    assert result.model_dump_json() == run_simulation(config).model_dump_json()
    assert result.frames[0].agents != run_simulation(_scenario(seed=18)).frames[0].agents
    assert result.evidence_kind == "synthetic_simulation"
    assert result.engine.startswith("PySocialForce ")
    assert [frame.time_s for frame in result.frames] == [step / 2 for step in range(51)]
    assert result.summary.spawned_total == result.summary.exited_total == 8
    assert result.summary.remaining == 0
    assert result.summary.average_exit_rate_per_minute == pytest.approx(19.2)
    for frame in result.frames:
        assert frame.occupancy == frame.arrivals_total - frame.exits_total == len(frame.agents)
        assert len({agent.id for agent in frame.agents}) == frame.occupancy
        assert frame.density_people_per_m2 == pytest.approx(frame.occupancy / 96, abs=1e-6)
        assert all(0 <= agent.x_m <= 12 and 0 <= agent.y_m <= 8 for agent in frame.agents)
        assert frame.queue_length == frame.served_total == 0


def test_service_queue_generates_bounded_metrics() -> None:
    """Count completed modeled service and queued agents separately."""
    result = run_simulation(_scenario(service=True))
    assert result.frames[-1].served_total == result.summary.exited_total == 8
    assert result.summary.peak_queue_length > 0
    assert result.summary.mean_service_wait_s is not None and result.summary.mean_service_wait_s > 0
    assert all(0 <= frame.queue_length <= frame.occupancy for frame in result.frames)
    assert all(frame.exits_total <= frame.served_total <= frame.arrivals_total for frame in result.frames)


def test_near_wall_entrance_never_seeds_agents_across_a_solid_barrier() -> None:
    """Apply obstacle geometry before the first movement step."""
    config = SimulationConfig(
        layout=SimulationLayout(
            width_m=12,
            height_m=8,
            entrances=((5.0, 4.0),),
            exits=((10.0, 4.0),),
            obstacles=(((5.05, 0.0), (5.05, 8.0)),),
        ),
        parameters=SimulationParameters(population=8, duration_s=20, seed=17),
    )
    result = run_simulation(config)
    assert result.frames[0].agents and result.frames[0].agents[0].x_m < 5.05
    assert result.summary.spawned_total == result.summary.remaining == 8
    assert result.summary.exited_total == 0
    assert all(agent.x_m <= 5.05 for frame in result.frames for agent in frame.agents)


@pytest.mark.parametrize("service", [False, True])
def test_goal_within_radius_does_not_complete_through_a_wall(service: bool) -> None:
    """Only mark an exit or service arrival if its point is reachable on that side."""
    config = SimulationConfig(
        layout=SimulationLayout(
            width_m=8,
            height_m=4,
            entrances=((1.0, 2.0),),
            exits=((7.0, 2.0),) if service else ((4.1, 2.0),),
            obstacles=(((4.0, 0.0), (4.0, 4.0)),),
            service_points=((4.1, 2.0),) if service else (),
        ),
    )
    agent = _Pedestrian(1, np.asarray((3.8, 2.0)), np.zeros(2), config.layout.exits[0], 0 if service else None)
    remaining, exited = _arrive([agent], config, 5, np.asarray(config.layout.obstacles))
    assert len(remaining) == 1
    assert exited == 0
    assert agent.waiting_since is None


def test_rejects_portal_on_a_solid_obstacle() -> None:
    """Require explicit openings when a portal would otherwise lie on a solid line."""
    with pytest.raises(ValidationError, match="cannot be placed on an obstacle"):
        SimulationLayout(
            width_m=8, height_m=4, entrances=((1.0, 2.0),), exits=((4.0, 1.0),),
            obstacles=(((4.0, 0.0), (4.0, 4.0)),),
        )


def test_cancellation_ends_a_started_real_solver_run() -> None:
    """Stop between bounded steps without publishing a completed result."""
    progress: list[float] = []
    with pytest.raises(SimulationCancelled):
        run_simulation(
            _scenario(), cancelled=lambda: bool(progress and progress[-1] >= 0.2), progress=progress.append,
        )
    assert progress[0] == 0
    assert progress[-1] == pytest.approx(0.2)
    assert progress == sorted(set(progress))
