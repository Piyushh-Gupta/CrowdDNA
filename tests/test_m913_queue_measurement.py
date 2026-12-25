"""Controlled trajectory validation of authoritative queue metrics."""

from typing import Any
from uuid import UUID

import pytest

from crowdflow_dna.api.passage_intelligence import PassageObservation
from crowdflow_dna.queueing.measurement import MAX_EVENTS, MAX_IDENTITIES, MAX_SERIES, QueueAccumulator


def _line(key: int, x: float) -> dict[str, Any]:
    return {"id": str(UUID(int=key)), "name": f"Gate {key}", "kind": "line", "points": [(x, .7), (x, .3)]}


def _queue(*, service: bool = True, entry_direction: str = "forward") -> QueueAccumulator:
    return QueueAccumulator({
        "id": str(UUID(int=9)), "revision": 1,
        "region": {"id": str(UUID(int=4)), "name": "Waiting area", "kind": "zone",
                   "points": [(.2, .1), (.8, .1), (.8, .9), (.2, .9)]},
        "entry_gate": _line(1, .2), "entry_direction": entry_direction,
        "service_gate": _line(2, .6) if service else None, "service_direction": "forward",
        "exit_gate": _line(3, .8), "exit_direction": "forward",
    }, session_id=str(UUID(int=10)), clock="source_timeline")


def _frame(
    ordinal: int, x: float | None, *, y: float = .5, epoch: int = 1, step: int = 1,
    seconds: float | None = None, geometry_revision: int = 1, valid: bool = True,
) -> PassageObservation:
    time = (ordinal - 1) if seconds is None else seconds
    return PassageObservation(
        ordinal, epoch, time, round(time * 1_000_000), step, 1.5, {7: (x, y)} if x is not None else {},
        valid=valid, geometry_revision=geometry_revision,
    )


def test_repeated_trips_report_measured_wait_rates_and_peak_samples() -> None:
    """Two complete, hand-specified trips have waits of two and three seconds."""
    queue = _queue()
    positions = [.12, .26, .40, .65, .86, .12, .26, .40, .52, .65, .86, .92]
    for i, x in enumerate(positions, start=1):
        queue.observe(_frame(i, x))
    data = queue.snapshot()
    summary = data["summary"]
    assert data["status"] == "observed"
    assert summary["arrivals"] == summary["services"] == summary["exits"] == 2
    assert [item["wait_s"] for item in data["events"] if item["kind"] == "wait_observed"] == [2.0, 3.0]
    assert all(item["track_id"] == 7 and item["epoch"] == 1 for item in data["events"])
    assert summary["observed_wait_mean_s"] == 2.5
    assert summary["observed_wait_count"] == 2
    assert summary["estimated_wait_s"] is None
    assert summary["censored_wait_count"] == 0
    assert summary["occupancy"] == summary["estimated_queue_length"] == 0
    assert max(row["occupancy"] for row in data["series"]) == 1
    assert summary["connected_span_s"] == 11
    assert summary["arrival_rate_per_min"] == summary["service_rate_per_min"] == 10.909
    assert summary["throughput_per_min"] == 10.909
    assert summary["growth_per_min"] == 0.0


def test_occlusion_censors_wait_and_later_service_reports_no_wait() -> None:
    """A returning track ID may cross a gate again without proving old continuity."""
    queue = _queue()
    for i, x in enumerate([.14, .28, None, .50, .71, .90], start=1):
        queue.observe(_frame(i, x))
    result = queue.snapshot()
    summary = result["summary"]
    assert summary["arrivals"] == summary["exits"] == summary["services"] == 1
    assert summary["observed_wait_count"] == 0
    assert summary["censored_wait_count"] == 1
    censored = [item for item in result["events"] if item["kind"] == "wait_censored"]
    assert [(x["reason"], x["wait_s"]) for x in censored] == [("track_not_observed", None)]


@pytest.mark.parametrize("break_kind", ["ordinal", "epoch", "geometry", "cadence", "invalid"])
def test_discontinuities_censor_and_do_not_create_gate_hits(break_kind: str) -> None:
    """A boundary invalidates pending waits and removes any spanning crossing."""
    queue = _queue()
    queue.observe(_frame(1, .12))
    queue.observe(_frame(2, .26))
    crossed_if_contiguous = _frame(
        4 if break_kind == "ordinal" else 3, .7, seconds=2.0,
        epoch=2 if break_kind == "epoch" else 1,
        step=2 if break_kind == "cadence" else 1,
        geometry_revision=2 if break_kind == "geometry" else 1,
        valid=break_kind != "invalid",
    )
    sample = queue.observe(crossed_if_contiguous)
    assert sample["gap_before"]
    assert sample["services"] == sample["observed_wait_count"] == 0
    assert sample["censored_wait_count"] == 1
    assert sample["throughput_per_min"] is None
    if break_kind == "invalid":
        assert sample["occupancy"] is None
        assert queue.snapshot()["status"] == "insufficient_data"


def test_finite_gate_boundary_jitter_and_wrong_direction() -> None:
    """Crossings require the configured direction, finite segment and stable sides."""
    beyond_gate = _queue()
    beyond_gate.observe(_frame(1, .12, y=.8))
    sample = beyond_gate.observe(_frame(2, .25, y=.8))
    assert sample["arrivals"] == 0
    assert sample["occupancy"] == 1

    reversed_entry = _queue(entry_direction="reverse")
    reversed_entry.observe(_frame(1, .12))
    assert reversed_entry.observe(_frame(2, .25))["arrivals"] == 0

    jitter = _queue()
    for i, x in enumerate([.12, .199, .201, .199, .201, .25], start=1):
        sample = jitter.observe(_frame(i, x))
        assert sample["arrivals"] == (1 if i == 6 else 0)


def test_exit_terminal_and_finalization_censors_remaining_tracks_once() -> None:
    """Exit is a terminal waiting observation only when a service gate is absent."""
    queue = _queue(service=False)
    for i, x in enumerate([.12, .26, .64, .86, .12, .28], start=1):
        queue.observe(_frame(i, x))
    before = queue.snapshot()["summary"]
    assert before["observed_wait_mean_s"] == 2.0
    assert before["observed_wait_count"] == 1
    assert before["services"] is before["service_rate_per_min"] is None
    assert before["active_wait_count"] == 1
    assert queue.observe(_frame(6, .70)) == {}
    queue.finish()
    first = queue.snapshot()
    queue.finish()
    assert queue.snapshot() == first
    assert first["summary"]["active_wait_count"] == 0
    assert first["summary"]["censored_wait_count"] == 1
    assert first["events"][-1]["reason"] == "session_ended"


def test_same_bracket_gate_order_is_censored() -> None:
    """A single long displacement across multiple gates proves no observed wait."""
    queue = _queue()
    queue.observe(_frame(1, .12))
    sample = queue.observe(_frame(2, .86))
    assert sample["arrivals"] == sample["services"] == sample["exits"] == 1
    assert sample["observed_wait_count"] == 0
    assert sample["censored_wait_count"] == 1
    assert queue.snapshot()["events"][-1]["reason"] == "same_observation_gate_order_unknown"


def test_history_and_identity_load_remain_bounded() -> None:
    """Retention clipping leaves cumulative counters and overload validity explicit."""
    queue = _queue()
    for i in range(1, MAX_SERIES + 50):
        queue.observe(_frame(i, (.12, .26, .64, .86)[(i - 1) % 4]))
    output = queue.snapshot()
    assert len(output["series"]) == MAX_SERIES
    assert len(output["events"]) == MAX_EVENTS
    assert output["limits"]["series_truncated"] and output["limits"]["events_truncated"]
    assert output["summary"]["arrivals"] > 100

    sample = queue.observe(PassageObservation(
        MAX_SERIES + 50, 1, MAX_SERIES + 49, None, 1, 1.5,
        {identity: (.50, .50) for identity in range(MAX_IDENTITIES + 1)}, geometry_revision=1,
    ))
    assert sample["occupancy"] is None and not sample["valid"]
    assert queue.snapshot()["limits"]["observations_rejected_by_identity_limit"] == 1
