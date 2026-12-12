"""Safety and attribution checks for the trajectory experiment harness."""

from types import SimpleNamespace

import numpy as np
import pytest

from crowdflow_dna.schemas import TrackItem
from scripts.audit_m97_perception import _score_crossings
from scripts.benchmark_m97b_tracker import replay
from scripts.m97d_trajectory_arms import MeasuredBoTSORT, Observation, make_arm, unique_reconnections
from scripts.score_m97d_trajectory import dwell_score


def test_bounded_links_require_two_measured_endpoints_and_unique_successor() -> None:
    """Reject stale coordinates and competing observations while retaining a measured match."""
    box = (10., 20., 25., 55.)
    end = Observation(2, box, box)
    assert unique_reconnections({4: end}, {7: box}, {7}, 5) == [(4, 7)]
    assert unique_reconnections({4: end}, {7: box}, {7}, 6) == []
    assert unique_reconnections({4: Observation(2, box, None)}, {7: box}, {7}, 3) == []
    assert unique_reconnections({4: end}, {7: box, 8: box}, {7}, 3) == []
    assert unique_reconnections({4: end, 5: end}, {7: box}, {7}, 3) == []


def test_confirmation_changes_only_the_third_solver_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the main and second pass use their original thresholds."""
    tracker = make_arm("confirm_078", 25., 3)
    from ultralytics.trackers.utils import matching

    before = matching.linear_assignment
    calls = []

    def measured(cost: np.ndarray, thresh: float) -> object:
        calls.append(thresh)
        return before(cost, thresh)

    monkeypatch.setattr(matching, "linear_assignment", measured)
    tracker.update([(30., 35., 50., 55., .95, 0)])
    assert calls == [.88, .50, .78]


@pytest.mark.parametrize("arm", ["confirm_078", "measured_motion", "bounded_reconnect"])
def test_unknown_frame_breaks_track_and_crossing_continuity(arm: str) -> None:
    """Reset identity at invalid input and leave the unobserved interval empty."""
    cache = dict(width=100, height=100, fps=25, step=3, frames=[
        dict(frame=1, time_s=0., detections=[[52, 35, 72, 55, .95, 0]]),
        dict(frame=4, time_s=.12, detections=None),
        dict(frame=7, time_s=.24, detections=[[28, 35, 48, 55, .95, 0]]),
    ])
    payload, _, _ = replay(cache, arm, factory=make_arm)
    gate = {"line": [(0.5, 0.1), (0.5, 0.9)], "crossings": [], "ambiguous": []}
    assert _score_crossings(payload, gate)["predictions"] == []
    assert [row["frame"] for row in payload["mot_predictions"]] == [1, 7]
    assert len({row["track_id"] for row in payload["mot_predictions"]}) == 2


def test_identity_reappearing_after_gap_does_not_credit_dwell_or_crossing() -> None:
    """Keep elapsed time unknown and emit zero crossings even if identity continuity is restored."""
    timeline = [dict(source_frame_index=f, timestamp_s=(f-1)/25, status="OK") for f in (1, 4, 7, 10)]
    boxes = [dict(frame=f, track_id=8, x=x, y=25, w=10, h=20, conf=.95)
             for f, x in ((1, 55), (7, 35), (10, 34))]
    payload = dict(metadata=dict(width=100, height=100, fps=25, sample_rate=3),
                   timeline=timeline, mot_predictions=boxes)
    gate = {"line": [(0.5, 0.1), (0.5, 0.9)], "crossings": [], "ambiguous": []}
    assert _score_crossings(payload, gate)["predictions"] == []
    result = dwell_score(payload, (.15, .15, .8, .8), [("known visible reference", 1, 10, .6, .45)], .03)
    assert result["rows"][0]["measured_s"] == pytest.approx(.12)
    assert result["mae_s"] == pytest.approx(.24)


def test_identity_transfer_keeps_the_actual_emitted_box() -> None:
    """Transfer a matched identity without emitting a projected or duplicate point."""
    tracker = MeasuredBoTSORT("bounded_reconnect", 25., 3)
    original = (10., 20., 25., 55.)
    received = (11., 20., 26., 55.)
    tracker.evidence[4] = Observation(2, original, original)
    tracker.aliases[4] = 1
    tracker.identities = 1
    tracker._tracker.frame_id = 5
    tracker._tracker.tracked_stracks = [SimpleNamespace(track_id=7, start_frame=4)]
    track = TrackItem(7, received, (18.5, 37.5), (0., 0.))

    output = tracker._reconnect([track], {7: received})

    assert [(row.track_id, row.bbox) for row in output] == [(1, received)]
    assert tracker.aliases == {7: 1}
    assert tracker.actions == {"gap_links": 1}


def test_missing_dwell_anchor_is_counted_even_without_measurements() -> None:
    """Keep incomplete intervals in the scored denominator."""
    payload = dict(metadata=dict(width=100, height=100, fps=25, sample_rate=3), timeline=[], mot_predictions=[])
    result = dwell_score(payload, (.15, .15, .8, .8), [("subject", 1, 4, .6, .45)], .03)
    assert (result["intervals"], result["missing_start"], result["mae_s"]) == (1, 1, .12)
