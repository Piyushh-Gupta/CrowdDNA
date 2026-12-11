"""Continuity checks for the experiment-only tracker replay."""

import numpy as np
import pytest

from scripts.audit_m97_perception import _score_crossings
from scripts.benchmark_m97b_tracker import make_tracker, replay


@pytest.mark.parametrize("candidate", ["frozen", "two_stage", "bot_match_092"])
def test_invalid_frame_cannot_bridge_a_crossing(candidate: str) -> None:
    """Record the error and start a fresh identity on the far side of the line."""
    cache = dict(width=100, height=100, fps=25, step=3, frames=[
        dict(frame=1, time_s=0., detections=[[50, 35, 70, 50, .95, 0]]),
        dict(frame=4, time_s=.12, detections=None),
        dict(frame=7, time_s=.24, detections=[[30, 35, 50, 50, .95, 0]]),
    ])

    output, _, _ = replay(cache, candidate)
    labels = {"line": [(0.5, 0.1), (0.5, 0.9)], "crossings": [], "ambiguous": []}
    scored = _score_crossings(output, labels)

    assert scored["predictions"] == []
    assert len({row["track_id"] for row in output["mot_predictions"]}) == 2
    assert [row["frame"] for row in output["mot_predictions"]] == [1, 7]
    assert output["timeline"][1]["density_assisted_count"] is None


@pytest.mark.parametrize("candidate", ["frozen", "two_stage"])
def test_recovery_retains_id_without_emitting_a_missing_position(candidate: str) -> None:
    """Recover with measured evidence and leave the intervening frame empty."""
    box = [30, 35, 50, 50, .95, 0]
    cache = dict(width=100, height=100, fps=25, step=3, frames=[
        dict(frame=1, time_s=0., detections=[box]),
        dict(frame=4, time_s=.12, detections=[]),
        dict(frame=7, time_s=.24, detections=[box]),
    ])
    output, _, trace = replay(cache, candidate, trace=True)

    assert [row["frame"] for row in output["mot_predictions"]] == [1, 7]
    assert output["timeline"][1]["density_assisted_count"] == 0
    assert output["mot_predictions"][0]["track_id"] == output["mot_predictions"][1]["track_id"]
    assert trace[1]["newly_lost"] == [1]
    assert trace[2]["recovered"] == [1]


def test_match_threshold_experiment_changes_only_one_option() -> None:
    """Keep birth, timing, score fusion and retention settings constant."""
    frozen = make_tracker("frozen", 25, 3)
    candidate = make_tracker("bot_match_092", 25, 3)

    assert vars(frozen._args) | {"match_thresh": .92} == vars(candidate._args)
    assert candidate.frame_rate == frozen.frame_rate == 8


def test_fusion_flag_and_direct_iou_are_different_experiments() -> None:
    """Check that the actual association matrix changes only in the direct-IoU arm."""
    costs = []
    for candidate in ("frozen", "bot_fusion", "bot_unfused_iou"):
        inner = make_tracker(candidate, 25, 3)._tracker
        detections = inner.init_track(np.asarray([[10, 10, 20, 20, 0]]), np.asarray([.2]), np.asarray([0]))
        costs.append(inner.get_dists(detections, detections)[0, 0])

    assert costs == pytest.approx([.8, .8, 0.])
