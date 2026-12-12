"""Tests for the detector-only analysis and stable tile merging."""

import numpy as np
import pytest

from crowdflow_dna.evaluation.perception import GroundTruthRecord, PerceptionEvaluator
from scripts.audit_m97_perception import _detections, _score_crossings
from scripts.capture_m97c_detectors import merge_tiles, tiled_detect
from scripts.score_m97c_detectors import _sample, _same_grid, detection_score


def test_tiles_preserve_source_positions_and_remove_shared_box() -> None:
    """Translate the overlap exactly and suppress one duplicate globally."""
    calls = iter([[(42, 4, 55, 27, .8, 0)], [(2, 4, 15, 27, .9, 0), (30, 3, 70, 15, .6, 0)]])
    result = tiled_detect(np.zeros((32, 100, 3), dtype=np.uint8), lambda _image: next(calls))
    assert result == [(42., 4., 55., 27., .9, 0), (70., 3., 100., 15., .6, 0)]


def test_tile_nms_drops_invalid_and_keeps_stable_ties() -> None:
    """Reject collapsed boxes without reordering source detections of equal score."""
    first = (0., 0., 5., 5., .9, 0)
    second = (12., 10., 20., 22., .9, 0)
    outside = (40., 1., 45., 5., .95, 0)
    assert merge_tiles([first, second, outside], 30, 30) == [first, second]


def test_vector_ap_matches_frozen_scoring_and_stratifies_misses() -> None:
    """Preserve confidence ties, ignore overlaps and duplicate false positives."""
    boxes = [(0, 0, 10, 10, .9, 0), (0, 0, 10, 10, .9, 0),
             (10, 10, 20, 20, .85, 0), (50, 50, 55, 55, .7, 0)]
    gt = [
        GroundTruthRecord(1, 1, (0, 0, 10, 10), visibility=.9),
        GroundTruthRecord(1, 2, (10, 10, 20, 20), ignore=True),
        GroundTruthRecord(1, 3, (21, 21, 30, 30), visibility=.4),
        GroundTruthRecord(4, 1, (0, 0, 10, 10), visibility=.9),
    ]
    cache = {"frames": [{"frame": 1, "detections": boxes}, {"frame": 4, "detections": [boxes[0]]}]}
    expected = PerceptionEvaluator().evaluate_detections(_detections(1, boxes) + _detections(4, [boxes[0]]), gt)
    scored = detection_score(cache, gt)
    assert [scored[key] for key in ("tp", "fp", "fn", "ap50")] == [
        expected.tp, expected.fp, expected.fn, expected.ap50,
    ]
    assert scored["visibility"]["<0.50"]["fn"] == 1
    assert scored["unmatched_predictions"]["ignored"] == 1
    assert scored["unmatched_predictions"]["duplicate"] == 1


@pytest.mark.parametrize("phase,expected", [(0, [91, 94]), (1, [92, 95]), (2, [93, 96])])
def test_source_phases_keep_native_times(phase: int, expected: list[int]) -> None:
    """Keep exact source indices and reject alignment between different phases."""
    cache = dict(sequence="fixture", width=100, height=100, fps=25, step=1,
                 frames=[dict(frame=i, time_s=(i-1)/25) for i in range(91, 97)])
    sampled = _sample(cache, 3, phase)
    assert [row["frame"] for row in sampled["frames"]] == expected
    assert [row["time_s"] for row in sampled["frames"]] == [(i-1)/25 for i in expected]
    assert _same_grid(sampled, _sample(cache, 3, 0)) == (phase == 0)


def test_vertical_crossing_matches_position_along_the_gate() -> None:
    """Compare vertical gate events by their measured footpoint height."""
    capture = {
        "metadata": dict(width=100, height=100, fps=25, sample_rate=3),
        "timeline": [dict(source_frame_index=f, timestamp_s=(f-1)/25, status="OK") for f in (1, 4)],
        "mot_predictions": [dict(frame=f, track_id=1, x=x, y=20, w=10, h=10, conf=.9)
                            for f, x in ((1, 55), (4, 35))],
    }
    labels = {"line": [(0.5, 0.1), (0.5, 0.9)], "position_axis": 1,
              "crossings": [("subject", "A to B", 4, 4, .27, .33)], "ambiguous": []}
    assert _score_crossings(capture, labels)["tp"] == 1
