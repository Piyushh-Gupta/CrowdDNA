"""Regression checks for the analysis-only perception scorer."""

from crowdflow_dna.evaluation.perception import DetectionRecord, GroundTruthRecord
from scripts.audit_m97_perception import _associate, _score_crossings


def test_association_does_not_reuse_shared_detection() -> None:
    """Give a shared detection to at most one reference identity."""
    truths = [
        GroundTruthRecord(1, 1, (0, 0, 10, 10)),
        GroundTruthRecord(1, 2, (2, 0, 12, 10)),
    ]
    box = DetectionRecord(1, (2, 0, 12, 10), .9)

    matched, overlaps = _associate(truths, [box], .30)

    assert overlaps[:, 0].min() >= .30
    assert matched == {2: box}


def test_manual_crossing_cannot_cover_two_labels() -> None:
    """Score a predicted crossing once even when annotation windows overlap."""
    payload = {
        "metadata": {"width": 100, "height": 100, "fps": 25, "sample_rate": 3},
        "timeline": [
            {"source_frame_index": frame, "timestamp_s": (frame - 1) / 25, "status": "OK"}
            for frame in (1, 4)
        ],
        "mot_predictions": [
            {"frame": frame, "track_id": 1, "x": x, "y": 40, "w": 10, "h": 10, "conf": .9}
            for frame, x in ((1, 55), (4, 35))
        ],
    }
    labels = {
        "line": [(0.5, 0.1), (0.5, 0.9)],
        "crossings": [("first", "A to B", 4, 7, 0, 1), ("second", "A to B", 1, 4, 0, 1)],
        "ambiguous": [],
    }

    scored = _score_crossings(payload, labels)

    assert (scored["tp"], scored["fp"], scored["fn"]) == (1, 0, 1)
