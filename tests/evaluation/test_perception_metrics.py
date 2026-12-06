"""Unit tests for standardized perception and multi-object tracking metrics."""

import numpy as np
import pytest

from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluator,
    compute_box_iou,
    compute_iou_matrix,
)


def test_box_iou_geometry():
    """Verify compute_box_iou and vectorized compute_iou_matrix across corner cases."""
    # Disjoint boxes
    box_a = [0.0, 0.0, 10.0, 10.0]
    box_b = [20.0, 20.0, 30.0, 30.0]
    assert compute_box_iou(box_a, box_b) == 0.0

    # Identical boxes
    assert compute_box_iou(box_a, box_a) == 1.0

    # 50% overlap box: area_a=100, area_c=100, inter=(10-5)*10 = 50, union = 150 => 50/150 = 1/3
    box_c = [5.0, 0.0, 15.0, 10.0]
    assert pytest.approx(compute_box_iou(box_a, box_c), rel=1e-3) == 1.0 / 3.0

    # Vectorized compute_iou_matrix
    arr_a = np.array([box_a, box_b])
    arr_b = np.array([box_a, box_c])
    mat = compute_iou_matrix(arr_a, arr_b)
    assert mat.shape == (2, 2)
    assert mat[0, 0] == 1.0
    assert pytest.approx(mat[0, 1], rel=1e-3) == 1.0 / 3.0
    assert mat[1, 0] == 0.0
    assert mat[1, 1] == 0.0

    # Empty matrix
    empty_mat = compute_iou_matrix(np.zeros((0, 4)), np.zeros((3, 4)))
    assert empty_mat.shape == (0, 3)


def test_detection_evaluation_perfect():
    """Evaluator should yield 1.0 precision, recall, and AP for exact matches."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    gt = [
        GroundTruthRecord(frame_index=1, track_id=1, bbox=(10.0, 10.0, 50.0, 100.0)),
        GroundTruthRecord(frame_index=1, track_id=2, bbox=(100.0, 10.0, 150.0, 100.0)),
        GroundTruthRecord(frame_index=2, track_id=1, bbox=(12.0, 10.0, 52.0, 100.0)),
    ]

    preds = [
        DetectionRecord(frame_index=1, bbox=(10.0, 10.0, 50.0, 100.0), confidence=0.95),
        DetectionRecord(frame_index=1, bbox=(100.0, 10.0, 150.0, 100.0), confidence=0.88),
        DetectionRecord(frame_index=2, bbox=(12.0, 10.0, 52.0, 100.0), confidence=0.92),
    ]

    metrics = evaluator.evaluate_detections(preds, gt)
    assert metrics.tp == 3
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
    assert metrics.ap50 == 1.0


def test_detection_evaluation_false_positives_and_negatives():
    """Verify precision/recall penalization on missed GT and hallucinations."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    gt = [
        GroundTruthRecord(frame_index=1, track_id=1, bbox=(10.0, 10.0, 50.0, 100.0)),
        GroundTruthRecord(frame_index=1, track_id=2, bbox=(100.0, 10.0, 150.0, 100.0)),  # Missed
    ]

    preds = [
        DetectionRecord(frame_index=1, bbox=(10.0, 10.0, 50.0, 100.0), confidence=0.90),  # TP
        DetectionRecord(frame_index=1, bbox=(300.0, 300.0, 350.0, 400.0), confidence=0.70),  # FP
    ]

    metrics = evaluator.evaluate_detections(preds, gt)
    assert metrics.tp == 1
    assert metrics.fp == 1
    assert metrics.fn == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5


def test_detection_evaluation_duplicate_suppression():
    """Two detections matching the same ground-truth box must yield 1 TP and 1 FP."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    gt = [
        GroundTruthRecord(frame_index=1, track_id=1, bbox=(10.0, 10.0, 50.0, 100.0)),
    ]

    preds = [
        DetectionRecord(frame_index=1, bbox=(10.0, 10.0, 50.0, 100.0), confidence=0.95),  # TP
        DetectionRecord(frame_index=1, bbox=(11.0, 10.0, 51.0, 100.0), confidence=0.80),  # FP (duplicate)
    ]

    metrics = evaluator.evaluate_detections(preds, gt)
    assert metrics.tp == 1
    assert metrics.fp == 1
    assert metrics.fn == 0
    assert metrics.precision == 0.5
    assert metrics.recall == 1.0


def test_tracking_evaluation_perfect():
    """Perfect tracker yields MOTA=1.0, IDF1=1.0, HOTA=1.0, IDSW=0."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    # 2 trajectories over 5 frames
    gt = []
    preds = []
    for f in range(1, 6):
        # Pedestrian 1 moves right
        box1 = (10.0 + f * 2.0, 20.0, 40.0 + f * 2.0, 80.0)
        gt.append(GroundTruthRecord(frame_index=f, track_id=1, bbox=box1))
        preds.append(DetectionRecord(frame_index=f, track_id=1, bbox=box1, confidence=0.9))

        # Pedestrian 2 moves down
        box2 = (100.0, 30.0 + f * 2.0, 130.0, 90.0 + f * 2.0)
        gt.append(GroundTruthRecord(frame_index=f, track_id=2, bbox=box2))
        preds.append(DetectionRecord(frame_index=f, track_id=2, bbox=box2, confidence=0.9))

    metrics = evaluator.evaluate_tracking(preds, gt)
    assert metrics.mota == 1.0
    assert metrics.motp == 1.0
    assert metrics.idf1 == 1.0
    assert metrics.hota == 1.0
    assert metrics.id_switches == 0
    assert metrics.mostly_tracked == 2
    assert metrics.mostly_lost == 0
    assert metrics.total_gt_tracks == 2


def test_tracking_evaluation_id_switch():
    """Tracker swapping IDs at frame 3 must increment id_switches and penalize MOTA/IDF1."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    gt = []
    preds = []
    for f in range(1, 6):
        box1 = (10.0 + f * 2.0, 20.0, 40.0 + f * 2.0, 80.0)
        gt.append(GroundTruthRecord(frame_index=f, track_id=1, bbox=box1))

        # Predictions switch track_id from 101 to 102 at frame 3
        assigned_id = 101 if f < 3 else 102
        preds.append(DetectionRecord(frame_index=f, track_id=assigned_id, bbox=box1, confidence=0.9))

    metrics = evaluator.evaluate_tracking(preds, gt)
    # 5 frames, 1 ID switch at frame 3
    assert metrics.id_switches == 1
    # MOTA = 1 - (FN + FP + IDSW)/GT = 1 - (0 + 0 + 1)/5 = 0.80
    assert metrics.mota == 0.80
    # IDF1 < 1.0 due to track split
    assert metrics.idf1 < 1.0
    assert metrics.mostly_tracked == 1


def test_tracking_evaluation_ignore_region():
    """Predictions matching ignore GT boxes must not be penalized as false positives."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    gt = [
        # Valid pedestrian
        GroundTruthRecord(frame_index=1, track_id=1, bbox=(10.0, 10.0, 50.0, 100.0), ignore=False),
        # Distractor / reflection marked as ignore
        GroundTruthRecord(frame_index=1, track_id=-1, bbox=(200.0, 200.0, 250.0, 300.0), ignore=True),
    ]

    preds = [
        # Match valid GT
        DetectionRecord(frame_index=1, track_id=10, bbox=(10.0, 10.0, 50.0, 100.0), confidence=0.9),
        # Match ignore GT
        DetectionRecord(frame_index=1, track_id=20, bbox=(200.0, 200.0, 250.0, 300.0), confidence=0.85),
    ]

    metrics = evaluator.evaluate_tracking(preds, gt)
    # The ignore match must not count as FP
    assert metrics.mota == 1.0
    assert metrics.total_gt_boxes == 1
    assert metrics.total_pred_boxes == 1
    assert metrics.id_switches == 0


def test_evaluate_detections_prioritizes_valid_gt_over_ignore_region():
    """Ignore GT box with higher IoU must never steal a match from an unmatched valid GT box."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    # Valid pedestrian at (10, 10, 90, 190) -> height 180, width 80
    # Overlapping occluded ignore box at (15, 10, 95, 190)
    gt = [
        GroundTruthRecord(frame_index=1, track_id=1, bbox=(10.0, 10.0, 90.0, 190.0), ignore=False),
        GroundTruthRecord(frame_index=1, track_id=2, bbox=(16.0, 10.0, 96.0, 190.0), ignore=True),
    ]
    # Detection closer to ignore box (IoU > 0.85) yet still IoU > 0.80 with valid box
    preds = [
        DetectionRecord(frame_index=1, bbox=(15.0, 10.0, 95.0, 190.0), confidence=0.95),
    ]

    metrics = evaluator.evaluate_detections(preds, gt)
    assert metrics.tp == 1
    assert metrics.fp == 0
    assert metrics.fn == 0


def test_evaluate_tracking_fragmentations_isolated_per_gt_track():
    """Missed GT track later in dictionary must never decrement previous track's fragmentations."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    gt = []
    preds = []
    # GT track 1 appears frames 1..5, matched on 1,2 and 4,5 (missed frame 3 => 1 fragmentation)
    for f in range(1, 6):
        box1 = (10.0, 10.0, 50.0, 100.0)
        gt.append(GroundTruthRecord(frame_index=f, track_id=1, bbox=box1))
        if f != 3:
            preds.append(DetectionRecord(frame_index=f, track_id=101, bbox=box1, confidence=0.9))

        # GT track 2 is completely missed on every frame (0 matches => 0 fragmentations)
        box2 = (300.0, 300.0, 340.0, 390.0)
        gt.append(GroundTruthRecord(frame_index=f, track_id=2, bbox=box2))

    metrics = evaluator.evaluate_tracking(preds, gt)
    assert metrics.fragmentations == 1
