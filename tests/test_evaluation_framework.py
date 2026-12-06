"""Unit tests for the M2 evaluation framework."""

import pytest
from training.evaluation_framework import M2Evaluator


def test_evaluator_perfect_predictions() -> None:
    evaluator = M2Evaluator(num_classes=3)
    targets = [0, 0, 1, 1, 2, 2]
    preds = [0, 0, 1, 1, 2, 2]

    metrics = evaluator.evaluate_predictions(targets, preds)
    assert metrics.accuracy == 1.0
    assert metrics.f1_macro == 1.0
    assert metrics.severe_gridlock_recall == 1.0
    assert metrics.total_samples == 6


def test_evaluator_flicker_calculation() -> None:
    evaluator = M2Evaluator(num_classes=3)
    targets = [0, 0, 0, 0, 0]
    # Alternating predictions: 0, 1, 0, 1, 0 has 4 transitions out of 4 pairs -> 100% flicker
    preds = [0, 1, 0, 1, 0]

    metrics = evaluator.evaluate_predictions(targets, preds)
    assert metrics.prediction_flicker_rate == 1.0

    # Stable predictions: 0, 0, 0, 0, 0 -> 0% flicker
    stable_metrics = evaluator.evaluate_predictions(targets, [0, 0, 0, 0, 0])
    assert stable_metrics.prediction_flicker_rate == 0.0


def test_evaluator_multi_sequence_boundary_flicker() -> None:
    """Verify that transitions across distinct sequence boundaries are not counted as flicker."""
    evaluator = M2Evaluator(num_classes=3)
    # 2 samples in seq1 (all 0), 2 samples in seq2 (all 1)
    # Concatenated array has a change at index 1->2 (0 to 1).
    # But within seq1, 0->0 (no change); within seq2, 1->1 (no change).
    targets = [0, 0, 1, 1]
    preds = [0, 0, 1, 1]
    seq_ids = ["seq_safe", "seq_safe", "seq_cong", "seq_cong"]

    metrics = evaluator.evaluate_predictions(targets, preds, sequence_ids=seq_ids)
    assert metrics.prediction_flicker_rate == 0.0

    # Single-element sequence handling
    single_seq_ids = ["s1", "s2", "s3"]
    metrics_single = evaluator.evaluate_predictions([0, 1, 2], [0, 1, 2], sequence_ids=single_seq_ids)
    assert metrics_single.prediction_flicker_rate == 0.0


def test_evaluator_empty_raises() -> None:
    evaluator = M2Evaluator()
    with pytest.raises(ValueError):
        evaluator.evaluate_predictions([], [])
