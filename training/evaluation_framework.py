"""Comprehensive evaluation framework for CrowdDNA M2 crowd condition models.

Calculates:
- Classification metrics: Accuracy, Precision, Recall, Macro F1, Per-class F1
- Confusion matrices (raw and normalized)
- Temporal stability: Prediction flicker rate (calculated per independent sequence)
- Safety metrics: Severe Gridlock recall and false-negative rate
"""

from __future__ import annotations

from collections import defaultdict
import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class M2EvaluationMetrics:
    """Strictly typed container for M2 validation metrics."""
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_per_class: list[float]
    precision_per_class: list[float]
    recall_per_class: list[float]
    confusion_matrix: list[list[int]]
    normalized_confusion_matrix: list[list[float]]
    prediction_flicker_rate: float
    severe_gridlock_recall: float
    total_samples: int


class M2Evaluator:
    """Evaluates prediction arrays against ground-truth targets."""

    def __init__(self, num_classes: int = 3) -> None:
        self.num_classes = num_classes

    def evaluate_predictions(
        self,
        targets: Sequence[int],
        predictions: Sequence[int],
        sequence_ids: Sequence[str] | None = None,
    ) -> M2EvaluationMetrics:
        """Computes comprehensive classification and temporal metrics.

        Args:
            targets: True integer labels.
            predictions: Predicted integer labels.
            sequence_ids: Optional sequence group identifiers for per-sequence
                temporal stability evaluation. Prevents false flicker at split boundaries.

        Returns:
            M2EvaluationMetrics dataclass instance.
        """
        y_true = np.array(targets, dtype=np.int64)
        y_pred = np.array(predictions, dtype=np.int64)

        if len(y_true) == 0:
            raise ValueError("Cannot evaluate empty targets.")

        acc = float(accuracy_score(y_true, y_pred))
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=range(self.num_classes), zero_division=0
        )

        cm = confusion_matrix(y_true, y_pred, labels=range(self.num_classes))
        cm_norm = confusion_matrix(
            y_true, y_pred, labels=range(self.num_classes), normalize="true"
        )

        # Temporal flicker rate: fraction of adjacent transitions where label changes within independent sequences
        if sequence_ids is not None:
            total_transitions = 0
            flicker_count = 0
            seq_dict: dict[str, list[int]] = defaultdict(list)
            for s_id, p in zip(sequence_ids, y_pred):
                seq_dict[s_id].append(int(p))

            for seq_preds in seq_dict.values():
                if len(seq_preds) > 1:
                    arr = np.array(seq_preds)
                    diffs = arr[1:] != arr[:-1]
                    flicker_count += int(np.sum(diffs))
                    total_transitions += len(diffs)

            flicker_rate = float(flicker_count / total_transitions) if total_transitions > 0 else 0.0
        else:
            if len(y_pred) > 1:
                diffs = y_pred[1:] != y_pred[:-1]
                flicker_rate = float(np.mean(diffs))
            else:
                flicker_rate = 0.0

        # Severe Gridlock recall (class index 2)
        gridlock_recall = float(r_cls[2]) if self.num_classes > 2 else 0.0

        return M2EvaluationMetrics(
            accuracy=acc,
            precision_macro=float(p_macro),
            recall_macro=float(r_macro),
            f1_macro=float(f1_macro),
            f1_per_class=[float(x) for x in f1_cls],
            precision_per_class=[float(x) for x in p_cls],
            recall_per_class=[float(x) for x in r_cls],
            confusion_matrix=cm.tolist(),
            normalized_confusion_matrix=np.round(cm_norm, 4).tolist(),
            prediction_flicker_rate=flicker_rate,
            severe_gridlock_recall=gridlock_recall,
            total_samples=len(y_true),
        )
