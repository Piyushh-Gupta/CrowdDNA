"""Statistical metrics for inter-annotator agreement and consensus analysis.

Implements Cohen's kappa (pairwise), Fleiss' kappa (multi-rater), percentage agreement,
and borderline consensus detection for the Milestone M3 annotation audit.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np


def calculate_percentage_agreement(
    labels_a: Sequence[int],
    labels_b: Sequence[int],
) -> float:
    """Calculate raw observed percentage agreement between two raters.

    Args:
        labels_a: Class labels from rater A.
        labels_b: Class labels from rater B.

    Returns:
        Observed agreement ratio in range [0.0, 1.0].

    Raises:
        ValueError: If input sequences are empty or have unequal lengths.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError(
            f"Label sequence lengths do not match: {len(labels_a)} vs {len(labels_b)}"
        )
    if len(labels_a) == 0:
        raise ValueError("Cannot calculate agreement on empty sequences.")

    matches = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    return float(matches / len(labels_a))


def calculate_cohens_kappa(
    labels_a: Sequence[int],
    labels_b: Sequence[int],
    num_classes: Optional[int] = None,
) -> float:
    """Calculate Cohen's kappa coefficient (pairwise inter-rater agreement).

    Formula:
        kappa = (p_o - p_e) / (1 - p_e)

    where p_o is observed agreement and p_e is chance agreement.

    Args:
        labels_a: Sequence of class labels assigned by rater A.
        labels_b: Sequence of class labels assigned by rater B.
        num_classes: Optional total number of classes. If None, inferred from data.

    Returns:
        Cohen's kappa score in [-1.0, 1.0].

    Raises:
        ValueError: If sequences are empty or lengths differ.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError(
            f"Label sequences must have identical lengths: {len(labels_a)} vs {len(labels_b)}"
        )
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences.")

    # Determine unique categories
    all_labels = set(labels_a) | set(labels_b)
    if num_classes is not None:
        categories = sorted(set(range(num_classes)) | all_labels)
    else:
        categories = sorted(all_labels)

    # Observed agreement
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    # Chance agreement
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    p_e = sum((counts_a[cat] / n) * (counts_b[cat] / n) for cat in categories)

    # Handle boundary conditions
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0

    kappa = (p_o - p_e) / (1.0 - p_e)
    return float(max(-1.0, min(1.0, kappa)))


def calculate_fleiss_kappa(
    ratings: Union[Sequence[Sequence[int]], np.ndarray],
    num_classes: Optional[int] = None,
    input_is_category_counts: bool = False,
) -> float:
    """Calculate Fleiss' kappa coefficient for multi-rater consensus (3+ raters).

    Supports two input representations:
    1. Ratings matrix of shape (N, m): each row i contains the category assigned by rater j.
    2. Count matrix of shape (N, K): each row i contains counts of raters selecting class k.

    Args:
        ratings: Matrix of rater assignments (N subjects x m raters) or category counts (N x K).
        num_classes: Optional number of discrete classes.
        input_is_category_counts: True if ratings is already an (N, K) count matrix.

    Returns:
        Fleiss' kappa score in [-1.0, 1.0].

    Raises:
        ValueError: If matrix has fewer than 1 subject or fewer than 2 raters per subject.
    """
    arr = np.asarray(ratings)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("Ratings matrix must be non-empty 2D array.")

    n_subjects = arr.shape[0]

    if input_is_category_counts:
        counts = arr.astype(np.float64)
        n_raters_per_subject = counts.sum(axis=1)
        if not np.all(n_raters_per_subject == n_raters_per_subject[0]):
            raise ValueError("Fleiss' kappa requires constant number of raters per subject.")
        n_raters = int(n_raters_per_subject[0])
    else:
        n_raters = arr.shape[1]
        if n_raters < 2:
            raise ValueError(f"Fleiss' kappa requires >= 2 raters, found {n_raters}.")

        # Convert (N, m) ratings matrix to (N, K) count matrix
        if num_classes is not None:
            k = max(num_classes, int(arr.max()) + 1)
        else:
            k = int(arr.max()) + 1

        counts = np.zeros((n_subjects, k), dtype=np.float64)
        for i in range(n_subjects):
            for rater_idx in range(n_raters):
                cat = int(arr[i, rater_idx])
                counts[i, cat] += 1.0

    if n_raters < 2:
        raise ValueError(f"Fleiss' kappa requires at least 2 raters per subject, got {n_raters}.")

    # p_j: overall proportion of assignments to category j
    p_j = counts.sum(axis=0) / (n_subjects * n_raters)

    # P_i: extent of agreement among raters for subject i
    sum_n_sq = (counts**2).sum(axis=1)
    p_i = (sum_n_sq - n_raters) / (n_raters * (n_raters - 1))

    # Mean observed agreement
    p_bar = float(np.mean(p_i))

    # Mean chance agreement
    p_bar_e = float(np.sum(p_j**2))

    # Boundary conditions
    if abs(1.0 - p_bar_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0

    kappa = (p_bar - p_bar_e) / (1.0 - p_bar_e)
    return float(max(-1.0, min(1.0, kappa)))


def detect_borderline_consensus(
    annotations_by_item: Union[Dict[str, Sequence[int]], List[Sequence[int]]],
    consensus_threshold: float = 0.60,
) -> List[Dict[str, Any]]:
    """Identify items/windows with ambiguous consensus or tie votes between raters.

    Args:
        annotations_by_item: Mapping of item_id -> sequence of rater class decisions,
            or list of class decisions per item.
        consensus_threshold: Minimum majority proportion required to avoid borderline flag.

    Returns:
        List of dictionaries describing items with borderline or contested consensus.
    """
    borderline_items: List[Dict[str, Any]] = []

    if isinstance(annotations_by_item, dict):
        items_iter = annotations_by_item.items()
    else:
        items_iter = [(f"item_{idx}", labels) for idx, labels in enumerate(annotations_by_item)]

    for item_id, labels in items_iter:
        if not labels:
            continue

        counts = Counter(labels)
        total = len(labels)
        sorted_counts = counts.most_common()

        top_class, top_count = sorted_counts[0]
        top_ratio = top_count / total

        # Check for tie between top 2 classes
        is_tie = len(sorted_counts) > 1 and sorted_counts[0][1] == sorted_counts[1][1]

        if top_ratio < consensus_threshold or is_tie:
            borderline_items.append(
                {
                    "item_id": item_id,
                    "class_counts": dict(counts),
                    "top_class": top_class,
                    "agreement_ratio": round(top_ratio, 4),
                    "is_tie": is_tie,
                    "num_raters": total,
                }
            )

    return borderline_items
