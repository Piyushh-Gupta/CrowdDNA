"""Milestone M3 — Temperature Scaling Probability Calibration Module.

Implements post-hoc temperature scaling to calibrate confidence probabilities
and reduce Expected Calibration Error (ECE) on multiclass crowd flow prediction:
- Bounded optimization of scalar temperature T > 0 on validation split.
- Leak-free discipline: T is fitted strictly on validation or training holdouts, never on test.
- Computes Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationMetrics:
    """Container for probability calibration evaluation metrics."""

    ece: float
    mce: float
    nll: float
    accuracy: float
    brier_score: float
    temperature: float


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Computes Expected Calibration Error (ECE) across confidence bins.

    Args:
        probs: 2D array of shape (N, C) containing predicted class probabilities.
        y_true: 1D array of shape (N,) containing true integer labels.
        n_bins: Number of confidence bins (default 10).

    Returns:
        Expected Calibration Error in [0.0, 1.0].
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    N = len(y_arr)
    if N == 0:
        return 0.0

    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == y_arr).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        if i == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)

        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    temperature: float = 1.0,
    n_bins: int = 10,
) -> CalibrationMetrics:
    """Computes detailed calibration metrics (ECE, MCE, NLL, Brier score).

    Args:
        probs: 2D array of shape (N, C).
        y_true: 1D array of shape (N,).
        temperature: Active temperature parameter.
        n_bins: Number of confidence bins.

    Returns:
        CalibrationMetrics dataclass.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    N, C = probs_arr.shape
    if N == 0:
        return CalibrationMetrics(0.0, 0.0, 0.0, 0.0, 0.0, temperature)

    eps = 1e-12
    probs_clipped = np.clip(probs_arr, eps, 1.0 - eps)
    # Row normalize
    probs_clipped = probs_clipped / np.sum(probs_clipped, axis=1, keepdims=True)

    # NLL
    row_indices = np.arange(N)
    true_class_probs = probs_clipped[row_indices, y_arr]
    nll = float(-np.mean(np.log(true_class_probs)))

    # Accuracy
    preds = np.argmax(probs_clipped, axis=1)
    acc = float(np.mean(preds == y_arr))

    # Brier Score (multiclass)
    one_hot = np.zeros((N, C), dtype=np.float64)
    one_hot[row_indices, y_arr] = 1.0
    brier = float(np.mean(np.sum((probs_clipped - one_hot) ** 2, axis=1)))

    # ECE and MCE
    confidences = np.max(probs_clipped, axis=1)
    accuracies = (preds == y_arr).astype(np.float64)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        if i == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)

        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            gap = np.abs(avg_confidence_in_bin - accuracy_in_bin)
            ece += gap * prop_in_bin
            mce = max(mce, gap)

    return CalibrationMetrics(
        ece=float(ece),
        mce=float(mce),
        nll=nll,
        accuracy=acc,
        brier_score=brier,
        temperature=temperature,
    )


class TemperatureScaler:
    """Learns a scalar temperature T on validation outputs to optimize ECE."""

    def __init__(self, temperature: float = 1.0) -> None:
        """Initializes the temperature scaler.

        Args:
            temperature: Initial temperature value (default 1.0).
        """
        self.temperature = max(0.01, float(temperature))
        self.is_fitted = False

    def fit(
        self,
        probs: np.ndarray,
        y_true: np.ndarray,
        bounds: tuple[float, float] = (0.05, 10.0),
    ) -> TemperatureScaler:
        """Finds optimal temperature T minimizing negative log likelihood on validation split.

        Args:
            probs: 2D array of shape (N, C) containing uncalibrated predicted probabilities.
            y_true: 1D array of shape (N,) containing true integer class indices.
            bounds: Search bounds for temperature scalar T.

        Returns:
            self (fitted scaler).
        """
        probs_arr = np.asarray(probs, dtype=np.float64)
        y_arr = np.asarray(y_true, dtype=np.int64)

        eps = 1e-12
        probs_clipped = np.clip(probs_arr, eps, 1.0 - eps)
        # Convert probabilities to pseudo-logits
        logits = np.log(probs_clipped)
        logits -= np.max(logits, axis=1, keepdims=True)

        N = len(y_arr)
        row_indices = np.arange(N)

        def nll_objective(temp: float) -> float:
            scaled_logits = logits / max(1e-4, temp)
            scaled_logits -= np.max(scaled_logits, axis=1, keepdims=True)
            exp_logits = np.exp(scaled_logits)
            scaled_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            true_probs = np.clip(scaled_probs[row_indices, y_arr], eps, 1.0)
            return float(-np.mean(np.log(true_probs)))

        res = minimize_scalar(nll_objective, bounds=bounds, method="bounded")
        self.temperature = float(res.x)
        self.is_fitted = True
        logger.info("Fitted temperature scaler: T = %.4f (NLL: %.4f)", self.temperature, res.fun)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Applies learned temperature scaling to input probabilities.

        Args:
            probs: Array of shape (N, C) or (C,).

        Returns:
            Calibrated probabilities of matching shape.
        """
        is_1d = probs.ndim == 1
        arr = np.atleast_2d(np.asarray(probs, dtype=np.float32))

        eps = 1e-12
        arr_clipped = np.clip(arr, eps, 1.0 - eps)
        logits = np.log(arr_clipped) / self.temperature
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        calibrated = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        return calibrated[0] if is_1d else calibrated

    def save(self, path: str | Path) -> None:
        """Saves temperature configuration to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"temperature": self.temperature, "is_fitted": self.is_fitted}, f, indent=2)

    def load(self, path: str | Path) -> None:
        """Loads temperature configuration from JSON."""
        in_path = Path(path)
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.temperature = float(data["temperature"])
        self.is_fitted = bool(data.get("is_fitted", True))
