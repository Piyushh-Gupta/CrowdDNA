"""Milestone M3 — Canonical Abstract Crowd Intelligence Model Interface.

Conforms to docs/m3/contracts/MODEL_INTERFACE.md.
Provides the abstract base class for Tier 1, Tier 2, and Tier 3 candidate models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from crowdflow_dna.schemas import InferenceResult, PredictionStatus

__all__ = ["CrowdIntelligenceModel", "PredictionStatus", "InferenceResult"]


class CrowdIntelligenceModel(ABC):
    """Canonical model interface for CrowdDNA macroscopic crowd flow prediction."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the model architecture (e.g. 'FruinLOSRules', 'RandomForest', 'XGBoost', 'TCN', 'GATv2')."""
        ...

    @property
    @abstractmethod
    def model_tier(self) -> int:
        """Model hierarchy tier: 1 (Rule heuristic), 2 (Feature ML), 3 (Spatiotemporal deep learning)."""
        ...

    @property
    @abstractmethod
    def is_calibrated_required(self) -> bool:
        """Whether this model requires physical metric calibration to produce valid predictions."""
        ...

    @abstractmethod
    def predict(
        self,
        features: np.ndarray,
        is_metric_calibrated: bool = True,
    ) -> InferenceResult:
        """Execute inference on a standardized 12D feature vector or batch tensor.

        Args:
            features: 1D or 2D NumPy array matching the 12D Feature Contract.
            is_metric_calibrated: Whether features represent calibrated physical units.

        Returns:
            InferenceResult with predicted_class, confidence, probabilities, and status.
        """
        ...

    @abstractmethod
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return calibrated 3-class probability distribution [P(Safe), P(Congesting), P(Gridlock)].

        Args:
            features: 1D or 2D NumPy array matching the 12D Feature Contract.

        Returns:
            NumPy array of shape (3,) or (B, 3) with probabilities summing to 1.0.
        """
        ...
