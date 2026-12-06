"""Conventional machine learning baseline classifier for macroscopic crowd conditions.

Uses an ensemble of decision trees (Random Forest) trained on the 12 macroscopic
crowd features (density, kinematics, temporal derivatives).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from crowdflow_dna.features.feature_extractor import MacroCrowdFeatures
from crowdflow_dna.model.baseline_rules import (
    CLASS_NAMES,
    BaselinePrediction,
    FruinBaselineClassifier,
)
from crowdflow_dna.schemas import PredictionScope, PredictionStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MLModelConfig:
    """Configuration for ConventionalCrowdClassifier."""
    n_estimators: int = 50
    max_depth: int = 6
    random_state: int = 42
    class_weight: str = "balanced"


class ConventionalCrowdClassifier:
    """Supervised conventional ML baseline with rule fallback capability."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: MLModelConfig | None = None,
    ) -> None:
        self.config = config or MLModelConfig()
        self.model: Any = None
        self._fallback = FruinBaselineClassifier()
        self.model_path = Path(model_path) if model_path else None

        if self.model_path and self.model_path.is_file():
            self.load(self.model_path)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Trains the Random Forest model on feature matrix X and targets y.

        Args:
            X: 2D array of shape (N, 12) containing summary features.
            y: 1D array of shape (N,) containing integer labels (0, 1, 2).
        """
        from sklearn.ensemble import RandomForestClassifier

        self.model = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            random_state=self.config.random_state,
            class_weight=self.config.class_weight,
        )
        self.model.fit(X, y)
        logger.info("Trained ConventionalCrowdClassifier on %d samples.", len(X))

    def predict_features(
        self,
        features: MacroCrowdFeatures,
        is_metric_calibrated: bool = True,
    ) -> BaselinePrediction:
        """Predicts crowd regime from macroscopic features.

        Falls back to FruinBaselineClassifier if model is not fitted.
        """
        # If model is not loaded or scene is uncalibrated, delegate to rule baseline
        if self.model is None or not is_metric_calibrated:
            return self._fallback.classify_features(
                features, is_metric_calibrated=is_metric_calibrated
            )

        feat_vec = features.to_array().reshape(1, -1)
        probs = self.model.predict_proba(feat_vec)[0]
        
        # Ensure all 3 classes are present in probabilities
        if len(probs) < 3:
            padded = np.zeros(3, dtype=np.float32)
            padded[: len(probs)] = probs
            probs = padded

        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])
        label = CLASS_NAMES[pred_class]

        reasons = [
            f"Random Forest prediction ({label}): confidence {confidence:.2f}",
            f"Density: {features.estimated_density_m2:.2f} ped/m^2, Speed: {features.mean_speed:.2f} m/s",
        ]

        return BaselinePrediction(
            predicted_class=pred_class,
            label=label,
            confidence=confidence,
            probabilities=probs,
            status=PredictionStatus.AVAILABLE,
            scope=PredictionScope.SCENE,
            reasons=reasons,
            estimated_density=features.estimated_density_m2 if is_metric_calibrated else None,
            mean_speed=features.mean_speed if is_metric_calibrated else None,
        )

    def save(self, path: str | Path) -> None:
        """Saves trained model to disk."""
        if self.model is None:
            raise ValueError("Cannot save untrained model.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, out_path)
        logger.info("Saved ConventionalCrowdClassifier to %s", out_path)

    def load(self, path: str | Path) -> None:
        """Loads trained model from disk."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {p}")
        self.model = joblib.load(p)
        self.model_path = p
        logger.info("Loaded ConventionalCrowdClassifier from %s", p)
