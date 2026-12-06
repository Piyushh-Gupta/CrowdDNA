"""Milestone M3 — XGBoost / Gradient Boosted Trees Crowd Classifier.

Implements Tier 2 Conventional ML model adhering to:
- docs/m3/contracts/MODEL_INTERFACE.md
- docs/m3/contracts/FEATURE_CONTRACT.md
- docs/m3/contracts/PREDICTION_CONTRACT.md

Gracefully uses XGBoost when installed, or falls back to Scikit-Learn's
HistGradientBoostingClassifier / GradientBoostingClassifier if xgboost is not present.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np

from crowdflow_dna.model.base import CrowdIntelligenceModel
from crowdflow_dna.schemas import InferenceResult, PredictionStatus

logger = logging.getLogger(__name__)

CLASS_NAMES: list[str] = ["Safe", "Congesting", "Severe Gridlock"]

try:
    import xgboost as xgb
    _HAS_XGBOOST = True
except ImportError:
    _HAS_XGBOOST = False


@dataclass(frozen=True)
class XGBoostConfig:
    """Hyperparameter configuration for XGBoostCrowdClassifier."""

    n_estimators: int = 50
    max_depth: int = 4
    learning_rate: float = 0.1
    random_state: int = 42
    subsample: float = 0.8
    temperature: float = 1.0


class XGBoostCrowdClassifier(CrowdIntelligenceModel):
    """Tier 2 Gradient Boosted Decision Tree classifier for macroscopic crowd flow states."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        config: XGBoostConfig | None = None,
        version: str = "m3_xgboost_v1",
    ) -> None:
        """Initializes the gradient boosting classifier.

        Args:
            model_path: Optional path to serialized model file.
            config: Model hyperparameter configuration.
            version: Model version identifier string.
        """
        self.config = config or XGBoostConfig()
        self.version = version
        self.temperature = float(self.config.temperature)
        self.model: Any = None
        self._backend_name = "xgboost" if _HAS_XGBOOST else "sklearn_gradient_boosting"

        if model_path is not None:
            self.load(model_path)

    @property
    def model_name(self) -> str:
        """Name of the model architecture."""
        return "XGBoost" if _HAS_XGBOOST else "GradientBoosting"

    @property
    def model_tier(self) -> int:
        """Hierarchy tier: 2 for engineered feature machine learning."""
        return 2

    @property
    def is_calibrated_required(self) -> bool:
        """Requires physical metric calibration for physical density/speed evaluation."""
        return True

    @property
    def is_fitted(self) -> bool:
        """Returns True if the underlying boosting model has been trained or loaded."""
        return self.model is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> XGBoostCrowdClassifier:
        """Trains the gradient boosted tree model.

        Args:
            X: 2D feature matrix of shape (N, 12).
            y: 1D target integer labels of shape (N,) with classes in {0, 1, 2}.

        Returns:
            self (fitted instance).
        """
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)

        if len(X_arr) == 0:
            raise ValueError("Cannot train on empty dataset.")

        if _HAS_XGBOOST:
            self.model = xgb.XGBClassifier(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                random_state=self.config.random_state,
                subsample=self.config.subsample,
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
            )
            self._backend_name = "xgboost"
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model = HistGradientBoostingClassifier(
                max_iter=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                random_state=self.config.random_state,
            )
            self._backend_name = "sklearn_gradient_boosting"

        self.model.fit(X_arr, y_arr)
        logger.info(
            "Fitted %s (%s) on %d samples.",
            self.model_name,
            self._backend_name,
            len(X_arr),
        )
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Returns calibrated 3-class probability distribution [P(Safe), P(Congesting), P(Gridlock)].

        Args:
            features: 1D array of shape (12,) or 2D array of shape (N, 12).

        Returns:
            Probability distribution of shape (3,) or (N, 3).
        """
        feats = np.asarray(features, dtype=np.float32)
        is_1d = feats.ndim == 1
        if is_1d:
            feats = feats.reshape(1, -1)

        # Sanitize any unexpected non-finite values
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        # Handle empty scene (N_pedestrians == 0, count features == 0.0)
        # If all features are zero (or count features index 0 and 1 are 0), assign deterministic Safe
        is_empty_mask = (feats[:, 0] <= 1e-5) & (feats[:, 1] <= 1e-5)

        if not self.is_fitted:
            # Untrained fallback distribution
            probs = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(feats), 1))
            return probs[0] if is_1d else probs

        raw_probs = self.model.predict_proba(feats)

        # Ensure 3 classes even if training set had missing classes
        if raw_probs.shape[1] < 3:
            padded = np.zeros((len(feats), 3), dtype=np.float32)
            padded[:, : raw_probs.shape[1]] = raw_probs
            raw_probs = padded

        # Apply temperature calibration if temperature != 1.0
        if abs(self.temperature - 1.0) > 1e-4 and self.temperature > 0:
            eps = 1e-8
            raw_probs = np.clip(raw_probs, eps, 1.0 - eps)
            logits = np.log(raw_probs) / self.temperature
            # Softmax with numerical stability
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            cal_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        else:
            cal_probs = raw_probs

        # Override empty scenes deterministically
        if np.any(is_empty_mask):
            cal_probs[is_empty_mask] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        return cal_probs[0] if is_1d else cal_probs

    def predict(
        self,
        features: np.ndarray,
        is_metric_calibrated: bool = True,
    ) -> InferenceResult:
        """Executes inference on a standardized 12D feature vector.

        Args:
            features: 1D or 2D NumPy array matching the 12D Feature Contract.
            is_metric_calibrated: Whether features represent calibrated physical units.

        Returns:
            InferenceResult with predicted_class, confidence, probabilities, and status.
        """
        start_time = time.perf_counter()
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim > 1:
            feats = feats[0]

        # Check empty scene
        if (feats[0] <= 1e-5) and (feats[1] <= 1e-5):
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            status = (
                PredictionStatus.AVAILABLE
                if is_metric_calibrated
                else PredictionStatus.CALIBRATION_REQUIRED
            )
            return InferenceResult(
                predicted_class=0,
                probabilities=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                confidence=1.0,
                backend=self._backend_name,
                inference_time_ms=latency_ms,
                model_format="joblib",
                model_version=self.version,
                status=status,
            )

        if not self.is_fitted:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return InferenceResult(
                predicted_class=0,
                probabilities=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                confidence=1.0,
                backend=self._backend_name,
                inference_time_ms=latency_ms,
                model_format="joblib",
                model_version=self.version,
                status=PredictionStatus.MODEL_NOT_TRAINED,
            )

        probs = self.predict_proba(feats)
        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        if not is_metric_calibrated:
            status = PredictionStatus.CALIBRATION_REQUIRED
        else:
            status = PredictionStatus.AVAILABLE

        return InferenceResult(
            predicted_class=pred_class,
            probabilities=probs,
            confidence=confidence,
            backend=self._backend_name,
            inference_time_ms=latency_ms,
            model_format="joblib",
            model_version=self.version,
            status=status,
        )

    def calibrate(self, temperature: float) -> None:
        """Sets the temperature scaling factor for probability calibration."""
        if temperature <= 0.0:
            raise ValueError(f"Temperature must be positive, got {temperature}")
        self.temperature = float(temperature)

    def save(self, path: str | Path) -> None:
        """Serializes the trained model to disk."""
        if not self.is_fitted:
            raise ValueError("Cannot save untrained model.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "version": self.version,
            "backend": self._backend_name,
            "config": self.config,
        }
        joblib.dump(payload, out_path)
        logger.info("Saved %s to %s", self.model_name, out_path)

    def load(self, path: str | Path) -> None:
        """Loads serialized model from disk."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Model file not found: {in_path}")
        payload = joblib.load(in_path)
        if isinstance(payload, dict) and "model" in payload:
            self.model = payload["model"]
            self.temperature = payload.get("temperature", 1.0)
            self.version = payload.get("version", self.version)
            self._backend_name = payload.get("backend", self._backend_name)
        else:
            # Raw model fallback
            self.model = payload
            self.temperature = 1.0
        logger.info("Loaded %s from %s", self.model_name, in_path)
