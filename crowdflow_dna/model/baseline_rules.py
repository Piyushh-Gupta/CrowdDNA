"""Interpretable Fruin Level of Service (LOS) crowd baseline classifier.

Implements a physics-grounded, zero-training rule baseline evaluating:
- Metric density (pedestrians per square meter)
- Mean flow velocity (meters per second)
- Velocity direction alignment (polarization order parameter)

Maps crowd state into three standardized regimes:
- Safe (LOS A–C): Free flow, unconstrained speed, low density (< 0.7 ped/m^2).
- Congesting (LOS D–E): Impeded flow, moderate density (0.7 - 2.0 ped/m^2), reduced speed.
- Severe Gridlock (LOS F): Flow breakdown, high density (>= 2.0 ped/m^2), stop-and-go.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from crowdflow_dna.features.feature_extractor import MacroCrowdFeatures
from crowdflow_dna.schemas import PredictionScope, PredictionStatus

logger = logging.getLogger(__name__)

CLASS_NAMES: list[str] = ["Safe", "Congesting", "Severe Gridlock"]


@dataclass(frozen=True)
class FruinConfig:
    """Threshold configuration for Fruin Level of Service classification."""
    density_congesting: float = 0.7       # ped/m^2 (boundary for LOS D)
    density_gridlock: float = 2.0         # ped/m^2 (boundary for LOS F)
    speed_congesting: float = 1.0         # m/s (below this walking is impeded)
    speed_gridlock: float = 0.35          # m/s (near stationary / shuffle)
    min_order_parameter: float = 0.4      # below this flow is highly turbulent
    temporal_smoothing_window: int = 3    # rolling frames for hysteresis filter


@dataclass(frozen=True)
class BaselinePrediction:
    """Structured output from FruinBaselineClassifier."""
    predicted_class: int
    label: str
    confidence: float
    probabilities: np.ndarray
    status: PredictionStatus
    scope: PredictionScope = PredictionScope.SCENE
    reasons: list[str] = field(default_factory=list)
    estimated_density: float | None = None
    mean_speed: float | None = None


class FruinBaselineClassifier:
    """Zero-training interpretable crowd flow classifier."""

    def __init__(self, config: FruinConfig | None = None) -> None:
        self.config = config or FruinConfig()
        self._history: list[int] = []

    def classify_features(
        self,
        features: MacroCrowdFeatures,
        is_metric_calibrated: bool = True,
    ) -> BaselinePrediction:
        """Classifies a 12-dimensional macroscopic feature vector.

        Args:
            features: MacroCrowdFeatures object from window.
            is_metric_calibrated: Whether density and speed are physical metric units.

        Returns:
            BaselinePrediction with label, probabilities, confidence, and reasons.
        """
        reasons: list[str] = []

        # Check for empty crowd
        if features.mean_pedestrian_count <= 0.05:
            self._record_history(0)
            return BaselinePrediction(
                predicted_class=0,
                label="Safe",
                confidence=1.0,
                probabilities=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                status=PredictionStatus.AVAILABLE if is_metric_calibrated else PredictionStatus.CALIBRATION_REQUIRED,
                reasons=["Scene empty: 0 pedestrians detected."],
                estimated_density=0.0 if is_metric_calibrated else None,
                mean_speed=0.0 if is_metric_calibrated else None,
            )

        density = features.estimated_density_m2
        speed = features.mean_speed
        order_param = features.flow_order_parameter

        # Evaluate rules
        # Severe Gridlock check
        gridlock_triggers: list[str] = []
        if is_metric_calibrated:
            # Fruin LOS F requires elevated crowd packing AND severely impeded or arrested flow.
            # Low walking speed at low density (< 0.7 ped/m^2) reflects voluntary pausing/standing,
            # NOT physical congestion or flow breakdown.
            if density >= self.config.density_gridlock:
                gridlock_triggers.append(
                    f"Breakdown density ({density:.2f} ped/m^2 >= {self.config.density_gridlock:.1f})"
                )
            elif (
                density >= self.config.density_congesting
                and speed < self.config.speed_gridlock
                and features.mean_pedestrian_count >= 2.0
            ):
                gridlock_triggers.append(
                    f"Stop-and-go breakdown: low speed ({speed:.2f} m/s < {self.config.speed_gridlock:.2f}) "
                    f"at elevated density ({density:.2f} ped/m^2 >= {self.config.density_congesting:.1f})"
                )
        else:
            # Uncalibrated proxy check: requires large crowd count AND near-zero flow proxy
            if features.mean_pedestrian_count >= 30.0 and speed < self.config.speed_gridlock:
                gridlock_triggers.append(
                    f"High pedestrian count ({features.mean_pedestrian_count:.0f}) with near-zero flow"
                )

        congesting_triggers: list[str] = []
        if is_metric_calibrated:
            if not gridlock_triggers:
                if self.config.density_congesting <= density < self.config.density_gridlock:
                    congesting_triggers.append(f"Moderate density ({density:.2f} ped/m^2 in LOS D-E range)")
                if self.config.speed_gridlock <= speed < self.config.speed_congesting and features.mean_pedestrian_count >= 2.0:
                    congesting_triggers.append(f"Impeded flow speed ({speed:.2f} m/s in LOS D-E range)")
                if order_param < self.config.min_order_parameter and features.mean_pedestrian_count >= 4.0:
                    congesting_triggers.append(f"Turbulent flow alignment (order parameter {order_param:.2f} < {self.config.min_order_parameter:.2f})")
        else:
            if 10.0 <= features.mean_pedestrian_count < 30.0:
                congesting_triggers.append(f"Moderate pedestrian count ({features.mean_pedestrian_count:.0f} in scene)")

        # Decision
        if gridlock_triggers:
            raw_class = 2
            reasons.extend(gridlock_triggers)
            probs = np.array([0.05, 0.15, 0.80], dtype=np.float32)
        elif congesting_triggers:
            raw_class = 1
            reasons.extend(congesting_triggers)
            probs = np.array([0.15, 0.70, 0.15], dtype=np.float32)
        else:
            raw_class = 0
            reasons.append(
                f"Free flow: low density ({density:.2f} ped/m^2) and normal speed ({speed:.2f} m/s)"
                if is_metric_calibrated
                else f"Free flow: {features.mean_pedestrian_count:.0f} pedestrians moving smoothly"
            )
            probs = np.array([0.85, 0.10, 0.05], dtype=np.float32)

        # Apply temporal hysteresis filter
        final_class = self._smooth_prediction(raw_class)
        label = CLASS_NAMES[final_class]
        confidence = float(probs[final_class])

        status = (
            PredictionStatus.AVAILABLE
            if is_metric_calibrated
            else PredictionStatus.CALIBRATION_REQUIRED
        )

        return BaselinePrediction(
            predicted_class=final_class,
            label=label,
            confidence=confidence,
            probabilities=probs,
            status=status,
            reasons=reasons,
            estimated_density=float(density) if is_metric_calibrated else None,
            mean_speed=float(speed) if is_metric_calibrated else None,
        )

    def _record_history(self, pred_class: int) -> None:
        self._history.append(pred_class)
        max_len = max(1, self.config.temporal_smoothing_window)
        if len(self._history) > max_len:
            self._history.pop(0)

    def _smooth_prediction(self, current_class: int) -> int:
        self._record_history(current_class)
        if len(self._history) < self.config.temporal_smoothing_window:
            return current_class
        
        # Majority vote across smoothing window
        counts = np.bincount(self._history, minlength=3)
        return int(np.argmax(counts))

    def reset(self) -> None:
        """Resets temporal smoothing history."""
        self._history.clear()
