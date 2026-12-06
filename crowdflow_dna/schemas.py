from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple
import numpy as np



class PredictionStatus(str, Enum):
    """Machine-readable status for risk prediction generation."""
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    EMPTY_SCENE = "EMPTY_SCENE"
    DETECTOR_ERROR = "DETECTOR_ERROR"
    MODEL_ERROR = "MODEL_ERROR"
    MODEL_NOT_TRAINED = "MODEL_NOT_TRAINED"
    DATA_QUALITY_INSUFFICIENT = "DATA_QUALITY_INSUFFICIENT"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"


class PredictionScope(str, Enum):
    """Spatial scope of a prediction output."""
    SCENE = "SCENE"
    REGION = "REGION"
    TRACK = "TRACK"


@dataclass(frozen=True)
class ModelInfo:
    """Metadata describing the active inference model."""
    name: str
    version: str
    tier: int
    backend: str
    is_calibrated: bool


@dataclass(frozen=True)
class CalibrationStatus:
    """Status and physical geometry metadata from camera calibration."""
    is_calibrated: bool
    calibrated_area_m2: float | None = None
    reprojection_error_m: float | None = None
    calibration_method: str = "uncalibrated"


@dataclass(frozen=True)
class TrackItem:
    """Represents a tracked pedestrian in a single video frame."""
    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    centroid: Tuple[float, float]            # (cx, cy)
    velocity: Tuple[float, float]            # (vx, vy)


@dataclass(frozen=True)
class RiskPrediction:
    """Represents a risk prediction output by the deployment pipeline."""
    region_id: int
    label: str                               # "Safe", "Congesting", "Critical" or "Severe Gridlock"
    confidence: float
    status: PredictionStatus = PredictionStatus.AVAILABLE
    scope: PredictionScope = PredictionScope.SCENE
    estimated_density: float | None = None   # ped/m^2 (or None if uncalibrated)
    mean_speed: float | None = None          # m/s (or None if uncalibrated)


@dataclass(frozen=True)
class InferenceResult:
    """Canonical inference result from deployment models."""
    predicted_class: int
    probabilities: np.ndarray
    confidence: float
    backend: str = "unknown"
    inference_time_ms: float = 0.0
    model_format: str = "custom"
    model_version: str | None = None
    status: PredictionStatus = PredictionStatus.AVAILABLE

