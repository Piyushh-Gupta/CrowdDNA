"""Camera calibration, metric projection, and physical geometry package."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

from crowdflow_dna.geometry_validation import _check_polygon_validity
from crowdflow_dna.calibration.homography import (
    calculate_calibrated_density,
    calculate_metric_velocity,
    compute_dlt_homography,
    compute_reprojection_error,
    project_feet_to_ground,
)
from crowdflow_dna.calibration.vanishing import (
    compute_horizon_line,
    compute_vanishing_point,
    estimate_focal_length_from_orthogonal_vp,
    estimate_horizon_and_focal_length,
)
from crowdflow_dna.calibration.height_prior import (
    PedestrianHeightPrior,
    estimate_camera_from_height_prior,
    estimate_pedestrian_distance,
    fit_height_regression,
)
from crowdflow_dna.calibration.validator import (
    check_area_distortion,
    check_condition_number,
    check_error_bounds,
    check_non_singular_homography,
    check_positive_determinant,
    validate_homography_matrix,
)


def _polygon_area_m2(pts: np.ndarray) -> float:
    """Calculates polygon area using the Shoelace formula."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


@dataclass
class CalibrationConfig:
    """Configuration for monocular metric camera calibration."""

    enabled: bool = False
    image_points: List[Tuple[float, float]] = field(default_factory=list)
    world_points_m: List[Tuple[float, float]] = field(default_factory=list)

    def validate(self) -> None:
        """Validates configuration parameters and points geometry."""
        if not self.enabled:
            return
        if len(self.image_points) != 4:
            raise ValueError(f"Exactly 4 image points required, got {len(self.image_points)}")
        if len(self.world_points_m) != 4:
            raise ValueError(f"Exactly 4 world points required, got {len(self.world_points_m)}")

        src = np.array(self.image_points, dtype=np.float64)
        dst = np.array(self.world_points_m, dtype=np.float64)

        for pts, name in [(src, "image_points"), (dst, "world_points_m")]:
            if not np.isfinite(pts).all():
                raise ValueError(f"{name} must contain finite numeric values.")

        # Robust geometric validation
        _check_polygon_validity(src.astype(np.float32), "image_points", min_area=1.0)
        _check_polygon_validity(dst.astype(np.float32), "world_points_m", min_area=1e-3)

        try:
            H = compute_dlt_homography(src, dst, normalize=True)
            cond_ok, cond_val = check_condition_number(H, max_condition_number=1e9)
            if not cond_ok:
                raise ValueError(f"Homography condition number {cond_val:.2e} is ill-conditioned.")
            det_ok, det_val = check_non_singular_homography(H, src)
            if not det_ok:
                raise ValueError(f"Homography determinant {det_val:.2e} is singular or crosses camera horizon.")
        except Exception as exc:
            raise ValueError(
                f"Failed to compute a valid, finite homography matrix. Points may be collinear or ill-conditioned: {exc}"
            ) from exc


class MetricCalibrator:
    """Performs pixel to metric ground-plane transformation using DLT SVD."""

    def __init__(self, config: CalibrationConfig):
        config.validate()
        self.config = config
        self.H: Optional[np.ndarray] = None
        self.is_calibrated: bool = False
        self.calibrated_area_m2: Optional[float] = None
        self.reprojection_error_m: Optional[float] = None
        self.calibration_method: str = "uncalibrated"

        if config.enabled:
            src = np.array(config.image_points, dtype=np.float64)
            dst = np.array(config.world_points_m, dtype=np.float64)
            self.H = compute_dlt_homography(src, dst, normalize=True)
            cond_ok, cond_val = check_condition_number(self.H, max_condition_number=1e9)
            if not cond_ok:
                raise ValueError(f"Ill-conditioned homography matrix: condition number {cond_val:.2e}")
            det_ok, det_val = check_non_singular_homography(self.H, src)
            if not det_ok:
                raise ValueError(f"Homography matrix determinant {det_val:.2e} is singular or crosses horizon.")
            self.reprojection_error_m = compute_reprojection_error(src, dst, self.H, unit="meters")
            self.calibrated_area_m2 = max(1e-4, _polygon_area_m2(dst))
            self.is_calibrated = True
            self.calibration_method = "dlt_svd"

    def transform_positions(self, positions_px: np.ndarray) -> np.ndarray:
        """Transforms 2D pixel positions to 2D world coordinates (meters)."""
        if not self.is_calibrated or self.H is None:
            return positions_px.copy()

        if len(positions_px) == 0:
            return np.zeros_like(positions_px)

        pts = np.asarray(positions_px, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"positions_px must have shape (N, 2), got {pts.shape}")

        homo = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        proj = (self.H @ homo.T).T
        w = proj[:, 2:3]
        if np.any(np.abs(w) < 1e-12):
            raise ValueError("Transformation resulted in division by zero (point mapped to infinity).")

        transformed = proj[:, :2] / w
        if not np.isfinite(transformed).all():
            raise ValueError("Transformation resulted in non-finite coordinates. The homography may be numerically unstable.")

        return transformed.astype(np.float32)


__all__ = [
    "CalibrationConfig",
    "MetricCalibrator",
    "compute_dlt_homography",
    "project_feet_to_ground",
    "compute_reprojection_error",
    "calculate_metric_velocity",
    "calculate_calibrated_density",
    "compute_vanishing_point",
    "compute_horizon_line",
    "estimate_focal_length_from_orthogonal_vp",
    "estimate_horizon_and_focal_length",
    "PedestrianHeightPrior",
    "fit_height_regression",
    "estimate_camera_from_height_prior",
    "estimate_pedestrian_distance",
    "check_condition_number",
    "check_positive_determinant",
    "check_area_distortion",
    "check_error_bounds",
    "validate_homography_matrix",
]
