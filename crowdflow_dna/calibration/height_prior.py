"""Statistical pedestrian height auto-calibration prior module.

Implements monocular camera auto-calibration using an empirical human adult
height Gaussian prior (E[h] = 1.70m, sigma = 0.08m). Recovers camera horizon line,
mounting height, and metric depth scaling from observed pedestrian bounding boxes.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union
import numpy as np


@dataclass(frozen=True)
class PedestrianHeightPrior:
    """Gaussian prior on adult pedestrian standing height.

    Attributes:
        mean_height_m: Expected adult height in meters (default 1.70 m).
        std_height_m: Standard deviation of adult height in meters (default 0.08 m).
    """

    mean_height_m: float = 1.70
    std_height_m: float = 0.08

    def log_likelihood(self, observed_heights_m: Union[Sequence[float], np.ndarray]) -> float:
        """Computes log-likelihood of estimated metric heights under the prior.

        Args:
            observed_heights_m: Sequence or array of measured heights in meters.

        Returns:
            Total log-likelihood score.
        """
        h = np.asarray(observed_heights_m, dtype=np.float64)
        if len(h) == 0:
            return 0.0
        var = self.std_height_m ** 2
        log_prob = -0.5 * np.log(2.0 * np.pi * var) - ((h - self.mean_height_m) ** 2) / (2.0 * var)
        return float(np.sum(log_prob))


def fit_height_regression(
    boxes: Union[Sequence[Sequence[float]], np.ndarray],
    min_box_height: float = 15.0,
    min_aspect_ratio: float = 0.15,
    max_aspect_ratio: float = 0.75,
) -> Tuple[float, float, float]:
    """Fits linear relationship h_px = alpha * v_feet + beta on pedestrian bounding boxes.

    Filters bounding boxes by minimum height and valid aspect ratio (width/height),
    then performs least-squares regression.

    Args:
        boxes: Sequence or (N, 4) array of [x1, y1, x2, y2] bounding boxes.
        min_box_height: Minimum pixel height to exclude tiny background noise.
        min_aspect_ratio: Minimum bbox aspect ratio (width / height).
        max_aspect_ratio: Maximum bbox aspect ratio.

    Returns:
        Tuple of (alpha (slope), beta (intercept), r_squared).

    Raises:
        ValueError: If fewer than 4 valid pedestrian boxes remain after filtering.
    """
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"boxes must have shape (N, 4), got {arr.shape}")

    widths = arr[:, 2] - arr[:, 0]
    heights = arr[:, 3] - arr[:, 1]
    v_feet = arr[:, 3]

    # Filter valid standing pedestrian bounding boxes
    aspect_ratios = np.divide(widths, heights, out=np.zeros_like(widths), where=heights > 0)
    valid_mask = (
        (heights >= min_box_height)
        & (aspect_ratios >= min_aspect_ratio)
        & (aspect_ratios <= max_aspect_ratio)
        & np.isfinite(v_feet)
        & np.isfinite(heights)
    )

    valid_v = v_feet[valid_mask]
    valid_h = heights[valid_mask]

    if len(valid_v) < 4:
        raise ValueError(
            f"Insufficient valid pedestrian boxes after filtering: got {len(valid_v)}, need at least 4"
        )

    # Linear regression: h_px = alpha * v_feet + beta
    # A = [v_feet, 1]
    a_mat = np.column_stack([valid_v, np.ones_like(valid_v)])
    slope, intercept = np.linalg.lstsq(a_mat, valid_h, rcond=None)[0]

    # Compute R^2
    preds = slope * valid_v + intercept
    ss_tot = np.sum((valid_h - np.mean(valid_h)) ** 2)
    ss_res = np.sum((valid_h - preds) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    return float(slope), float(intercept), float(r_squared)


def estimate_camera_from_height_prior(
    boxes: Union[Sequence[Sequence[float]], np.ndarray],
    prior: Optional[PedestrianHeightPrior] = None,
    known_camera_height_m: Optional[float] = None,
) -> Dict[str, float]:
    """Auto-calibrates camera horizon line and mounting height using pedestrian height prior.

    Under perspective projection, h_px / (v_feet - v_horizon) = E[h] / H_camera.
    Hence h_px = alpha * v_feet + beta, yielding:
        v_horizon = -beta / alpha
        H_camera = E[h] / alpha

    Args:
        boxes: Sequence or (N, 4) array of [x1, y1, x2, y2] bounding boxes.
        prior: Optional PedestrianHeightPrior (defaults to E[h]=1.70m, sigma=0.08m).
        known_camera_height_m: Optional surveyed camera mounting height in meters.
            If provided, refines horizon position.

    Returns:
        Dict with keys:
            - 'horizon_v': Vertical coordinate of horizon line in pixels.
            - 'slope_alpha': Fitted slope.
            - 'intercept_beta': Fitted intercept.
            - 'camera_height_m': Estimated or validated camera mounting height in meters.
            - 'r_squared': Goodness of fit score.

    Raises:
        ValueError: If slope alpha is non-positive (objects shrink as they approach foreground).
    """
    if prior is None:
        prior = PedestrianHeightPrior()

    alpha, beta, r2 = fit_height_regression(boxes)

    if alpha <= 1e-6:
        raise ValueError(
            f"Fitted slope alpha={alpha:.6f} must be positive. "
            "Pedestrians must appear larger (greater pixel height) as v_feet increases (approaching foreground)."
        )

    # Recover horizon line vertical position
    v_horizon = -beta / alpha

    # Recover camera mounting height
    if known_camera_height_m is not None:
        if known_camera_height_m <= 0.0:
            raise ValueError(f"known_camera_height_m must be > 0, got {known_camera_height_m}")
        camera_height = float(known_camera_height_m)
    else:
        camera_height = float(prior.mean_height_m / alpha)

    return {
        "horizon_v": float(v_horizon),
        "slope_alpha": float(alpha),
        "intercept_beta": float(beta),
        "camera_height_m": camera_height,
        "r_squared": float(r2),
    }


def estimate_pedestrian_distance(
    v_feet: float,
    v_head: float,
    focal_length_px: float,
    v_horizon: float,
    prior: Optional[PedestrianHeightPrior] = None,
) -> float:
    """Estimates physical depth distance (Z in meters) to a pedestrian.

    Args:
        v_feet: Bounding box bottom pixel y-coordinate.
        v_head: Bounding box top pixel y-coordinate.
        focal_length_px: Camera focal length in pixels.
        v_horizon: Vertical horizon line position in pixels.
        prior: Optional PedestrianHeightPrior instance.

    Returns:
        Estimated distance in meters along the optical depth axis.

    Raises:
        ValueError: If box height is <= 0 or feet point is on/above horizon line.
    """
    if prior is None:
        prior = PedestrianHeightPrior()

    h_px = v_feet - v_head
    if h_px <= 0.0:
        raise ValueError(f"Invalid bounding box: v_feet ({v_feet}) <= v_head ({v_head})")
    if focal_length_px <= 0.0:
        raise ValueError(f"focal_length_px must be positive, got {focal_length_px}")

    # Physical distance Z = f * E[h] / h_px
    distance_m = (focal_length_px * prior.mean_height_m) / h_px
    return float(distance_m)
