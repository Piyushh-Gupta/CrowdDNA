"""Mathematical validation functions for camera calibration and homography matrices.

Implements rigorous checks for:
- Matrix condition number (stability & singularity avoidance)
- Positive determinant (orientation preservation & reflection prevention)
- Area distortion factor (physical geometric plausibility)
- Reprojection error bounds against architectural survey targets
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


def check_condition_number(
    H: np.ndarray,
    max_condition_number: float = 1e6,
) -> Tuple[bool, float]:
    """Checks the numerical condition number of the homography matrix.

    A condition number kappa(H) = sigma_max / sigma_min exceeding the threshold
    indicates numerical ill-conditioning, near-singularity, or collinear point inputs.

    Args:
        H: (3, 3) homography matrix.
        max_condition_number: Maximum permissible condition number (default 1e6).

    Returns:
        Tuple of (is_valid, condition_number).

    Raises:
        ValueError: If H is not a (3, 3) matrix or contains non-finite values.
    """
    h_arr = np.asarray(H, dtype=np.float64)
    if h_arr.shape != (3, 3):
        raise ValueError(f"H must be a (3, 3) matrix, got {h_arr.shape}")
    if not np.isfinite(h_arr).all():
        raise ValueError("Homography matrix must contain finite numbers")

    cond = float(np.linalg.cond(h_arr))
    is_valid = bool(np.isfinite(cond) and cond <= max_condition_number)
    return is_valid, cond


def check_positive_determinant(H: np.ndarray) -> Tuple[bool, float]:
    """Checks whether the homography matrix has a strictly positive determinant.

    A positive determinant guarantees that the ground-plane transformation preserves
    geometric orientation and prevents spatial reflection or parity inversion.

    Args:
        H: (3, 3) homography matrix.

    Returns:
        Tuple of (is_positive, determinant).

    Raises:
        ValueError: If H is not (3, 3) or contains non-finite values.
    """
    h_arr = np.asarray(H, dtype=np.float64)
    if h_arr.shape != (3, 3):
        raise ValueError(f"H must be a (3, 3) matrix, got {h_arr.shape}")
    if not np.isfinite(h_arr).all():
        raise ValueError("Homography matrix must contain finite numbers")

    det = float(np.linalg.det(h_arr))
    is_positive = bool(det > 1e-12)
    return is_positive, det


def check_non_singular_homography(
    H: np.ndarray,
    image_points: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
) -> Tuple[bool, float]:
    """Verify homography is non-singular (|det(H)| > 1e-12) and preserves consistent projective scales.

    Note: Right-handed world ground coordinates (e.g. PETS2009 +Y north) viewed by
    top-down image pixel coordinates (+v downward) legitimately yield det(H) < 0.
    This check accepts handedness-flipped valid cameras while rejecting singular H
    or control configurations crossing the projective horizon (w_i sign flip).
    """
    h_arr = np.asarray(H, dtype=np.float64)
    if h_arr.shape != (3, 3) or not np.isfinite(h_arr).all():
        return False, 0.0
    det = float(np.linalg.det(h_arr))
    if abs(det) <= 1e-12:
        return False, det
    if image_points is not None:
        pts = np.asarray(image_points, dtype=np.float64)
        homo = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        w = (h_arr @ homo.T)[2, :]
        if np.any(np.abs(w) < 1e-12):
            return False, det
        # Reject horizon crossings where homogeneous scales change sign across GCPs
        if not (np.all(w > 0.0) or np.all(w < 0.0)):
            return False, det
    return True, det


def _polygon_area_2d(pts: np.ndarray) -> float:
    """Computes polygon area using the Shoelace formula."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def check_area_distortion(
    H: np.ndarray,
    test_polygon_px: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
    min_area_ratio: float = 1e-8,
    max_area_ratio: float = 10.0,
) -> Tuple[bool, float]:
    """Validates physical ground area distortion under homography projection.

    Transforms a closed test polygon from image coordinates to world coordinates,
    computes the ratio Area_world (m^2) / Area_image (px^2), and verifies that
    it falls within physically realistic bounds.

    Args:
        H: (3, 3) homography matrix mapping image plane to metric ground plane.
        test_polygon_px: Closed polygon vertices in pixel coordinates (>= 3 points).
            If None, uses a standard 100x100 pixel central square.
        min_area_ratio: Minimum permissible area scaling ratio (m^2 / px^2).
        max_area_ratio: Maximum permissible area scaling ratio.

    Returns:
        Tuple of (is_valid, area_ratio).

    Raises:
        ValueError: If test polygon is invalid or H cannot project the points.
    """
    h_arr = np.asarray(H, dtype=np.float64)
    if h_arr.shape != (3, 3):
        raise ValueError(f"H must be a (3, 3) matrix, got {h_arr.shape}")

    if test_polygon_px is None:
        # Default test square: (100, 100) to (200, 200)
        poly_arr = np.array(
            [[100.0, 100.0], [200.0, 100.0], [200.0, 200.0], [100.0, 200.0]],
            dtype=np.float64,
        )
    else:
        poly_arr = np.asarray(test_polygon_px, dtype=np.float64)

    if poly_arr.ndim != 2 or poly_arr.shape[1] != 2 or len(poly_arr) < 3:
        raise ValueError(f"test_polygon_px must have shape (N >= 3, 2), got {poly_arr.shape}")

    area_px = _polygon_area_2d(poly_arr)
    if area_px < 1.0:
        raise ValueError(f"Test polygon image area too small: {area_px:.2f} px^2")

    # Project polygon vertices to world plane
    n = len(poly_arr)
    homo = np.vstack([poly_arr.T, np.ones(n, dtype=np.float64)])
    proj = h_arr @ homo
    w = proj[2, :]

    if np.any(np.abs(w) < 1e-12) or not np.isfinite(proj).all():
        return False, 0.0

    world_pts = np.column_stack([proj[0, :] / w, proj[1, :] / w])
    area_world = _polygon_area_2d(world_pts)

    if not np.isfinite(area_world) or area_world <= 0.0:
        return False, 0.0

    ratio = float(area_world / area_px)
    is_valid = bool(min_area_ratio <= ratio <= max_area_ratio)

    return is_valid, ratio


def check_error_bounds(
    reprojection_error_m: float,
    max_reprojection_error_m: float = 0.15,
) -> bool:
    """Verifies that residual reprojection error meets architectural survey bounds.

    The Milestone M3 acceptance criterion specifies residual error <= 0.15m on
    PETS 2009 surveyed ground fiducials.

    Args:
        reprojection_error_m: Measured mean Euclidean reprojection error in meters.
        max_reprojection_error_m: Maximum acceptable error threshold in meters.

    Returns:
        True if error is non-negative and <= max_reprojection_error_m.
    """
    if reprojection_error_m < 0.0 or not np.isfinite(reprojection_error_m):
        return False
    return bool(reprojection_error_m <= max_reprojection_error_m)


def validate_homography_matrix(
    H: np.ndarray,
    max_condition_number: float = 1e6,
    test_polygon_px: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
    reprojection_error_m: Optional[float] = None,
    max_reprojection_error_m: float = 0.15,
    allow_handedness_flip: bool = False,
) -> Dict[str, Any]:
    """Executes a full validation audit on a camera homography matrix.

    Checks:
    1. Condition number kappa(H) <= max_condition_number.
    2. Strictly positive determinant det(H) > 0.
    3. Ground-plane area distortion factor within physical bounds.
    4. Residual reprojection error within survey tolerances (if provided).

    Args:
        H: (3, 3) Homography matrix mapping image plane to ground plane.
        max_condition_number: Condition number ceiling.
        test_polygon_px: Optional polygon for area distortion test.
        reprojection_error_m: Optional measured reprojection error in meters.
        max_reprojection_error_m: Maximum allowable reprojection error in meters.

    Returns:
        Audit dict containing validation flags, metrics, and error reasons.
    """
    errors: List[str] = []

    # 1. Condition number
    try:
        cond_ok, cond_val = check_condition_number(H, max_condition_number)
        if not cond_ok:
            errors.append(f"Condition number {cond_val:.2e} exceeds threshold {max_condition_number:.2e}")
    except Exception as e:
        cond_ok, cond_val = False, float("inf")
        errors.append(f"Condition number evaluation failed: {e}")

    # 2. Determinant / orientation check
    try:
        det_ok, det_val = check_positive_determinant(H)
        non_sing_ok = abs(det_val) > 1e-12
        if allow_handedness_flip:
            if not non_sing_ok:
                errors.append(f"Determinant {det_val:.4e} is singular / near-zero")
            orient_ok = non_sing_ok
        else:
            if not det_ok:
                errors.append(f"Determinant {det_val:.4e} is not strictly positive (reflection / degenerate)")
            orient_ok = det_ok
    except Exception as e:
        det_ok, det_val, orient_ok = False, 0.0, False
        errors.append(f"Determinant evaluation failed: {e}")

    # 3. Area distortion
    try:
        area_ok, area_ratio = check_area_distortion(H, test_polygon_px)
        if not area_ok:
            errors.append(f"Area distortion ratio {area_ratio:.4e} outside valid physical range")
    except Exception as e:
        area_ok, area_ratio = False, 0.0
        errors.append(f"Area distortion evaluation failed: {e}")

    # 4. Error bounds
    reproj_ok = True
    if reprojection_error_m is not None:
        reproj_ok = check_error_bounds(reprojection_error_m, max_reprojection_error_m)
        if not reproj_ok:
            errors.append(
                f"Reprojection error {reprojection_error_m:.4f}m exceeds target {max_reprojection_error_m:.4f}m"
            )

    is_all_valid = bool(cond_ok and orient_ok and area_ok and reproj_ok)

    return {
        "is_valid": is_all_valid,
        "condition_number": cond_val,
        "determinant": det_val,
        "has_positive_determinant": det_ok,
        "area_distortion_ratio": area_ratio,
        "reprojection_error_m": reprojection_error_m,
        "errors": errors,
    }


def evaluate_checkpoint_accuracy(
    H: np.ndarray,
    checkpoint_img_pts: Union[Sequence[Sequence[float]], np.ndarray],
    checkpoint_world_pts: Union[Sequence[Sequence[float]], np.ndarray],
    calibration_hull_img_pts: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate independent held-out ground check-point projection error (separates fit vs test error)."""
    img_arr = np.asarray(checkpoint_img_pts, dtype=np.float64)
    wld_arr = np.asarray(checkpoint_world_pts, dtype=np.float64)
    h_arr = np.asarray(H, dtype=np.float64)

    if len(img_arr) == 0 or len(img_arr) != len(wld_arr):
        raise ValueError("checkpoint_img_pts and checkpoint_world_pts must have matching non-zero length")
    if h_arr.shape != (3, 3):
        raise ValueError(f"H must be (3, 3), got {h_arr.shape}")

    homo = np.hstack([img_arr, np.ones((len(img_arr), 1), dtype=np.float64)])
    proj = (h_arr @ homo.T).T
    w = proj[:, 2]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Singular scale factor encountered when projecting check points")
    pred_wld = proj[:, :2] / w[:, None]
    errs = np.linalg.norm(pred_wld - wld_arr, axis=1)

    in_hull_errs: List[float] = []
    out_hull_errs: List[float] = []
    if calibration_hull_img_pts is not None and len(calibration_hull_img_pts) >= 3:
        import cv2

        hull = cv2.convexHull(np.asarray(calibration_hull_img_pts, dtype=np.float32).reshape(-1, 1, 2))
        for pt, err in zip(img_arr, errs):
            inside = cv2.pointPolygonTest(hull, (float(pt[0]), float(pt[1])), False) >= 0
            if inside:
                in_hull_errs.append(float(err))
            else:
                out_hull_errs.append(float(err))

    return {
        "checkpoint_count": int(len(errs)),
        "mean_error_m": round(float(np.mean(errs)), 4),
        "median_error_m": round(float(np.median(errs)), 4),
        "rmse_m": round(float(np.sqrt(np.mean(errs ** 2))), 4),
        "p90_error_m": round(float(np.percentile(errs, 90)), 4),
        "max_error_m": round(float(np.max(errs)), 4),
        "in_hull_count": len(in_hull_errs),
        "in_hull_mean_error_m": round(float(np.mean(in_hull_errs)), 4) if in_hull_errs else None,
        "out_of_hull_count": len(out_hull_errs),
        "out_of_hull_mean_error_m": round(float(np.mean(out_hull_errs)), 4) if out_hull_errs else None,
    }


def check_point_in_calibration_hull(
    point_px: Tuple[float, float],
    calibration_img_pts: Sequence[Sequence[float]],
) -> bool:
    """Return True if pixel point falls within the convex hull of surveyed ground control points."""
    if len(calibration_img_pts) < 3:
        return False
    import cv2

    hull = cv2.convexHull(np.asarray(calibration_img_pts, dtype=np.float32).reshape(-1, 1, 2))
    return cv2.pointPolygonTest(hull, (float(point_px[0]), float(point_px[1])), False) >= 0
