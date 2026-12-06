"""Planar ground-plane homography and physical measurement module.

Implements Direct Linear Transformation (DLT) using SVD, feet contact point
ground projection, reprojection error evaluation, calibrated metric velocity,
and calibrated pedestrian density.
"""

from typing import Sequence, Tuple, Union
import numpy as np


def _hartley_normalize_points(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Applies isotropic Hartley normalization to 2D points.

    Translates points so their centroid is at origin, and scales so that
    the average Euclidean distance to the origin is sqrt(2).

    Args:
        points: (N, 2) array of 2D coordinates.

    Returns:
        Tuple of (normalized_points, transformation_matrix_3x3).
    """
    pts = np.asarray(points, dtype=np.float64)
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    mean_dist = np.mean(np.linalg.norm(shifted, axis=1))

    if mean_dist < 1e-9:
        # Collinear or identical points
        scale = 1.0
    else:
        scale = np.sqrt(2.0) / mean_dist

    t_matrix = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    homo_pts = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    norm_homo = (t_matrix @ homo_pts.T).T
    norm_pts = norm_homo[:, :2]

    return norm_pts, t_matrix


def compute_dlt_homography(
    image_points: Union[Sequence[Sequence[float]], np.ndarray],
    world_points: Union[Sequence[Sequence[float]], np.ndarray],
    normalize: bool = True,
    mapping: str = "image_to_world",
) -> np.ndarray:
    """Computes planar homography matrix using Direct Linear Transformation (DLT) via SVD.

    Estimates the 3x3 projective transformation between at least 4 coplanar
    point correspondences.

    Args:
        image_points: Sequence or (N, 2) array of 2D image coordinates (u, v).
        world_points: Sequence or (N, 2) array of 2D metric world coordinates (X, Y).
        normalize: Whether to apply Hartley isotropic normalization prior to SVD.
        mapping: Direction of transformation, either 'image_to_world' or 'world_to_image'.

    Returns:
        (3, 3) float64 homography matrix H.

    Raises:
        ValueError: If fewer than 4 points are supplied, coordinates are non-finite,
            or points are collinear / degenerate.
    """
    img_pts = np.asarray(image_points, dtype=np.float64)
    wld_pts = np.asarray(world_points, dtype=np.float64)

    if img_pts.ndim != 2 or img_pts.shape[1] != 2:
        raise ValueError(f"image_points must have shape (N, 2), got {img_pts.shape}")
    if wld_pts.ndim != 2 or wld_pts.shape[1] != 2:
        raise ValueError(f"world_points must have shape (N, 2), got {wld_pts.shape}")
    if len(img_pts) != len(wld_pts):
        raise ValueError(
            f"Point counts must match: {len(img_pts)} image pts vs {len(wld_pts)} world pts"
        )
    if len(img_pts) < 4:
        raise ValueError(f"DLT requires at least 4 coplanar points, got {len(img_pts)}")
    if not (np.isfinite(img_pts).all() and np.isfinite(wld_pts).all()):
        raise ValueError("Point coordinates must be finite numeric values")

    if mapping == "image_to_world":
        src_pts, dst_pts = img_pts, wld_pts
    elif mapping == "world_to_image":
        src_pts, dst_pts = wld_pts, img_pts
    else:
        raise ValueError(f"Unknown mapping '{mapping}'. Use 'image_to_world' or 'world_to_image'")

    n = len(src_pts)

    if normalize:
        src_norm, t_src = _hartley_normalize_points(src_pts)
        dst_norm, t_dst = _hartley_normalize_points(dst_pts)
    else:
        src_norm, dst_norm = src_pts, dst_pts
        t_src = np.eye(3, dtype=np.float64)
        t_dst = np.eye(3, dtype=np.float64)

    # Build 2N x 9 constraint matrix A
    a_matrix = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = src_norm[i]
        u, v = dst_norm[i]
        a_matrix[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        a_matrix[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]

    # Singular Value Decomposition
    _, s, vt = np.linalg.svd(a_matrix)

    # Check for degenerate / rank-deficient system
    if s[-1] < 1e-14 and s[-2] < 1e-14:
        raise ValueError("Degenerate point configuration: points may be collinear")

    h_norm = vt[-1].reshape((3, 3))

    # Denormalize: H = T_dst^{-1} @ H_norm @ T_src
    try:
        t_dst_inv = np.linalg.inv(t_dst)
    except np.linalg.LinAlgError as e:
        raise ValueError("Singular normalization matrix") from e

    h_matrix = t_dst_inv @ h_norm @ t_src

    # Normalize matrix scale
    if abs(h_matrix[2, 2]) > 1e-9:
        h_matrix = h_matrix / h_matrix[2, 2]
    else:
        norm = np.linalg.norm(h_matrix)
        if norm > 0:
            h_matrix = h_matrix / norm

    return h_matrix


def project_feet_to_ground(
    bbox: Union[Sequence[float], np.ndarray],
    H: np.ndarray,
) -> np.ndarray:
    """Projects pedestrian bounding box feet contact point to the metric ground plane.

    Under monocular perspective, only points on the physical floor plane (Z_w = 0)
    can be validly projected via a planar homography. The bottom-center of the
    bounding box ((x1 + x2)/2, y2) represents the ground contact fiducial.

    Args:
        bbox: Bounding box as [x1, y1, x2, y2] or (N, 4) array.
        H: (3, 3) Homography matrix mapping image coordinates to ground plane.

    Returns:
        (2,) array [X_w, Y_w] in meters for a single bbox, or (N, 2) array for batch.

    Raises:
        ValueError: If bbox coordinates are malformed, non-finite, or projective scale is zero.
    """
    bbox_arr = np.asarray(bbox, dtype=np.float64)
    h_arr = np.asarray(H, dtype=np.float64)

    if h_arr.shape != (3, 3):
        raise ValueError(f"Homography matrix H must be (3, 3), got {h_arr.shape}")
    if not np.isfinite(h_arr).all():
        raise ValueError("Homography matrix must contain finite numbers")

    is_single = bbox_arr.ndim == 1
    if is_single:
        if bbox_arr.shape != (4,):
            raise ValueError(f"Single bbox must have 4 elements [x1, y1, x2, y2], got {bbox_arr.shape}")
        boxes = bbox_arr.reshape(1, 4)
    else:
        if bbox_arr.ndim != 2 or bbox_arr.shape[1] != 4:
            raise ValueError(f"Batch bbox must have shape (N, 4), got {bbox_arr.shape}")
        boxes = bbox_arr

    if not np.isfinite(boxes).all():
        raise ValueError("Bounding box coordinates must be finite numbers")

    # Bottom-center feet points
    u = (boxes[:, 0] + boxes[:, 2]) / 2.0
    v = boxes[:, 3]
    n_pts = len(boxes)

    homo_pts = np.vstack([u, v, np.ones(n_pts, dtype=np.float64)])  # (3, N)
    proj = h_arr @ homo_pts  # (3, N)

    w = proj[2, :]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Projective scale factor W is zero (point mapped to infinity)")

    x_world = proj[0, :] / w
    y_world = proj[1, :] / w
    result = np.column_stack([x_world, y_world])

    return result[0] if is_single else result


def compute_reprojection_error(
    image_pts: Union[Sequence[Sequence[float]], np.ndarray],
    world_pts: Union[Sequence[Sequence[float]], np.ndarray],
    H: np.ndarray,
    unit: str = "meters",
) -> float:
    """Computes residual reprojection error between image fiducials and world ground markers.

    Reprojection error measures mathematical homography fit residual on surveyed
    ground markers. It must be strictly distinguished from pedestrian density error.

    Args:
        image_pts: (N, 2) array of image pixel coordinates (u, v).
        world_pts: (N, 2) array of surveyed world ground coordinates (X, Y) in meters.
        H: (3, 3) Homography matrix mapping image coordinates to world plane (or vice versa).
        unit: 'meters' (default) or 'pixels'.

    Returns:
        Mean Euclidean reprojection error across all fiducial points.

    Raises:
        ValueError: If inputs have mismatched shapes, < 1 point, or singular matrix.
    """
    img_pts = np.asarray(image_pts, dtype=np.float64)
    wld_pts = np.asarray(world_pts, dtype=np.float64)
    h_arr = np.asarray(H, dtype=np.float64)

    if img_pts.ndim != 2 or img_pts.shape[1] != 2:
        raise ValueError(f"image_pts must have shape (N, 2), got {img_pts.shape}")
    if wld_pts.ndim != 2 or wld_pts.shape[1] != 2:
        raise ValueError(f"world_pts must have shape (N, 2), got {wld_pts.shape}")
    if len(img_pts) != len(wld_pts):
        raise ValueError(f"Mismatched counts: {len(img_pts)} image vs {len(wld_pts)} world")
    if len(img_pts) == 0:
        raise ValueError("Cannot compute reprojection error on empty points")

    n_pts = len(img_pts)

    if unit == "meters":
        # Project image_pts to world plane
        homo_img = np.vstack([img_pts.T, np.ones(n_pts, dtype=np.float64)])  # (3, N)
        proj = h_arr @ homo_img
        w = proj[2, :]
        if np.any(np.abs(w) < 1e-12):
            raise ValueError("Zero scale factor in projective transformation")
        pred_wld = np.column_stack([proj[0, :] / w, proj[1, :] / w])
        errors = np.linalg.norm(pred_wld - wld_pts, axis=1)
        return float(np.mean(errors))

    elif unit == "pixels":
        # Invert H to project world_pts to image plane
        try:
            h_inv = np.linalg.inv(h_arr)
        except np.linalg.LinAlgError as e:
            raise ValueError("Cannot invert homography matrix to project to image plane") from e

        homo_wld = np.vstack([wld_pts.T, np.ones(n_pts, dtype=np.float64)])  # (3, N)
        proj = h_inv @ homo_wld
        w = proj[2, :]
        if np.any(np.abs(w) < 1e-12):
            raise ValueError("Zero scale factor in projective transformation")
        pred_img = np.column_stack([proj[0, :] / w, proj[1, :] / w])
        errors = np.linalg.norm(pred_img - img_pts, axis=1)
        return float(np.mean(errors))

    else:
        raise ValueError(f"Unsupported unit '{unit}'. Use 'meters' or 'pixels'")


def calculate_metric_velocity(
    feet_history: Union[Sequence[Sequence[float]], np.ndarray],
    H: np.ndarray,
    fps: float,
) -> float:
    """Calculates physical metric walking speed (m/s) from image feet positions.

    Maps image feet trajectory points to metric ground coordinates through H,
    calculates consecutive Euclidean ground displacements, and scales by fps.

    Args:
        feet_history: Sequence of feet pixel coordinates (T, 2) or bboxes (T, 4).
        H: (3, 3) Homography matrix mapping image coordinates to world plane.
        fps: Video sensor frame rate in frames per second.

    Returns:
        Mean metric speed in meters per second (m/s).

    Raises:
        ValueError: If fps <= 0, points are invalid, or transformation is singular.
    """
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}")

    arr = np.asarray(feet_history, dtype=np.float64)
    if len(arr) < 2:
        return 0.0

    if arr.ndim != 2:
        raise ValueError(f"feet_history must be 2D array, got ndim={arr.ndim}")

    if arr.shape[1] == 4:
        # Array of bounding boxes: extract bottom-center feet points
        feet_px = np.column_stack([(arr[:, 0] + arr[:, 2]) / 2.0, arr[:, 3]])
    elif arr.shape[1] == 2:
        feet_px = arr
    else:
        raise ValueError(f"feet_history shape must be (T, 2) or (T, 4), got {arr.shape}")

    # Project to ground plane
    n_pts = len(feet_px)
    homo = np.vstack([feet_px.T, np.ones(n_pts, dtype=np.float64)])
    proj = H @ homo
    w = proj[2, :]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Zero scale factor in projective transformation")

    world_pts = np.column_stack([proj[0, :] / w, proj[1, :] / w])

    # Inter-frame metric displacement
    displacements = np.linalg.norm(np.diff(world_pts, axis=0), axis=1)  # (T-1,)
    dt = 1.0 / fps
    speeds_mps = displacements / dt

    return float(np.mean(speeds_mps))


def calculate_calibrated_density(
    pedestrian_count: Union[int, float],
    calibrated_area_m2: float,
) -> float:
    """Calculates calibrated physical crowd density (pedestrians / m^2).

    Strict architectural rule: Calibrated density is permitted ONLY when
    monitored ground area is verified through camera calibration. Dividing
    pedestrian counts by unverified flat area constants is mathematically invalid.

    Args:
        pedestrian_count: Number of active pedestrian tracks or detections (>= 0).
        calibrated_area_m2: Verified physical ground ROI area in square meters (> 0).

    Returns:
        Calibrated density in ped/m^2.

    Raises:
        ValueError: If calibrated_area_m2 <= 0 or pedestrian_count < 0.
    """
    if calibrated_area_m2 <= 0.0:
        raise ValueError(f"calibrated_area_m2 must be strictly positive, got {calibrated_area_m2}")
    if pedestrian_count < 0:
        raise ValueError(f"pedestrian_count cannot be negative, got {pedestrian_count}")

    return float(pedestrian_count / calibrated_area_m2)
