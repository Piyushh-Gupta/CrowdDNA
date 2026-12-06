"""Vanishing point, horizon line, and camera focal length estimation.

Implements estimation of vanishing points from parallel line families,
recovery of the horizon line (line at infinity), and closed-form focal length
recovery from orthogonal vanishing directions under the pinhole camera model.
"""

from typing import Sequence, Tuple, Union
import numpy as np


def compute_vanishing_point(
    lines: Union[Sequence[Tuple[Tuple[float, float], Tuple[float, float]]], np.ndarray],
) -> np.ndarray:
    """Computes the 2D vanishing point from two or more lines parallel in 3D.

    Each line is defined by two points ((x1, y1), (x2, y2)). Uses SVD least-squares
    intersection of homogeneous line equations.

    Args:
        lines: Sequence of line segment endpoints [((x1, y1), (x2, y2)), ...]
            or array of shape (M, 2, 2) or (M, 4).

    Returns:
        (2,) array [u_v, v_v] representing vanishing point in image pixels.

    Raises:
        ValueError: If fewer than 2 lines provided, or lines are collinear / parallel in image.
    """
    lines_arr = np.asarray(lines, dtype=np.float64)

    if lines_arr.ndim == 2 and lines_arr.shape[1] == 4:
        # Reshape (M, 4) -> (M, 2, 2)
        lines_arr = lines_arr.reshape(-1, 2, 2)
    elif lines_arr.ndim != 3 or lines_arr.shape[1:] != (2, 2):
        raise ValueError(
            f"lines must have shape (M, 2, 2) or (M, 4), got {lines_arr.shape}"
        )

    m = len(lines_arr)
    if m < 2:
        raise ValueError(f"At least 2 lines required to find a vanishing point, got {m}")
    if not np.isfinite(lines_arr).all():
        raise ValueError("Line coordinates must be finite numeric values")

    # Compute homogeneous line coordinates l = p1 x p2
    line_coeffs = np.zeros((m, 3), dtype=np.float64)
    for i in range(m):
        p1 = np.array([lines_arr[i, 0, 0], lines_arr[i, 0, 1], 1.0], dtype=np.float64)
        p2 = np.array([lines_arr[i, 1, 0], lines_arr[i, 1, 1], 1.0], dtype=np.float64)
        line_vec = np.cross(p1, p2)
        norm = np.linalg.norm(line_vec[:2])
        if norm < 1e-12:
            raise ValueError(f"Line {i} has coincident endpoints: {p1[:2]} and {p2[:2]}")
        line_coeffs[i] = line_vec / norm

    # Least squares intersection via SVD: L @ v = 0
    _, s, vt = np.linalg.svd(line_coeffs)

    if s[1] < 1e-12:
        raise ValueError("Lines are coincident or collinear; vanishing point undefined")

    v_homo = vt[-1]
    if abs(v_homo[2]) < 1e-9:
        raise ValueError("Vanishing point lies at infinity (lines are parallel in image plane)")

    vp_2d = v_homo[:2] / v_homo[2]
    return vp_2d


def compute_horizon_line(
    vp1: Union[Sequence[float], np.ndarray],
    vp2: Union[Sequence[float], np.ndarray],
) -> np.ndarray:
    """Computes the ground-plane horizon line from two horizontal vanishing points.

    The line at infinity l_inf connects two vanishing points corresponding to
    horizontal directions on the ground plane.

    Args:
        vp1: (2,) coordinates of first horizontal vanishing point.
        vp2: (2,) coordinates of second horizontal vanishing point.

    Returns:
        (3,) normalized coefficients [a, b, c] of line a*u + b*v + c = 0.

    Raises:
        ValueError: If vanishing points are identical or non-finite.
    """
    p1 = np.asarray(vp1, dtype=np.float64)
    p2 = np.asarray(vp2, dtype=np.float64)

    if p1.shape != (2,) or p2.shape != (2,):
        raise ValueError("Vanishing points must be 2D coordinates of shape (2,)")
    if not (np.isfinite(p1).all() and np.isfinite(p2).all()):
        raise ValueError("Vanishing points must contain finite values")

    if np.linalg.norm(p1 - p2) < 1e-6:
        raise ValueError("Vanishing points must be distinct to define a horizon line")

    h1 = np.array([p1[0], p1[1], 1.0], dtype=np.float64)
    h2 = np.array([p2[0], p2[1], 1.0], dtype=np.float64)
    line = np.cross(h1, h2)

    norm = np.linalg.norm(line[:2])
    if norm < 1e-12:
        raise ValueError("Degenerate horizon line formulation")

    return line / norm


def estimate_focal_length_from_orthogonal_vp(
    vp1: Union[Sequence[float], np.ndarray],
    vp2: Union[Sequence[float], np.ndarray],
    principal_point: Tuple[float, float],
) -> float:
    """Estimates camera focal length (px) from two orthogonal horizontal vanishing points.

    Under zero-skew, square-pixel assumption (K = diag(f, f, 1) with principal point c),
    orthogonal 3D directions satisfy: (vp1 - c) . (vp2 - c) + f^2 = 0.

    Args:
        vp1: (2,) coordinates of first vanishing point [u1, v1].
        vp2: (2,) coordinates of second vanishing point [u2, v2].
        principal_point: (c_x, c_y) optical center / principal point in pixels.

    Returns:
        Focal length f in pixels.

    Raises:
        ValueError: If vanishing points do not satisfy orthogonality condition
            (dot product relative to principal point must be negative).
    """
    p1 = np.asarray(vp1, dtype=np.float64)
    p2 = np.asarray(vp2, dtype=np.float64)
    c = np.asarray(principal_point, dtype=np.float64)

    if p1.shape != (2,) or p2.shape != (2,) or c.shape != (2,):
        raise ValueError("vp1, vp2, and principal_point must all be 2D vectors")
    if not (np.isfinite(p1).all() and np.isfinite(p2).all() and np.isfinite(c).all()):
        raise ValueError("Coordinates must be finite numeric values")

    d1 = p1 - c
    d2 = p2 - c
    dot_prod = float(np.dot(d1, d2))

    if dot_prod >= 0.0:
        raise ValueError(
            f"Orthogonal vanishing points constraint violated: (vp1 - c) . (vp2 - c) = {dot_prod:.4f} >= 0. "
            "Lines must be mutually orthogonal in 3D world space to yield a real focal length."
        )

    focal_length = float(np.sqrt(-dot_prod))
    return focal_length


def estimate_horizon_and_focal_length(
    lines_family_1: Union[Sequence[Tuple[Tuple[float, float], Tuple[float, float]]], np.ndarray],
    lines_family_2: Union[Sequence[Tuple[Tuple[float, float], Tuple[float, float]]], np.ndarray],
    principal_point: Tuple[float, float],
) -> Tuple[np.ndarray, float]:
    """Estimates horizon line and camera focal length from two orthogonal line families.

    Args:
        lines_family_1: First set of parallel lines (e.g. longitudinal corridor seams).
        lines_family_2: Second set of parallel lines orthogonal to family 1 in 3D.
        principal_point: Camera principal point (c_x, c_y), typically image center (W/2, H/2).

    Returns:
        Tuple of:
            - (3,) normalized horizon line coefficients [a, b, c].
            - focal length in pixels.
    """
    vp1 = compute_vanishing_point(lines_family_1)
    vp2 = compute_vanishing_point(lines_family_2)

    horizon = compute_horizon_line(vp1, vp2)
    focal_length = estimate_focal_length_from_orthogonal_vp(vp1, vp2, principal_point)

    return horizon, focal_length
