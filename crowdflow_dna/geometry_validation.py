import cv2
import numpy as np

def _check_polygon_validity(pts: np.ndarray, name: str, min_area: float = 1.0) -> None:
    # Check for duplicates or near-duplicates
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if np.linalg.norm(pts[i] - pts[j]) < 1e-3:
                raise ValueError(f"{name} has duplicate or near-duplicate points.")
                
    # Check for collinearity / zero area / self-intersection using float32 coordinates
    # (Avoids rounding sub-meter world ground coordinates to integers)
    pts_f32 = pts.astype(np.float32)
    area = cv2.contourArea(pts_f32)
    if area < min_area:
        raise ValueError(f"{name} does not form a valid quadrilateral with non-negligible area.")

    if not cv2.isContourConvex(pts_f32):
        raise ValueError(f"{name} quadrilateral is self-intersecting or non-convex.")
