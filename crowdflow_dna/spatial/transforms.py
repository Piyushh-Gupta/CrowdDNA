"""Ground projection and coordinate conversions for spatial scenes."""

from math import isfinite

import numpy as np

from crowdflow_dna.calibration import MetricCalibrator
from crowdflow_dna.spatial.schemas import GroundPlane, GroundPoint, ImagePoint, ImageSize


def normalize_pixel(x: float, y: float, size: ImageSize) -> ImagePoint:
    """Map decoded pixels into the unit image extent, rejecting points outside it."""
    return ImagePoint(u=x / size.width, v=y / size.height)


def image_pixel(point: ImagePoint, size: ImageSize) -> tuple[float, float]:
    """Map a normalized point into the decoded source image extent."""
    return point.u * size.width, point.v * size.height


def scene_position(point: ImagePoint | GroundPoint) -> tuple[float, float, float]:
    """Place a point on the renderer plane using its own coordinate system."""
    if isinstance(point, GroundPoint):
        return point.x_m, 0.0, -point.y_m
    return point.u, 0.0, point.v


class GroundProjection:
    """Reuse the production homography within its convex control footprint."""

    def __init__(self, plane: GroundPlane) -> None:
        self._plane = plane
        self._calibrator = MetricCalibrator(plane.calibration_config())

    def project(self, point: ImagePoint) -> GroundPoint | None:
        """Return ground-plane metres or no result outside the supported footprint."""
        vertices = self._plane.image_controls
        crosses = [
            (b.u - a.u) * (point.v - a.v) - (b.v - a.v) * (point.u - a.u)
            for a, b in zip(vertices, (*vertices[1:], vertices[0]))
        ]
        if min(crosses) < 0 < max(crosses):
            return None
        pixels = np.array([image_pixel(point, self._plane.image_size)], dtype=np.float64)
        x, y = self._calibrator.transform_positions(pixels)[0]
        if not (isfinite(x) and isfinite(y)):
            raise ValueError("Ground projection is outside the finite output range.")
        return GroundPoint(x_m=float(x), y_m=float(y))
