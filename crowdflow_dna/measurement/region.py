"""Region of Interest (ROI) management and spatial crowd measurement.

Supports configurable polygon regions, point-in-polygon containment using
pedestrian ground-contact points, region occupancy ratios, bounding-box
coverage proxies, and accumulation trends.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from crowdflow_dna.measurement.schemas import (
    MeasurementStatus,
    RegionMeasurement,
)

logger = logging.getLogger(__name__)


class PolygonRegion:
    """Represents a 2D polygonal region of interest within the camera view."""

    def __init__(
        self,
        region_id: str,
        name: str,
        polygon_points: Sequence[Tuple[float, float]],
    ) -> None:
        """Initializes a polygonal region.

        Args:
            region_id: Unique string identifier for the region.
            name: Human-readable display name.
            polygon_points: Sequence of (x, y) vertex coordinates. Must have >= 3 points.
        """
        if len(polygon_points) < 3:
            raise ValueError(f"PolygonRegion '{region_id}' requires >= 3 points, got {len(polygon_points)}")

        self.region_id = str(region_id)
        self.name = str(name)
        self.points = np.array(polygon_points, dtype=np.float32)

        # Compute region pixel area using Green's theorem / contour area
        self.pixel_area = float(cv2.contourArea(self.points))
        if self.pixel_area <= 0.0:
            # Fallback for degenerate self-intersecting or clockwise polygon
            self.pixel_area = max(1.0, float(abs(cv2.contourArea(self.points))))

    def contains_point(self, pt: Tuple[float, float]) -> bool:
        """Tests whether a point (x, y) falls inside or on the boundary of the polygon."""
        dist = cv2.pointPolygonTest(self.points, (float(pt[0]), float(pt[1])), measureDist=False)
        return dist >= 0

    def bounding_box(self) -> Tuple[float, float, float, float]:
        """Returns the axis-aligned bounding box (x1, y1, x2, y2) of the region."""
        x_min = float(np.min(self.points[:, 0]))
        y_min = float(np.min(self.points[:, 1]))
        x_max = float(np.max(self.points[:, 0]))
        y_max = float(np.max(self.points[:, 1]))
        return (x_min, y_min, x_max, y_max)


class RegionManager:
    """Manages multiple independent spatial regions and assigns pedestrian observations."""

    def __init__(self, regions: Optional[Sequence[PolygonRegion]] = None) -> None:
        """Initializes the region manager.

        Args:
            regions: Optional initial list of PolygonRegion instances.
        """
        self._regions: Dict[str, PolygonRegion] = {}
        self._seen_track_ids: set[int] = set()
        if regions:
            for r in regions:
                self.add_region(r)

    def reset(self) -> None:
        """Clear accumulated track motion-history state across runs."""
        self._seen_track_ids.clear()

    def add_region(self, region: PolygonRegion) -> None:
        """Registers a region of interest."""
        self._regions[region.region_id] = region

    def get_region(self, region_id: str) -> Optional[PolygonRegion]:
        """Retrieves a registered region by ID."""
        return self._regions.get(region_id)

    @property
    def region_ids(self) -> List[str]:
        """Returns list of registered region IDs."""
        return list(self._regions.keys())

    def measure_regions(
        self,
        tracks: Sequence[Any],
        total_frame_count: int,
        stagnant_speed_thresh_px_s: float = 5.0,
        fps: float = 1.0,
        velocity_valid_track_ids: Optional[set[int]] = None,
    ) -> Dict[str, RegionMeasurement]:
        """Measures pedestrian presence, occupancy, and movement metrics across all regions.

        Distinguishes newly initialized tracks (unavailable velocity) from genuinely
        stationary tracks across consecutive frames so unknown motion is never reported
        as 100% stagnation.
        """
        measurements: Dict[str, RegionMeasurement] = {}
        vel_scale = max(0.1, float(fps))
        frame_seen_ids: set[int] = set()

        for rid, reg in self._regions.items():
            contained_ids: List[int] = []
            contained_boxes: List[Tuple[float, float, float, float]] = []
            contained_speeds: List[float] = []
            contained_velocities: List[Tuple[float, float]] = []
            vel_unavail_count = 0

            for trk in tracks:
                bbox = getattr(trk, "bbox", None)
                if bbox is None or len(bbox) < 4:
                    continue

                # Ground contact estimate: bottom-center of bounding box (cx, y2)
                cx = (bbox[0] + bbox[2]) / 2.0
                y2 = bbox[3]

                if reg.contains_point((cx, y2)):
                    tid = int(getattr(trk, "track_id", -1))
                    contained_ids.append(tid)
                    frame_seen_ids.add(tid)
                    contained_boxes.append((bbox[0], bbox[1], bbox[2], bbox[3]))

                    vel = getattr(trk, "velocity", (0.0, 0.0))
                    raw_vx, raw_vy = float(vel[0]), float(vel[1])
                    if velocity_valid_track_ids is not None:
                        has_vel = tid in velocity_valid_track_ids
                    else:
                        has_vel = (tid in self._seen_track_ids) or (
                            abs(raw_vx) > 1e-9 or abs(raw_vy) > 1e-9
                        )

                    if has_vel:
                        # TrackItem.velocity is px/frame; scale by effective fps to obtain px/s
                        vx, vy = raw_vx * vel_scale, raw_vy * vel_scale
                        speed = float(np.hypot(vx, vy))
                        contained_speeds.append(speed)
                        contained_velocities.append((vx, vy))
                    else:
                        vel_unavail_count += 1

            reg_count = len(contained_ids)
            occ_ratio = float(reg_count / total_frame_count) if total_frame_count > 0 else 0.0

            # Bounding box coverage proxy: sum of pedestrian bbox areas / region pixel area
            sum_bbox_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in contained_boxes)
            bbox_coverage = float(min(1.0, sum_bbox_area / reg.pixel_area)) if reg.pixel_area > 0 else 0.0

            valid_vel_count = len(contained_speeds)
            has_valid_kinematics = valid_vel_count > 0

            if has_valid_kinematics:
                mean_speed = float(np.mean(contained_speeds))
                stagnant_count = sum(1 for s in contained_speeds if s < stagnant_speed_thresh_px_s)
                stagnant_ratio = float(stagnant_count / valid_vel_count)
            else:
                mean_speed = 0.0
                stagnant_ratio = 0.0

            # Dominant flow orientation & counter-flow (requires >= 2 moving velocity vectors)
            counterflow_ratio = 0.0
            flow_order_param = 0.0
            moving_count = 0

            if valid_vel_count >= 2:
                vels = np.array(contained_velocities, dtype=np.float32)
                speeds = np.array(contained_speeds, dtype=np.float32)[:, np.newaxis]
                moving_mask = (speeds > 1e-4).flatten()
                moving_count = int(np.sum(moving_mask))

                if moving_count >= 2:
                    unit_v = vels[moving_mask] / speeds[moving_mask]
                    mean_v_dir = np.mean(unit_v, axis=0)
                    mean_v_norm = float(np.linalg.norm(mean_v_dir))

                    # Flow order parameter: length of mean unit vector
                    flow_order_param = float(min(1.0, mean_v_norm))

                    # Counterflow: moving in opposite half-plane (dot product < -0.2)
                    if mean_v_norm > 0.1:
                        dominant_dir = mean_v_dir / mean_v_norm
                        dots = np.dot(unit_v, dominant_dir)
                        opposing = sum(1 for d in dots if d < -0.2)
                        counterflow_ratio = float(opposing / len(unit_v))
            elif valid_vel_count == 1 and contained_speeds[0] > 1e-4:
                moving_count = 1

            has_valid_directional = moving_count >= 2

            measurements[rid] = RegionMeasurement(
                region_id=rid,
                region_name=reg.name,
                pedestrian_count=reg_count,
                occupancy_ratio=round(occ_ratio, 4),
                bbox_coverage_proxy=round(bbox_coverage, 4),
                status=MeasurementStatus.VALID,
                pedestrian_ids=contained_ids,
                mean_speed_px_s=round(mean_speed, 2),
                stagnant_ratio=round(stagnant_ratio, 4),
                counterflow_ratio=round(counterflow_ratio, 4),
                flow_order_param=round(flow_order_param, 4),
                valid_velocity_count=valid_vel_count,
                velocity_unavailable_count=vel_unavail_count,
                moving_track_count=moving_count,
                has_valid_kinematics=has_valid_kinematics,
                has_valid_directional_flow=has_valid_directional,
            )

        self._seen_track_ids.update(frame_seen_ids)
        return measurements
