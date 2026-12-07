"""Region of Interest (ROI) management and spatial crowd measurement.

Supports configurable polygon regions, point-in-polygon containment using
pedestrian ground-contact points, region occupancy ratios, bounding-box
coverage proxies, and accumulation trends.
"""

from __future__ import annotations

import logging
import math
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


def _compute_union_coverage(
    reg: PolygonRegion,
    boxes: Sequence[Tuple[float, float, float, float]],
    grid_scale: float = 0.25,
) -> float:
    """Compute non-overlapping bounding-box union coverage ratio inside ``reg``."""
    if not boxes or reg.pixel_area <= 0.0:
        return 0.0
    rx1, ry1, rx2, ry2 = reg.bounding_box()
    bw = max(1.0, rx2 - rx1)
    bh = max(1.0, ry2 - ry1)
    gw = max(8, min(640, int(round(bw * grid_scale))))
    gh = max(8, min(480, int(round(bh * grid_scale))))
    sx = gw / bw
    sy = gh / bh

    # Rasterize polygon mask on downsampled ROI grid
    poly_mask = np.zeros((gh, gw), dtype=np.uint8)
    scaled_pts = np.column_stack(
        [
            np.clip((reg.points[:, 0] - rx1) * sx, 0, gw - 1),
            np.clip((reg.points[:, 1] - ry1) * sy, 0, gh - 1),
        ]
    ).astype(np.int32)
    cv2.fillPoly(poly_mask, [scaled_pts], 1)
    poly_pixels = int(np.sum(poly_mask))
    if poly_pixels <= 0:
        return 0.0

    occ_mask = np.zeros((gh, gw), dtype=np.uint8)
    for bx1, by1, bx2, by2 in boxes:
        gx1 = max(0, int(np.floor((bx1 - rx1) * sx)))
        gy1 = max(0, int(np.floor((by1 - ry1) * sy)))
        gx2 = min(gw, int(np.ceil((bx2 - rx1) * sx)))
        gy2 = min(gh, int(np.ceil((by2 - ry1) * sy)))
        if gx2 > gx1 and gy2 > gy1:
            occ_mask[gy1:gy2, gx1:gx2] = 1

    covered_pixels = int(np.sum((occ_mask & poly_mask) > 0))
    return float(min(1.0, max(0.0, covered_pixels / poly_pixels)))


class RegionManager:
    """Manages multiple independent spatial regions and assigns pedestrian observations."""

    def __init__(
        self,
        regions: Optional[Sequence[PolygonRegion]] = None,
        velocity_ema_tau_s: float = 0.25,
    ) -> None:
        """Initializes the region manager.

        Args:
            regions: Optional initial list of PolygonRegion instances.
            velocity_ema_tau_s: Physical EMA smoothing time constant (seconds) for per-track
                velocities; suppresses high-frequency localization jitter without distorting step latency.
        """
        self._regions: Dict[str, PolygonRegion] = {}
        self._seen_track_ids: set[int] = set()
        self._track_vel_ema: Dict[int, Tuple[float, float]] = {}
        self.velocity_ema_tau_s = max(0.0, float(velocity_ema_tau_s))
        if regions:
            for r in regions:
                self.add_region(r)

    def reset(self) -> None:
        """Clear accumulated track motion-history state across runs."""
        self._seen_track_ids.clear()
        self._track_vel_ema.clear()

    def prune_live_history(self, retained_ids: set[int]) -> None:
        """Retain motion history only for tracks that can still be associated."""
        self._seen_track_ids.intersection_update(retained_ids)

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
        dt_s = 1.0 / vel_scale
        ema_alpha = (
            (1.0 - math.exp(-dt_s / self.velocity_ema_tau_s))
            if self.velocity_ema_tau_s > 1e-6
            else 1.0
        )
        moving_speed_thresh = max(1e-4, float(stagnant_speed_thresh_px_s))

        # Update smoothed per-track velocities once per frame for valid tracks
        frame_smoothed_vel: Dict[int, Tuple[float, float]] = {}
        frame_seen_ids: set[int] = set()
        for trk in tracks:
            tid = int(getattr(trk, "track_id", -1))
            frame_seen_ids.add(tid)
            vel = getattr(trk, "velocity", (0.0, 0.0))
            raw_vx, raw_vy = float(vel[0]), float(vel[1])
            if velocity_valid_track_ids is not None:
                has_vel = tid in velocity_valid_track_ids
            else:
                has_vel = (tid in self._seen_track_ids) or (
                    abs(raw_vx) > 1e-9 or abs(raw_vy) > 1e-9
                )
            if not has_vel:
                continue
            vx_s, vy_s = raw_vx * vel_scale, raw_vy * vel_scale
            if tid in self._track_vel_ema and self.velocity_ema_tau_s > 1e-6:
                pvx, pvy = self._track_vel_ema[tid]
                svx = ema_alpha * vx_s + (1.0 - ema_alpha) * pvx
                svy = ema_alpha * vy_s + (1.0 - ema_alpha) * pvy
            else:
                svx, svy = vx_s, vy_s
            frame_smoothed_vel[tid] = (svx, svy)

        for tid, sv in frame_smoothed_vel.items():
            self._track_vel_ema[tid] = sv
        # Prune vanished tracks so _track_vel_ema remains O(active_tracks)
        for stale_id in [k for k in self._track_vel_ema if k not in frame_seen_ids]:
            del self._track_vel_ema[stale_id]

        for rid, reg in self._regions.items():
            contained_ids: List[int] = []
            contained_boxes: List[Tuple[float, float, float, float]] = []
            contained_feet: List[Tuple[float, float]] = []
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
                    contained_boxes.append((bbox[0], bbox[1], bbox[2], bbox[3]))

                    if tid in frame_smoothed_vel:
                        vx, vy = frame_smoothed_vel[tid]
                        speed = float(np.hypot(vx, vy))
                        contained_speeds.append(speed)
                        contained_velocities.append((vx, vy))
                        contained_feet.append((cx, y2))
                    else:
                        vel_unavail_count += 1

            reg_count = len(contained_ids)
            occ_ratio = float(reg_count / total_frame_count) if total_frame_count > 0 else 0.0

            # Bounding box coverage proxy: sum of pedestrian bbox areas / region pixel area
            sum_bbox_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in contained_boxes)
            bbox_coverage = float(min(1.0, sum_bbox_area / reg.pixel_area)) if reg.pixel_area > 0 else 0.0
            bbox_union_coverage = _compute_union_coverage(reg, contained_boxes)

            valid_vel_count = len(contained_speeds)
            has_valid_kinematics = valid_vel_count > 0

            if has_valid_kinematics:
                mean_speed = float(np.mean(contained_speeds))
                std_speed = float(np.std(contained_speeds))
                indiv_speed_cv = float(min(2.0, std_speed / max(5.0, mean_speed)))
                stagnant_count = sum(1 for s in contained_speeds if s < stagnant_speed_thresh_px_s)
                stagnant_ratio = float(stagnant_count / valid_vel_count)
            else:
                mean_speed = 0.0
                indiv_speed_cv = 0.0
                stagnant_ratio = 0.0

            # Dominant flow orientation & counter-flow (requires >= 2 moving velocity vectors)
            counterflow_ratio = 0.0
            flow_order_param = 0.0
            axial_order_param = 0.0
            spatial_div = 0.0
            moving_count = 0

            if valid_vel_count >= 2:
                vels = np.array(contained_velocities, dtype=np.float32)
                speeds = np.array(contained_speeds, dtype=np.float32)[:, np.newaxis]
                moving_mask = (speeds >= moving_speed_thresh).flatten()
                moving_count = int(np.sum(moving_mask))

                if moving_count >= 2:
                    unit_v = vels[moving_mask] / speeds[moving_mask]
                    mean_v_dir = np.mean(unit_v, axis=0)
                    mean_v_norm = float(np.linalg.norm(mean_v_dir))

                    # Polar flow order parameter: length of mean unit vector
                    flow_order_param = float(min(1.0, mean_v_norm))

                    # Axial (nematic) order parameter: ||mean(cos 2*theta, sin 2*theta)||
                    angles = np.arctan2(unit_v[:, 1], unit_v[:, 0])
                    axial_vec = np.array([np.mean(np.cos(2.0 * angles)), np.mean(np.sin(2.0 * angles))])
                    axial_order_param = float(min(1.0, np.linalg.norm(axial_vec)))

                    # Counterflow: moving in opposite half-plane (dot product < -0.2)
                    if mean_v_norm > 0.1:
                        dominant_dir = mean_v_dir / mean_v_norm
                        dots = np.dot(unit_v, dominant_dir)
                        opposing = sum(1 for d in dots if d < -0.2)
                        counterflow_ratio = float(opposing / len(unit_v))

                    if moving_count >= 4 and len(contained_feet) == len(contained_velocities):
                        pos_arr = np.asarray(contained_feet, dtype=np.float64)[moving_mask]
                        vel_arr = vels[moving_mask].astype(np.float64)
                        centroid = np.mean(pos_arr, axis=0)
                        rel = pos_arr - centroid
                        mean_r_sq = float(np.mean(np.sum(rel ** 2, axis=1)))
                        if mean_r_sq > 1e-3:
                            spatial_div = float(np.sum(rel * vel_arr) / (len(pos_arr) * mean_r_sq))
            elif valid_vel_count == 1 and contained_speeds[0] >= moving_speed_thresh:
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
                bbox_union_coverage_proxy=round(bbox_union_coverage, 4),
                axial_order_param=round(axial_order_param, 4),
                spatial_divergence_per_s=round(spatial_div, 5),
                individual_speed_cv=round(indiv_speed_cv, 4),
            )

        self._seen_track_ids.update(frame_seen_ids)
        return measurements
