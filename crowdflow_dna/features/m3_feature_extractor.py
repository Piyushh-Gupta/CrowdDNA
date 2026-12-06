"""Milestone M3 — Canonical Macroscopic Crowd Feature Extractor.

Extracts a versioned 12-dimensional summary feature vector from a temporal sliding
window (W = 10 frames) of pedestrian tracking states matching FEATURE_CONTRACT.md:
- 0: mean_pedestrian_count
- 1: max_pedestrian_count
- 2: estimated_density_m2
- 3: mean_speed
- 4: min_speed
- 5: speed_variance
- 6: flow_order_parameter
- 7: velocity_divergence
- 8: mean_nearest_neighbor_dist
- 9: edge_density
- 10: delta_density_dt
- 11: delta_speed_dt

Guarantees:
- Handles zero-pedestrian empty scenes deterministically (all fields 0.0).
- Handles uncalibrated feeds gracefully (densities = 0.0, speeds/distances normalized).
- Handles missing detections and variable agent counts across frames.
- Never emits NaN or Inf values.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

FEATURE_NAMES: list[str] = [
    "mean_pedestrian_count",
    "max_pedestrian_count",
    "estimated_density_m2",
    "mean_speed",
    "min_speed",
    "speed_variance",
    "flow_order_parameter",
    "velocity_divergence",
    "mean_nearest_neighbor_dist",
    "edge_density",
    "delta_density_dt",
    "delta_speed_dt",
]


@dataclass(frozen=True)
class M3CrowdFeatures:
    """Canonical 12-dimensional macroscopic feature vector container."""

    mean_pedestrian_count: float
    max_pedestrian_count: float
    estimated_density_m2: float
    mean_speed: float
    min_speed: float
    speed_variance: float
    flow_order_parameter: float
    velocity_divergence: float
    mean_nearest_neighbor_dist: float
    edge_density: float
    delta_density_dt: float
    delta_speed_dt: float
    is_metric_calibrated: bool = True

    def to_array(self) -> np.ndarray:
        """Converts features to a 1D NumPy float32 array of shape (12,).

        Guarantees no NaN or Inf values exist in output.
        """
        arr = np.array(
            [
                self.mean_pedestrian_count,
                self.max_pedestrian_count,
                self.estimated_density_m2,
                self.mean_speed,
                self.min_speed,
                self.speed_variance,
                self.flow_order_parameter,
                self.velocity_divergence,
                self.mean_nearest_neighbor_dist,
                self.edge_density,
                self.delta_density_dt,
                self.delta_speed_dt,
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class M3FeatureExtractor:
    """Canonical M3 feature extractor implementing the 12D Feature Contract."""

    def __init__(
        self,
        measurement_area_m2: float = 100.0,
        proximity_radius_m: float = 2.0,
        uncalibrated_proximity_ratio: float = 0.1,
        image_width: float = 1920.0,
        image_height: float = 1080.0,
        dt: float = 0.1,
    ) -> None:
        """Initializes the M3 feature extractor.

        Args:
            measurement_area_m2: Calibrated physical observation area in square meters.
            proximity_radius_m: Physical proximity threshold in meters (default 2.0m).
            uncalibrated_proximity_ratio: Proximity threshold as a ratio of image diagonal.
            image_width: Default image width for uncalibrated normalization.
            image_height: Default image height for uncalibrated normalization.
            dt: Time difference in seconds between sampled frames (e.g. 1/fps).
        """
        self.measurement_area_m2 = max(1e-3, float(measurement_area_m2))
        self.proximity_radius_m = max(1e-3, float(proximity_radius_m))
        self.uncalibrated_proximity_ratio = max(1e-3, float(uncalibrated_proximity_ratio))
        self.image_width = max(1.0, float(image_width))
        self.image_height = max(1.0, float(image_height))
        self.image_diagonal = math.hypot(self.image_width, self.image_height)
        self.dt = max(1e-5, float(dt))

    def extract_from_window(
        self,
        positions_window: Sequence[np.ndarray | None],
        velocities_window: Sequence[np.ndarray | None],
        is_metric_calibrated: bool = True,
    ) -> M3CrowdFeatures:
        """Extracts the 12D feature vector from a temporal sliding window.

        Args:
            positions_window: Sequence of length W containing (N_t, 2) arrays of
                pedestrian coordinates (in meters if calibrated, in pixels if uncalibrated).
            velocities_window: Sequence of length W containing (N_t, 2) arrays of
                pedestrian velocity vectors (m/s if calibrated, px/s if uncalibrated).
            is_metric_calibrated: Whether coordinates and velocities are in physical metric units.

        Returns:
            M3CrowdFeatures dataclass containing the 12 features and calibration metadata.
        """
        W = len(positions_window)
        if W == 0:
            return self._empty_features(is_metric_calibrated=is_metric_calibrated)

        # Normalize and sanitize frame inputs (handle None or missing frames)
        clean_positions: list[np.ndarray] = []
        clean_velocities: list[np.ndarray] = []

        for t in range(W):
            pos_t = positions_window[t]
            vel_t = velocities_window[t] if t < len(velocities_window) else None

            if pos_t is None or len(pos_t) == 0:
                clean_positions.append(np.empty((0, 2), dtype=np.float32))
            else:
                arr_p = np.asarray(pos_t, dtype=np.float32)
                clean_positions.append(arr_p if arr_p.ndim == 2 and arr_p.shape[1] >= 2 else np.empty((0, 2), dtype=np.float32))

            if vel_t is None or len(vel_t) == 0:
                clean_velocities.append(np.empty((0, 2), dtype=np.float32))
            else:
                arr_v = np.asarray(vel_t, dtype=np.float32)
                clean_velocities.append(arr_v if arr_v.ndim == 2 and arr_v.shape[1] >= 2 else np.empty((0, 2), dtype=np.float32))

        counts = [len(p) for p in clean_positions]
        total_detections = sum(counts)

        if total_detections == 0:
            return self._empty_features(is_metric_calibrated=is_metric_calibrated)

        mean_count = float(np.mean(counts))
        max_count = float(np.max(counts))

        # Density calculation
        if is_metric_calibrated:
            densities = [c / self.measurement_area_m2 for c in counts]
            mean_density = float(np.mean(densities))
        else:
            densities = [0.0 for _ in counts]
            mean_density = 0.0

        all_speeds: list[float] = []
        per_frame_mean_speeds: list[float] = []
        all_order_params: list[float] = []
        all_divergences: list[float] = []
        all_nndists: list[float] = []
        all_edge_densities: list[float] = []

        # Effective proximity threshold
        proximity_threshold = (
            self.proximity_radius_m
            if is_metric_calibrated
            else self.uncalibrated_proximity_ratio * self.image_diagonal
        )

        for t in range(W):
            pos_t = clean_positions[t]
            vel_t = clean_velocities[t]
            N_t = len(pos_t)

            if N_t == 0:
                per_frame_mean_speeds.append(0.0)
                continue

            # Speed calculation
            if len(vel_t) == N_t and N_t > 0:
                speeds_t = np.linalg.norm(vel_t[:, :2], axis=1)
                if not is_metric_calibrated:
                    # Normalize pixel speed by image diagonal
                    speeds_t = speeds_t / max(1.0, self.image_diagonal)
            else:
                speeds_t = np.zeros(N_t, dtype=np.float32)

            all_speeds.extend(speeds_t.tolist())
            per_frame_mean_speeds.append(float(np.mean(speeds_t)))

            # Flow order parameter: Phi = 1/N * ||sum(v_hat)||
            if N_t == 1:
                all_order_params.append(1.0)
            elif N_t > 1 and len(vel_t) == N_t:
                norms = speeds_t[:, np.newaxis]
                nonzero = (norms > 1e-6).flatten()
                if np.any(nonzero):
                    unit_v = vel_t[nonzero, :2] / norms[nonzero]
                    sum_v = np.sum(unit_v, axis=0)
                    phi = float(np.linalg.norm(sum_v) / len(unit_v))
                    all_order_params.append(min(1.0, max(0.0, phi)))
                else:
                    all_order_params.append(0.0)

            # Pairwise metrics (divergence, nearest neighbor, edge density)
            if N_t >= 2:
                # Pairwise spatial distances
                diff = pos_t[:, np.newaxis, :2] - pos_t[np.newaxis, :, :2]
                sq_dist = (diff ** 2).sum(axis=2)
                np.fill_diagonal(sq_dist, np.inf)

                dists = np.sqrt(sq_dist)
                nndist = np.min(dists, axis=1)
                if not is_metric_calibrated:
                    # Normalized distance [0, sqrt(2)]
                    nndist = nndist / max(1.0, self.image_diagonal)
                all_nndists.extend(nndist.tolist())

                within_rad = dists <= proximity_threshold
                actual_edges = int(within_rad.sum() // 2)
                possible_edges = N_t * (N_t - 1) // 2
                edge_dens = float(actual_edges / possible_edges) if possible_edges > 0 else 0.0
                all_edge_densities.append(edge_dens)

                # Pairwise velocity divergence
                nonzero_mask = speeds_t > 1e-6
                if np.sum(nonzero_mask) >= 2:
                    unit_vels = vel_t[nonzero_mask, :2] / speeds_t[nonzero_mask, np.newaxis]
                    cos_sim = np.clip(unit_vels @ unit_vels.T, -1.0, 1.0)
                    i_upper, j_upper = np.triu_indices(len(unit_vels), k=1)
                    pairwise_dissimilarity = 1.0 - cos_sim[i_upper, j_upper]
                    all_divergences.append(float(np.mean(pairwise_dissimilarity)))

        mean_speed = float(np.mean(all_speeds)) if all_speeds else 0.0
        min_speed = float(np.percentile(all_speeds, 5)) if all_speeds else 0.0
        speed_var = float(np.var(all_speeds)) if all_speeds else 0.0
        flow_order = float(np.mean(all_order_params)) if all_order_params else 0.0
        divergence = float(np.mean(all_divergences)) if all_divergences else 0.0
        mean_nn = float(np.mean(all_nndists)) if all_nndists else 0.0
        edge_density = float(np.mean(all_edge_densities)) if all_edge_densities else 0.0

        # Temporal derivatives over sliding window
        total_dt = max(1e-4, (W - 1) * self.dt)
        if is_metric_calibrated:
            delta_density = float((densities[-1] - densities[0]) / total_dt)
        else:
            delta_density = 0.0

        if len(per_frame_mean_speeds) >= 2:
            delta_speed = float((per_frame_mean_speeds[-1] - per_frame_mean_speeds[0]) / total_dt)
        else:
            delta_speed = 0.0

        return M3CrowdFeatures(
            mean_pedestrian_count=mean_count,
            max_pedestrian_count=max_count,
            estimated_density_m2=mean_density,
            mean_speed=mean_speed,
            min_speed=min_speed,
            speed_variance=speed_var,
            flow_order_parameter=flow_order,
            velocity_divergence=divergence,
            mean_nearest_neighbor_dist=mean_nn,
            edge_density=edge_density,
            delta_density_dt=delta_density,
            delta_speed_dt=delta_speed,
            is_metric_calibrated=is_metric_calibrated,
        )

    def _empty_features(self, is_metric_calibrated: bool = True) -> M3CrowdFeatures:
        """Deterministic zero-pedestrian empty scene output."""
        return M3CrowdFeatures(
            mean_pedestrian_count=0.0,
            max_pedestrian_count=0.0,
            estimated_density_m2=0.0,
            mean_speed=0.0,
            min_speed=0.0,
            speed_variance=0.0,
            flow_order_parameter=0.0,
            velocity_divergence=0.0,
            mean_nearest_neighbor_dist=0.0,
            edge_density=0.0,
            delta_density_dt=0.0,
            delta_speed_dt=0.0,
            is_metric_calibrated=is_metric_calibrated,
        )
