"""Macroscopic crowd feature extraction module for conventional ML and baseline models.

Extracts an engineered 12-dimensional feature vector from a temporal sliding
window of pedestrian tracking states:
- Density metrics: mean/max count, metric density or occupancy proxy, nearest neighbor distance
- Kinematic metrics: mean speed, min speed, speed variance, velocity divergence, flow order parameter
- Temporal dynamics: density delta, speed delta over time
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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
class MacroCrowdFeatures:
    """Container for the 12 macroscopic crowd summary features."""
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

    def to_array(self) -> np.ndarray:
        """Converts features to a 1D NumPy float32 array of shape (12,)."""
        return np.array(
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


class CrowdFeatureExtractor:
    """Extracts macroscopic summary features from a temporal window of frames."""

    def __init__(
        self,
        measurement_area_m2: float = 100.0,
        proximity_radius: float = 2.0,
        dt: float = 0.1,
    ) -> None:
        """Initializes the extractor.

        Args:
            measurement_area_m2: Calibrated observation area in square meters.
            proximity_radius: Neighbor distance threshold in meters.
            dt: Time difference in seconds between sampled frames.
        """
        self.measurement_area_m2 = max(1.0, measurement_area_m2)
        self.proximity_radius = max(0.1, proximity_radius)
        self.dt = max(1e-4, dt)

    def extract_from_window(
        self,
        positions_window: Sequence[np.ndarray],
        velocities_window: Sequence[np.ndarray],
        is_metric_calibrated: bool = True,
    ) -> MacroCrowdFeatures:
        """Extracts the 12 macroscopic features from a sequence of frames.

        Args:
            positions_window: List of (N_t, 2) arrays of agent coordinates.
            velocities_window: List of (N_t, 2) arrays of agent velocities.
            is_metric_calibrated: Whether coordinates are in physical meters.

        Returns:
            MacroCrowdFeatures dataclass instance.
        """
        W = len(positions_window)
        if W == 0:
            return self._empty_features()

        counts = [len(pos) for pos in positions_window]
        mean_count = float(np.mean(counts))
        max_count = float(np.max(counts))

        # Density
        if is_metric_calibrated:
            densities = [c / self.measurement_area_m2 for c in counts]
            mean_density = float(np.mean(densities))
        else:
            # Uncalibrated: Never produce synthetic ped/m^2 values.
            # Physical metric density is strictly 0.0 / unavailable in pixel mode.
            densities = [0.0 for _ in counts]
            mean_density = 0.0

        all_speeds: list[float] = []
        all_order_params: list[float] = []
        all_divergences: list[float] = []
        all_nndists: list[float] = []
        all_edge_densities: list[float] = []
        per_frame_mean_speeds: list[float] = []

        for t in range(W):
            pos_t = positions_window[t]
            vel_t = velocities_window[t]
            N_t = len(pos_t)

            if N_t == 0:
                per_frame_mean_speeds.append(0.0)
                continue

            speeds_t = np.linalg.norm(vel_t, axis=1)
            all_speeds.extend(speeds_t.tolist())
            per_frame_mean_speeds.append(float(np.mean(speeds_t)))

            # Flow order parameter: Phi = 1/N * ||sum(v_hat)||
            if N_t >= 1:
                norms = speeds_t[:, np.newaxis]
                nonzero = (norms > 1e-6).flatten()
                if np.any(nonzero):
                    unit_v = vel_t[nonzero] / norms[nonzero]
                    sum_v = np.sum(unit_v, axis=0)
                    phi = float(np.linalg.norm(sum_v) / len(unit_v))
                else:
                    phi = 0.0
                all_order_params.append(phi)

            # Pairwise metrics (Divergence, Nearest Neighbor, Edge density)
            if N_t >= 2:
                diff = pos_t[:, np.newaxis, :] - pos_t[np.newaxis, :, :]
                sq_dist = (diff ** 2).sum(axis=2)
                np.fill_diagonal(sq_dist, np.inf)

                dists = np.sqrt(sq_dist)
                nndist = np.min(dists, axis=1)
                all_nndists.extend(nndist.tolist())

                within_rad = dists <= self.proximity_radius
                actual_edges = int(within_rad.sum() // 2)
                possible_edges = N_t * (N_t - 1) // 2
                edge_density = float(actual_edges / possible_edges) if possible_edges > 0 else 0.0
                all_edge_densities.append(edge_density)

                # Velocity divergence
                nonzero_mask = speeds_t > 1e-6
                if np.sum(nonzero_mask) >= 2:
                    unit_vels = vel_t[nonzero_mask] / speeds_t[nonzero_mask, np.newaxis]
                    cos_sim = unit_vels @ unit_vels.T
                    i_upper, j_upper = np.triu_indices(len(unit_vels), k=1)
                    pairwise_dissimilarity = 1.0 - cos_sim[i_upper, j_upper]
                    all_divergences.append(float(np.mean(pairwise_dissimilarity)))

        mean_speed = float(np.mean(all_speeds)) if all_speeds else 0.0
        min_speed = float(np.percentile(all_speeds, 5)) if all_speeds else 0.0
        speed_variance = float(np.var(all_speeds)) if all_speeds else 0.0
        flow_order = float(np.mean(all_order_params)) if all_order_params else 1.0
        divergence = float(np.mean(all_divergences)) if all_divergences else 0.0
        mean_nn = float(np.mean(all_nndists)) if all_nndists else self.proximity_radius
        edge_dens = float(np.mean(all_edge_densities)) if all_edge_densities else 0.0

        # Slopes over window (Delta / Delta t)
        total_dt = max(1e-4, (W - 1) * self.dt)
        delta_density = float((densities[-1] - densities[0]) / total_dt)
        delta_speed = float((per_frame_mean_speeds[-1] - per_frame_mean_speeds[0]) / total_dt)

        return MacroCrowdFeatures(
            mean_pedestrian_count=mean_count,
            max_pedestrian_count=max_count,
            estimated_density_m2=mean_density,
            mean_speed=mean_speed,
            min_speed=min_speed,
            speed_variance=speed_variance,
            flow_order_parameter=flow_order,
            velocity_divergence=divergence,
            mean_nearest_neighbor_dist=mean_nn,
            edge_density=edge_dens,
            delta_density_dt=delta_density,
            delta_speed_dt=delta_speed,
        )

    def _empty_features(self) -> MacroCrowdFeatures:
        return MacroCrowdFeatures(
            mean_pedestrian_count=0.0,
            max_pedestrian_count=0.0,
            estimated_density_m2=0.0,
            mean_speed=0.0,
            min_speed=0.0,
            speed_variance=0.0,
            flow_order_parameter=1.0,
            velocity_divergence=0.0,
            mean_nearest_neighbor_dist=self.proximity_radius,
            edge_density=0.0,
            delta_density_dt=0.0,
            delta_speed_dt=0.0,
        )
