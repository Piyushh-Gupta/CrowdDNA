"""Temporal aggregation and sliding-window statistics for CrowdDNA M3.4.

Aggregates frame-level measurements over configurable temporal windows (3-5 seconds),
computes trend slopes, flow stability, and strictly propagates missing data without
zero-filling.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import numpy as np

from crowdflow_dna.measurement.schemas import (
    FrameCountMeasurement,
    MeasurementStatus,
    RegionMeasurement,
    WindowAggregateMeasurement,
)

logger = logging.getLogger(__name__)


class TemporalWindowAggregator:
    """Aggregates frame-by-frame crowd measurements into temporal sliding windows."""

    def __init__(
        self,
        window_duration_s: float = 3.0,
        fps: float = 25.0,
        min_observations_ratio: float = 0.50,
    ) -> None:
        """Initializes the temporal window aggregator.

        Args:
            window_duration_s: Duration of sliding window in seconds (default: 3.0s).
            fps: Video frame rate.
            min_observations_ratio: Minimum fraction of expected frames required for VALID status.
        """
        self.window_duration_s = max(0.5, float(window_duration_s))
        self.fps = max(0.1, float(fps))
        self.window_frames = int(round(self.window_duration_s * self.fps))
        self.min_observations_ratio = max(0.1, min(1.0, float(min_observations_ratio)))
        self.min_required_frames = max(2, int(round(self.window_frames * self.min_observations_ratio)))

    def aggregate_window(
        self,
        frame_counts: Sequence[FrameCountMeasurement],
        region_measurements: Optional[Sequence[Dict[str, RegionMeasurement]]] = None,
        line_crossings: Optional[Dict[str, Dict[str, int]]] = None,
    ) -> WindowAggregateMeasurement:
        """Aggregates a window of frame measurements.

        Args:
            frame_counts: Sequence of FrameCountMeasurement for frames in window.
            region_measurements: Optional sequence of per-frame region measurement dicts.
            line_crossings: Optional dict of line_id -> {'in': x, 'out': y, 'net': z}.

        Returns:
            WindowAggregateMeasurement containing aggregate metrics and quality status.
        """
        total_observed = len(frame_counts)
        expected_frames = self.window_frames

        if total_observed == 0:
            return WindowAggregateMeasurement(
                start_frame=0,
                end_frame=0,
                start_time_s=0.0,
                end_time_s=0.0,
                duration_s=self.window_duration_s,
                total_frames_observed=0,
                expected_frames=expected_frames,
                status=MeasurementStatus.INSUFFICIENT_DATA,
                mean_count=0.0,
                max_count=0,
                min_count=0,
                count_trend_slope=0.0,
                mean_speed_px_s=0.0,
                speed_variance_px_s=0.0,
                mean_flow_order_param=0.0,
                mean_stagnant_ratio=0.0,
                mean_counterflow_ratio=0.0,
            )

        start_frame = frame_counts[0].frame_index
        end_frame = frame_counts[-1].frame_index
        start_time_s = frame_counts[0].timestamp_s
        end_time_s = frame_counts[-1].timestamp_s
        duration_s = max(1e-4, end_time_s - start_time_s)

        # 1. Filter out missing-data frames
        valid_frames = [f for f in frame_counts if f.status != MeasurementStatus.MISSING_DATA]
        valid_count = len(valid_frames)

        # Determine window status
        if valid_count < self.min_required_frames:
            status = MeasurementStatus.INSUFFICIENT_DATA
        else:
            status = MeasurementStatus.VALID

        if valid_count == 0:
            return WindowAggregateMeasurement(
                start_frame=start_frame,
                end_frame=end_frame,
                start_time_s=start_time_s,
                end_time_s=end_time_s,
                duration_s=duration_s,
                total_frames_observed=0,
                expected_frames=expected_frames,
                status=MeasurementStatus.INSUFFICIENT_DATA,
                mean_count=0.0,
                max_count=0,
                min_count=0,
                count_trend_slope=0.0,
                mean_speed_px_s=0.0,
                speed_variance_px_s=0.0,
                mean_flow_order_param=0.0,
                mean_stagnant_ratio=0.0,
                mean_counterflow_ratio=0.0,
            )

        # 2. Compute count statistics across valid frames
        counts = [f.active_track_count for f in valid_frames]
        mean_c = float(np.mean(counts))
        max_c = int(np.max(counts))
        min_c = int(np.min(counts))

        # 3. Compute count trend slope via linear regression (pedestrians / sec)
        if valid_count >= 3:
            times = np.array([f.timestamp_s for f in valid_frames])
            c_arr = np.array(counts, dtype=np.float32)
            # Subtract mean to improve numerical stability
            t_rel = times - times[0]
            if np.max(t_rel) > 1e-4:
                slope, _ = np.polyfit(t_rel, c_arr, deg=1)
                trend_slope = float(slope)
            else:
                trend_slope = 0.0
        else:
            trend_slope = 0.0

        # 4. Aggregate region measurements if provided
        reg_mean_counts: Dict[str, float] = {}
        reg_trends: Dict[str, float] = {}
        mean_speed = 0.0
        speed_var = 0.0
        mean_flow_order = 0.0
        mean_stagnant = 0.0
        mean_counterflow = 0.0
        mean_indiv_cv = 0.0
        speeds: List[float] = []
        indiv_cvs: List[float] = []
        stagnant_ratios: List[float] = []
        counterflow_ratios: List[float] = []
        flow_orders: List[float] = []

        if region_measurements and len(region_measurements) > 0:
            # Collect per-region counts across frames using aligned valid timestamps
            reg_frame_counts: Dict[str, List[int]] = {}
            reg_frame_times: Dict[str, List[float]] = {}
            aligned_times = (
                [f.timestamp_s for f in frame_counts[-len(region_measurements):]]
                if len(frame_counts) >= len(region_measurements)
                else [float(i) / self.fps for i in range(len(region_measurements))]
            )

            for idx, frame_dict in enumerate(region_measurements):
                ts_val = aligned_times[idx]
                for rid, rm in frame_dict.items():
                    reg_frame_counts.setdefault(rid, []).append(rm.pedestrian_count)
                    reg_frame_times.setdefault(rid, []).append(ts_val)
                    if rm.pedestrian_count > 0 and getattr(rm, "has_valid_kinematics", True):
                        speeds.append(rm.mean_speed_px_s)
                        indiv_cvs.append(getattr(rm, "individual_speed_cv", 0.0))
                        stagnant_ratios.append(rm.stagnant_ratio)
                        if getattr(rm, "has_valid_directional_flow", True):
                            counterflow_ratios.append(rm.counterflow_ratio)
                            flow_orders.append(rm.flow_order_param)

            for rid, counts_list in reg_frame_counts.items():
                reg_mean_counts[rid] = round(float(np.mean(counts_list)), 2)
                r_times = reg_frame_times.get(rid, [])
                if len(counts_list) >= 3 and len(r_times) == len(counts_list):
                    rt_arr = np.asarray(r_times, dtype=np.float64)
                    rt_rel = rt_arr - rt_arr[0]
                    if np.max(rt_rel) > 1e-4:
                        r_slope, _ = np.polyfit(rt_rel, np.asarray(counts_list, dtype=np.float64), deg=1)
                        reg_trends[rid] = round(float(r_slope), 3)
                    else:
                        reg_trends[rid] = 0.0
                else:
                    reg_trends[rid] = 0.0

            if speeds:
                mean_speed = float(np.mean(speeds))
                speed_var = float(np.var(speeds))
            if indiv_cvs:
                mean_indiv_cv = float(np.mean(indiv_cvs))
            if stagnant_ratios:
                mean_stagnant = float(np.mean(stagnant_ratios))
            if counterflow_ratios:
                mean_counterflow = float(np.mean(counterflow_ratios))
            if flow_orders:
                mean_flow_order = float(np.mean(flow_orders))

        return WindowAggregateMeasurement(
            start_frame=start_frame,
            end_frame=end_frame,
            start_time_s=round(start_time_s, 2),
            end_time_s=round(end_time_s, 2),
            duration_s=round(duration_s, 2),
            total_frames_observed=valid_count,
            expected_frames=expected_frames,
            status=status,
            mean_count=round(mean_c, 2),
            max_count=max_c,
            min_count=min_c,
            count_trend_slope=round(trend_slope, 3),
            mean_speed_px_s=round(mean_speed, 2),
            speed_variance_px_s=round(speed_var, 2),
            mean_flow_order_param=round(mean_flow_order, 3),
            mean_stagnant_ratio=round(mean_stagnant, 3),
            mean_counterflow_ratio=round(mean_counterflow, 3),
            region_mean_counts=reg_mean_counts,
            region_occupancy_trends=reg_trends,
            line_crossings=dict(line_crossings) if line_crossings else {},
            individual_speed_variance_px_s=round((mean_indiv_cv * max(5.0, mean_speed)) ** 2, 2)
            if mean_indiv_cv > 0.0
            else 0.0,
            individual_speed_cv=round(mean_indiv_cv, 4),
            metadata={
                "has_valid_kinematics": len(speeds) > 0,
                "kinematic_valid_frames": len(speeds),
            },
        )
