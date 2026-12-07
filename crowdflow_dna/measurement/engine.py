"""Unified Measurement Engine for CrowdDNA M3.4.

Coordinates frame-level pedestrian counting, region spatial containment, dual-mode
density estimation, trajectory flow analytics, virtual line crossings, and temporal
sliding-window aggregation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from crowdflow_dna.measurement.counter import PedestrianCounter
from crowdflow_dna.measurement.density import DensityEstimator
from crowdflow_dna.measurement.flow import FlowAnalytics, VirtualCountingLine
from crowdflow_dna.measurement.region import PolygonRegion, RegionManager
from crowdflow_dna.measurement.schemas import (
    DensityMeasurement,
    FrameCountMeasurement,
    LineCrossingEvent,
    MeasurementStatus,
    RegionMeasurement,
    WindowAggregateMeasurement,
)
from crowdflow_dna.measurement.temporal import TemporalWindowAggregator

logger = logging.getLogger(__name__)


class MeasurementEngine:
    """End-to-end crowd measurement and flow intelligence engine."""

    def __init__(
        self,
        fps: float = 25.0,
        image_width: int = 1920,
        image_height: int = 1080,
        regions: Optional[Sequence[PolygonRegion]] = None,
        virtual_lines: Optional[Sequence[VirtualCountingLine]] = None,
        calibrated_homography: Optional[Any] = None,
        calibrated_area_m2: Optional[float] = None,
        calibration_provenance: Optional[str] = None,
        calibration_validator: Optional[Any] = None,
        window_duration_s: float = 3.0,
        velocity_ema_tau_s: float = 0.25,
    ) -> None:
        """Initializes the unified measurement engine.

        Args:
            fps: Video frame rate.
            image_width: Frame width in pixels.
            image_height: Frame height in pixels.
            regions: Sequence of PolygonRegion spatial areas.
            virtual_lines: Sequence of VirtualCountingLine objects.
            calibrated_homography: Optional camera homography matrix.
            calibrated_area_m2: Optional physical ground area in m^2.
            calibration_provenance: Optional calibration audit provenance string.
            calibration_validator: Optional validator object.
            window_duration_s: Temporal sliding window duration in seconds.
        """
        self.fps = max(0.1, float(fps))
        self.image_width = int(image_width)
        self.image_height = int(image_height)

        # Subsystems
        self.counter = PedestrianCounter(fps=self.fps)
        self.region_manager = RegionManager(regions=regions, velocity_ema_tau_s=velocity_ema_tau_s)
        self.density_estimator = DensityEstimator(
            image_width=self.image_width,
            image_height=self.image_height,
            calibrated_homography=calibrated_homography,
            calibrated_area_m2=calibrated_area_m2,
            calibration_provenance=calibration_provenance,
            calibration_validator=calibration_validator,
        )
        self.flow_analytics = FlowAnalytics(fps=self.fps, virtual_lines=virtual_lines)
        self.window_aggregator = TemporalWindowAggregator(
            window_duration_s=window_duration_s,
            fps=self.fps,
        )

        # Rolling window history buffers
        self._window_frame_counts: List[FrameCountMeasurement] = []
        self._window_region_measurements: List[Dict[str, RegionMeasurement]] = []
        self._window_size = int(round(window_duration_s * self.fps))

    def reset(self) -> None:
        """Resets engine state."""
        self.counter.reset()
        self.region_manager.reset()
        self._window_frame_counts.clear()
        self._window_region_measurements.clear()

    def process_frame(
        self,
        frame_index: int,
        detections: Sequence[Tuple[float, float, float, float, float, int]],
        tracks: Sequence[Any],
        timestamp_s: Optional[float] = None,
        is_missing_frame: bool = False,
        density_map_count: Optional[float] = None,
        counting_mode: str = "hybrid",
        velocity_valid_track_ids: Optional[set[int]] = None,
        observation_interval_s: Optional[float] = None,
    ) -> Tuple[
        FrameCountMeasurement,
        Dict[str, RegionMeasurement],
        DensityMeasurement,
        List[LineCrossingEvent],
        Optional[WindowAggregateMeasurement],
    ]:
        """Processes a single video frame through all measurement subsystems.

        Args:
            frame_index: Sequential frame index.
            detections: Bounding box detections (x1, y1, x2, y2, conf, cls).
            tracks: Active track items from multi-object tracker.
            timestamp_s: Optional timestamp in seconds.
            is_missing_frame: True if frame could not be read / was dropped.
            density_map_count: Optional continuous density count from CSRNet.
            counting_mode: Counting strategy ('discrete_tracking', 'standalone_density', or 'hybrid').
            observation_interval_s: Actual elapsed seconds for live velocity and window calculations.

        Returns:
            Tuple of:
            - FrameCountMeasurement
            - Dict of region_id -> RegionMeasurement
            - DensityMeasurement
            - List of LineCrossingEvent
            - WindowAggregateMeasurement (if window buffer is full, else None)
        """
        t_s = float(frame_index / self.fps) if timestamp_s is None else float(timestamp_s)

        # 1. Pedestrian Counting
        count_m = self.counter.count_frame(
            frame_index=frame_index,
            detections=detections,
            tracks=tracks,
            timestamp_s=t_s,
            is_missing_frame=is_missing_frame,
            density_map_count=density_map_count,
            frame_shape=(self.image_width, self.image_height),
            counting_mode=counting_mode,
        )

        # 2. Region Measurements
        if not is_missing_frame:
            reg_m = self.region_manager.measure_regions(
                tracks=tracks,
                total_frame_count=count_m.active_track_count,
                fps=self.fps if observation_interval_s is None else 1.0 / observation_interval_s,
                velocity_valid_track_ids=velocity_valid_track_ids,
            )
        else:
            reg_m = {
                rid: RegionMeasurement(
                    region_id=rid,
                    region_name=getattr(self.region_manager.get_region(rid), "name", rid),
                    pedestrian_count=0,
                    occupancy_ratio=0.0,
                    bbox_coverage_proxy=0.0,
                    status=MeasurementStatus.MISSING_DATA,
                )
                for rid in self.region_manager.region_ids
            }

        # 3. Density Estimation (Mode A Proxy vs Mode B Physical)
        reg_coverages = {rid: rm.bbox_coverage_proxy for rid, rm in reg_m.items()}
        density_m = self.density_estimator.estimate_density(
            frame_index=frame_index,
            tracks=tracks if not is_missing_frame else [],
            region_coverages=reg_coverages,
            timestamp_s=t_s,
        )

        # 4. Flow & Virtual Lines
        if not is_missing_frame:
            crossing_events = self.flow_analytics.update_frame(
                frame_index=frame_index,
                tracks=tracks,
                timestamp_s=t_s,
            )
        else:
            crossing_events = []

        # 5. Buffer into temporal window
        self._window_frame_counts.append(count_m)
        self._window_region_measurements.append(reg_m)

        cutoff = t_s - self.window_aggregator.window_duration_s
        while (
            len(self._window_frame_counts) > self._window_size
            or (
                observation_interval_s is not None and len(self._window_frame_counts) > 1
                and self._window_frame_counts[0].timestamp_s <= cutoff + 1e-8
            )
        ):
            self._window_frame_counts.pop(0)
            self._window_region_measurements.pop(0)

        # Generate window aggregate
        window_agg: Optional[WindowAggregateMeasurement] = None
        if len(self._window_frame_counts) >= max(2, self._window_size // 2):
            line_m = self.flow_analytics.get_line_measurements(
                duration_s=len(self._window_frame_counts) / self.fps
            )
            line_cross_dict = {
                lid: {"in": lm.in_count, "out": lm.out_count, "net": lm.net_flow}
                for lid, lm in line_m.items()
            }
            window_agg = self.window_aggregator.aggregate_window(
                frame_counts=self._window_frame_counts,
                region_measurements=self._window_region_measurements,
                line_crossings=line_cross_dict,
            )

        return count_m, reg_m, density_m, crossing_events, window_agg
