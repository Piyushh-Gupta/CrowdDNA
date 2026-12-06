"""Risk timeline module for CrowdFlow DNA.

Accumulates per-frame risk predictions across the lifetime of a video
and exposes them as a structured list consumed by the UI and API.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, List, Optional

from crowdflow_dna.schemas import PredictionScope, PredictionStatus, RiskPrediction

logger = logging.getLogger(__name__)


@dataclass
class TimelineEntry:
    """A single frame's risk state in the processed video.

    Attributes:
        frame_index: Zero-based index of the video frame.
        predictions: Risk predictions for this frame. May be an empty list.
        status: Machine-readable status (AVAILABLE, INSUFFICIENT_DATA, etc.)
        scope: Prediction scope (SCENE, REGION, TRACK)
        density_ped_m2: Continuous physical density (ped/m^2)
        mean_speed_mps: Continuous mean flow speed (m/s)
        pedestrian_count: Active raw detection count.
        active_tracks: Active persistent track count.
        unique_identities: Cumulative unique pedestrian IDs to date.
        bbox_coverage_proxy: Image-space bounding box coverage ratio.
        flow_order_param: Global flow alignment order parameter [0, 1].
        stagnant_ratio: Fraction moving below stagnation velocity.
        counterflow_ratio: Fraction moving anti-parallel to dominant flow.
        density_mode: Density calculation mode ("IMAGE_PROXY" or "PHYSICAL").
        region_measurements: List or dict of region measurement data.
        indicators: List of evaluated crowd risk indicators.
    """

    frame_index: int
    predictions: List[RiskPrediction] = field(default_factory=list)
    status: str = PredictionStatus.AVAILABLE.value
    scope: str = PredictionScope.SCENE.value
    density_ped_m2: float | None = None
    mean_speed_mps: float | None = None
    pedestrian_count: int | None = None
    active_tracks: int | None = None
    unique_identities: int | None = None
    bbox_coverage_proxy: float | None = None
    flow_order_param: float | None = None
    stagnant_ratio: float | None = None
    counterflow_ratio: float | None = None
    density_mode: str | None = None
    region_measurements: List[Any] = field(default_factory=list)
    indicators: List[Any] = field(default_factory=list)
    density_assisted_count: int | None = None
    density_map_count: float | None = None
    estimation_method: str | None = None
    source_frame_index: int | None = None
    timestamp_s: float | None = None


class TimelineBuilder:
    """Accumulates per-frame risk predictions into a structured timeline."""

    def __init__(self) -> None:
        """Initialise an empty timeline."""
        self._entries: List[TimelineEntry] = []

    def record(
        self,
        frame_index: int,
        predictions: List[RiskPrediction],
        status: str = PredictionStatus.AVAILABLE.value,
        scope: str = PredictionScope.SCENE.value,
        density_ped_m2: float | None = None,
        mean_speed_mps: float | None = None,
        pedestrian_count: int | None = None,
        active_tracks: int | None = None,
        unique_identities: int | None = None,
        bbox_coverage_proxy: float | None = None,
        flow_order_param: float | None = None,
        stagnant_ratio: float | None = None,
        counterflow_ratio: float | None = None,
        density_mode: str | None = None,
        region_measurements: Optional[List[Any]] = None,
        indicators: Optional[List[Any]] = None,
        density_assisted_count: int | None = None,
        density_map_count: float | None = None,
        estimation_method: str | None = None,
        source_frame_index: int | None = None,
        timestamp_s: float | None = None,
    ) -> None:
        """Record the risk predictions and measurement intelligence for a single frame."""
        entry = TimelineEntry(
            frame_index=frame_index,
            predictions=list(predictions),
            status=status,
            scope=scope,
            density_ped_m2=density_ped_m2,
            mean_speed_mps=mean_speed_mps,
            pedestrian_count=pedestrian_count,
            active_tracks=active_tracks,
            unique_identities=unique_identities,
            bbox_coverage_proxy=bbox_coverage_proxy,
            flow_order_param=flow_order_param,
            stagnant_ratio=stagnant_ratio,
            counterflow_ratio=counterflow_ratio,
            density_mode=density_mode,
            region_measurements=list(region_measurements) if region_measurements is not None else [],
            indicators=list(indicators) if indicators is not None else [],
            density_assisted_count=density_assisted_count,
            density_map_count=density_map_count,
            estimation_method=estimation_method,
            source_frame_index=source_frame_index,
            timestamp_s=timestamp_s,
        )
        self._entries.append(entry)
        logger.debug(
            "TimelineBuilder.record(): frame %d — %d prediction(s)",
            frame_index,
            len(predictions),
        )

    def get_timeline(self) -> List[TimelineEntry]:
        """Return a copy of the accumulated timeline."""
        return list(self._entries)

    def reset(self) -> None:
        """Clear all recorded entries."""
        self._entries.clear()
        logger.debug("TimelineBuilder.reset(): timeline cleared")
