"""Indicator Engine for CrowdDNA M3.5.

Orchestrates evaluation of all 8 deterministic crowd risk indicators across regions
and global scene contexts with full temporal persistence.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from crowdflow_dna.indicators.base import BaseIndicator
from crowdflow_dna.indicators.definitions import (
    CombinedCongestionIndicator,
    CounterFlowIndicator,
    CrowdAccumulationIndicator,
    FlowInstabilityIndicator,
    HighOccupancyIndicator,
    MovementDivergenceIndicator,
    MovementReductionIndicator,
    PersistentBottleneckIndicator,
)
from crowdflow_dna.indicators.schemas import IndicatorResult
from crowdflow_dna.measurement.schemas import (
    DensityMeasurement,
    FrameCountMeasurement,
    RegionMeasurement,
    WindowAggregateMeasurement,
)

logger = logging.getLogger(__name__)


class IndicatorEngine:
    """Manages and executes all crowd risk indicators."""

    def __init__(self, indicators: Optional[List[BaseIndicator]] = None) -> None:
        """Initializes the indicator engine.

        Args:
            indicators: Optional list of custom BaseIndicator instances. Defaults to standard 8.
        """
        if indicators is not None:
            self._indicators = list(indicators)
        else:
            self._indicators = [
                HighOccupancyIndicator(),
                CrowdAccumulationIndicator(),
                MovementReductionIndicator(),
                CounterFlowIndicator(),
                MovementDivergenceIndicator(),
                PersistentBottleneckIndicator(),
                FlowInstabilityIndicator(),
                CombinedCongestionIndicator(),
            ]

        # Per-region indicator state instances: (region_id, indicator_id) -> BaseIndicator
        self._region_indicators: Dict[tuple[str, str], BaseIndicator] = {}

    def reset(self) -> None:
        """Resets all internal indicator states."""
        for ind in self._indicators:
            ind.reset()
        self._region_indicators.clear()

    def _get_or_create_indicator(self, region_id: str, template: BaseIndicator) -> BaseIndicator:
        """Retrieves or instantiates a stateful indicator clone for a specific region."""
        key = (region_id, template.indicator_id)
        if key not in self._region_indicators:
            # Instantiate fresh indicator of same class with same thresholds
            cls = template.__class__
            self._region_indicators[key] = cls(thresholds=template.thresholds)
        return self._region_indicators[key]

    def evaluate_frame(
        self,
        frame_count: Optional[FrameCountMeasurement],
        region_measurements: Optional[Dict[str, RegionMeasurement]],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> List[IndicatorResult]:
        """Evaluates all registered indicators across all active regions and the global scene.

        Args:
            frame_count: Frame-level pedestrian counting measurement.
            region_measurements: Dictionary of region_id -> RegionMeasurement.
            density_measurement: Global/region density measurement.
            window_aggregate: Temporal sliding window aggregate.

        Returns:
            List of IndicatorResult objects for every evaluated region and indicator.
        """
        results: List[IndicatorResult] = []

        # 1. Evaluate per region if regions exist
        if region_measurements and len(region_measurements) > 0:
            for rid, rm in region_measurements.items():
                for template in self._indicators:
                    ind = self._get_or_create_indicator(rid, template)
                    res = ind.evaluate(
                        region_id=rid,
                        frame_count=frame_count,
                        region_measurement=rm,
                        density_measurement=density_measurement,
                        window_aggregate=window_aggregate,
                    )
                    results.append(res)
        else:
            # 2. Evaluate for global scene region_id="global"
            for template in self._indicators:
                res = template.evaluate(
                    region_id="global",
                    frame_count=frame_count,
                    region_measurement=None,
                    density_measurement=density_measurement,
                    window_aggregate=window_aggregate,
                )
                results.append(res)

        return results
