"""CrowdDNA M3.4 Measurement Layer.

Provides frame-level and cumulative pedestrian counting, spatial regions of interest,
dual-mode density estimation (Mode A image proxy vs Mode B physical), flow analytics,
virtual counting lines, and temporal sliding-window aggregations.
"""

from crowdflow_dna.measurement.counter import PedestrianCounter
from crowdflow_dna.measurement.density import DensityEstimator
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.flow import FlowAnalytics, VirtualCountingLine
from crowdflow_dna.measurement.region import PolygonRegion, RegionManager
from crowdflow_dna.measurement.schemas import (
    DensityMeasurement,
    DensityMode,
    FrameCountMeasurement,
    LineCrossingEvent,
    MeasurementStatus,
    PedestrianObservation,
    RegionMeasurement,
    VirtualLineMeasurement,
    WindowAggregateMeasurement,
)
from crowdflow_dna.measurement.temporal import TemporalWindowAggregator

__all__ = [
    "DensityMeasurement",
    "DensityMode",
    "DensityEstimator",
    "FlowAnalytics",
    "FrameCountMeasurement",
    "LineCrossingEvent",
    "MeasurementEngine",
    "MeasurementStatus",
    "PedestrianCounter",
    "PedestrianObservation",
    "PolygonRegion",
    "RegionManager",
    "RegionMeasurement",
    "TemporalWindowAggregator",
    "VirtualCountingLine",
    "VirtualLineMeasurement",
    "WindowAggregateMeasurement",
]
