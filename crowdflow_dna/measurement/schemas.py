"""Schemas and data models for CrowdDNA M3.4 measurement layer.

Defines standardized data transfer objects (DTOs) for pedestrian counts,
regions of interest, density estimation (image-space proxies vs. physical),
movement/trajectory analytics, and temporal window aggregations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class MeasurementStatus(str, Enum):
    """Quality and availability status of a measurement."""

    VALID = "VALID"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    MISSING_DATA = "MISSING_DATA"
    ERROR = "ERROR"


class DensityMode(str, Enum):
    """Mode of density calculation."""

    IMAGE_PROXY = "IMAGE_PROXY"  # Bounding box / pixel area proxy
    PHYSICAL = "PHYSICAL"        # People per square meter (requires validated calibration)


@dataclass(frozen=True)
class PedestrianObservation:
    """Single tracked pedestrian observation within a frame."""

    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    centroid: Tuple[float, float]           # (cx, cy)
    feet_point: Tuple[float, float]         # (cx, y2) - ground contact estimate
    velocity_px_s: Tuple[float, float]      # (vx, vy) in pixels/sec
    speed_px_s: float                       # magnitude in pixels/sec
    heading_deg: Optional[float]            # [0, 360) deg or None if stationary
    speed_m_s: Optional[float] = None       # Only populated if calibrated
    position_m: Optional[Tuple[float, float]] = None  # Only populated if calibrated


@dataclass
class FrameCountMeasurement:
    """Frame-level pedestrian count measurements."""

    frame_index: int
    timestamp_s: float
    raw_detection_count: int
    active_track_count: int
    unique_ids_to_date: int
    status: MeasurementStatus = MeasurementStatus.VALID
    quality_score: float = 1.0  # 1.0 = clean, degrades on high missing/low conf
    density_map_count: Optional[float] = None
    density_assisted_count: Optional[int] = None
    estimation_method: str = "DISCRETE_TRACK"


@dataclass
class RegionMeasurement:
    """Measurements associated with a specific region of interest (ROI)."""

    region_id: str
    region_name: str
    pedestrian_count: int
    occupancy_ratio: float           # region_count / total_frame_count
    bbox_coverage_proxy: float       # sum(bbox_area in region) / region_pixel_area
    status: MeasurementStatus = MeasurementStatus.VALID
    pedestrian_ids: List[int] = field(default_factory=list)
    mean_speed_px_s: float = 0.0
    stagnant_ratio: float = 0.0      # fraction of velocity-valid pedestrians with speed < threshold
    counterflow_ratio: float = 0.0   # fraction moving against dominant direction
    flow_order_param: float = 0.0    # alignment order parameter [0, 1]
    valid_velocity_count: int = 0
    velocity_unavailable_count: int = 0
    moving_track_count: int = 0
    has_valid_kinematics: bool = True
    has_valid_directional_flow: bool = True
    bbox_union_coverage_proxy: Optional[float] = None
    axial_order_param: float = 0.0
    spatial_divergence_per_s: float = 0.0
    individual_speed_cv: float = 0.0


@dataclass
class DensityMeasurement:
    """Dual-mode density measurement."""

    frame_index: int
    timestamp_s: float
    mode: DensityMode
    status: MeasurementStatus
    # Mode A: Image-space proxies
    global_bbox_coverage: float
    region_coverages: Dict[str, float] = field(default_factory=dict)
    # Mode B: Physical density (strictly None when uncalibrated)
    physical_density_m2: Optional[float] = None
    calibrated_area_m2: Optional[float] = None
    calibration_provenance: Optional[str] = None
    error_bounds_m2: Optional[Tuple[float, float]] = None


@dataclass
class LineCrossingEvent:
    """Event representing a pedestrian crossing a virtual counting line."""

    frame_index: int
    timestamp_s: float
    track_id: int
    line_id: str
    direction: int  # +1 for forward/entry, -1 for reverse/exit
    entry_point: Tuple[float, float]
    exit_point: Tuple[float, float]


@dataclass
class VirtualLineMeasurement:
    """Aggregate flow across a virtual counting line."""

    line_id: str
    line_name: str
    in_count: int
    out_count: int
    net_flow: int
    flow_rate_per_sec: float = 0.0


@dataclass
class WindowAggregateMeasurement:
    """Temporal summary aggregated over a sliding window (e.g., 3-5 seconds)."""

    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    total_frames_observed: int
    expected_frames: int
    status: MeasurementStatus
    # Aggregate counting metrics
    mean_count: float
    max_count: int
    min_count: int
    count_trend_slope: float  # pedestrians per second change
    # Aggregate velocity & flow metrics
    mean_speed_px_s: float
    speed_variance_px_s: float
    mean_flow_order_param: float
    mean_stagnant_ratio: float
    mean_counterflow_ratio: float
    # Region breakdowns
    region_mean_counts: Dict[str, float] = field(default_factory=dict)
    region_occupancy_trends: Dict[str, float] = field(default_factory=dict)
    # Line crossing totals
    line_crossings: Dict[str, Dict[str, int]] = field(default_factory=dict)
    individual_speed_variance_px_s: float = 0.0
    individual_speed_cv: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
