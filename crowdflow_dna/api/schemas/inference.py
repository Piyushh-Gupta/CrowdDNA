"""Pydantic schemas for the asynchronous inference execution API.

Defines request/response models and data transfer objects representing
job lifecycles, risk predictions, timelines, and inference results.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class JobStatusEnum(str, Enum):
    """Lifecycle states for asynchronous inference jobs."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Convenience alias
JobStatus = JobStatusEnum


class RiskPredictionDTO(BaseModel):
    """Data transfer object for regional crowd risk prediction."""

    model_config = ConfigDict(from_attributes=True)

    region_id: int = Field(..., description="Unique integer ID of the spatial region.")
    label: str = Field(
        ..., description="Risk classification label: Safe, Congesting, or Critical."
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence score between 0.0 and 1.0."
    )
    status: str = Field(
        default="AVAILABLE", description="PredictionStatus enum string."
    )
    scope: str = Field(
        default="SCENE", description="PredictionScope enum string: SCENE, REGION, or TRACK."
    )
    estimated_density: Optional[float] = Field(
        default=None, description="Estimated pedestrian density in ped/m^2."
    )
    mean_speed: Optional[float] = Field(
        default=None, description="Mean flow speed in m/s."
    )


class IndicatorDTO(BaseModel):
    """Data transfer object for an interpretable crowd-risk indicator."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    indicator_id: str = Field(..., description="Unique indicator identifier (e.g. IND_OCCUPANCY).")
    name: str = Field(..., description="Human-readable name.")
    state: str = Field(..., description="Discrete alert state: NORMAL, ELEVATED, HIGH, CRITICAL, etc.")
    value: float = Field(..., description="Numeric measurement value.")
    unit: str = Field(..., description="Measurement unit (e.g. ratio, ped/s).")
    region_id: str = Field(..., description="Target region ID or 'global'.")
    timestamp_s: float = Field(default=0.0, description="Timestamp in seconds.")
    window_duration_s: float = Field(default=3.0, description="Observation window in seconds.")
    explanation: str = Field(..., description="Traceable human-readable explanation.")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Evidence data-sufficiency ratio.")
    evidence_quality: Optional[str] = Field(default=None, description="UNAVAILABLE, PARTIAL, or COMPLETE.")
    confidence_semantics: Optional[str] = Field(default=None, description="Provenance semantics for confidence score.")
    validation_status: Optional[str] = Field(default="UNVALIDATED_EXPERIMENTAL_HEURISTIC")
    evidence: dict = Field(default_factory=dict, description="Supporting evidence dictionary.")
    metadata: dict = Field(default_factory=dict, description="Scientific evidence & formula version metadata.")


class RegionMeasurementDTO(BaseModel):
    """Data transfer object for region-based crowd measurements."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    region_id: str = Field(..., description="Unique region string identifier.")
    region_name: str = Field(..., description="Human-readable display name.")
    pedestrian_count: int = Field(default=0, ge=0, description="Pedestrian count in region.")
    occupancy_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="Fraction of scene crowd in region.")
    bbox_coverage_proxy: float = Field(default=0.0, ge=0.0, le=1.0, description="Image-space bounding box coverage (summed).")
    bbox_union_coverage_proxy: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Non-overlapping bbox union coverage.")
    stagnant_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="Fraction moving below stagnation speed.")
    counterflow_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="Fraction opposing dominant direction.")
    flow_order_param: float = Field(default=0.0, ge=0.0, le=1.0, description="Flow alignment order parameter.")
    mean_speed_px_s: float = Field(default=0.0, ge=0.0, description="Mean speed in pixels per second.")
    status: str = Field(default="VALID", description="Measurement status.")


class VirtualLineDTO(BaseModel):
    """Data transfer object for a virtual counting line."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    line_id: str = Field(..., description="Unique line identifier.")
    line_name: str = Field(..., description="Human-readable line name.")
    in_count: int = Field(default=0, ge=0, description="Pedestrians entered.")
    out_count: int = Field(default=0, ge=0, description="Pedestrians exited.")
    net_flow: int = Field(default=0, description="Net directional flow (in - out).")
    flow_rate_per_sec: float = Field(default=0.0, description="Flow rate in pedestrians/sec.")


class TimelineEntryDTO(BaseModel):
    """Data transfer object for a single frame's accumulated risk predictions."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    frame_index: int = Field(..., ge=0, description="Zero-based processed frame index.")
    source_frame_index: Optional[int] = Field(
        default=None, ge=1, description="1-based frame index in original source stream."
    )
    timestamp_s: Optional[float] = Field(
        default=None, ge=0.0, description="Exact source video presentation timestamp in seconds."
    )
    predictions: List[RiskPredictionDTO] = Field(
        default_factory=list,
        description="List of risk predictions across regions in this frame.",
    )
    status: str = Field(
        default="AVAILABLE", description="PredictionStatus enum string."
    )
    scope: str = Field(
        default="SCENE", description="PredictionScope enum string."
    )
    density_ped_m2: Optional[float] = Field(
        default=None, description="Continuous estimated density in ped/m^2."
    )
    mean_speed_mps: Optional[float] = Field(
        default=None, description="Continuous mean speed in m/s."
    )
    pedestrian_count: Optional[int] = Field(
        default=None,
        description="Raw per-frame YOLOv8 pedestrian detections (class=person, before tracker filtering).",
    )
    active_tracks: Optional[int] = Field(
        default=None,
        description="Active persistent multi-object tracking identities on this frame (tracker output).",
    )
    unique_identities: Optional[int] = Field(
        default=None,
        description="Cumulative unique tracking identities observed from frame 0 through this frame.",
    )
    bbox_coverage_proxy: Optional[float] = Field(
        default=None, description="Global image-space bounding box coverage ratio."
    )
    flow_order_param: Optional[float] = Field(
        default=None, description="Global flow order parameter [0, 1]."
    )
    stagnant_ratio: Optional[float] = Field(
        default=None, description="Global fraction of pedestrians moving below stagnation velocity."
    )
    counterflow_ratio: Optional[float] = Field(
        default=None, description="Global counter-flow fraction."
    )
    density_mode: Optional[str] = Field(
        default="IMAGE_PROXY", description="Density calculation mode: IMAGE_PROXY or PHYSICAL."
    )
    region_measurements: List[RegionMeasurementDTO] = Field(
        default_factory=list, description="Region-specific crowd measurements."
    )
    indicators: List[IndicatorDTO] = Field(
        default_factory=list, description="Evaluated interpretable crowd risk indicators."
    )
    density_assisted_count: Optional[int] = Field(
        default=None,
        description=(
            "Final mode-selected headcount estimate (active_tracks in discrete_tracking, "
            "gated positive-residual hybrid count in hybrid, or rounded density_map_count in standalone_density)."
        ),
    )
    density_map_count: Optional[float] = Field(
        default=None,
        description="Continuous spatial integral of the CSRNet crowd density map (estimated headcount).",
    )
    estimation_method: Optional[str] = Field(
        default="DISCRETE_TRACK",
        description=(
            "Frame-level counting strategy used for density_assisted_count: "
            "DISCRETE_TRACK, DENSITY_ASSISTED_HYBRID, or STANDALONE_DENSITY."
        ),
    )


class VideoMetadataDTO(BaseModel):
    """Data transfer object for processed video stream metadata."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    fps: float = Field(default=0.0, description="Frames per second of the video.")
    width: int = Field(default=0, description="Width of the video in pixels.")
    height: int = Field(default=0, description="Height of the video in pixels.")
    frame_count: int = Field(default=0, description="Total frame count in the video.")
    duration_seconds: float = Field(
        default=0.0, description="Total duration in seconds."
    )
    sample_rate: int = Field(
        default=1, description="Sampling rate applied during frame ingestion."
    )


class ModelInfoDTO(BaseModel):
    """Metadata regarding active inference model."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    name: str = Field(..., description="Model architecture name.")
    version: str = Field(..., description="Model version string.")
    tier: int = Field(..., description="Model hierarchy tier (1, 2, or 3).")
    backend: str = Field(..., description="Deployment backend (e.g. RandomForest, FruinRuleBaseline, GATv2).")
    is_calibrated: bool = Field(..., description="Whether model operates on physical metric coordinates.")


class CalibrationStatusDTO(BaseModel):
    """Camera calibration status and geometry metadata."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    is_calibrated: bool = Field(..., description="Whether perspective calibration is enabled.")
    calibrated_area_m2: Optional[float] = Field(default=None, description="Monitored physical ground area in m^2.")
    reprojection_error_m: Optional[float] = Field(default=None, description="Estimated reprojection error in meters.")
    calibration_method: str = Field(default="uncalibrated", description="Calibration method applied.")


class InferenceResultDTO(BaseModel):
    """Data transfer object containing the completed inference output."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    output_video_path: Optional[str] = Field(
        default=None,
        description="Filesystem path to the permanently annotated output video file.",
    )
    source_video_path: Optional[str] = Field(
        default=None,
        description="Filesystem path to the retained unannotated source video for interactive playback.",
    )
    has_source_video: bool = Field(
        default=False,
        description="Whether clean unannotated source footage is retained for interactive canvas overlays.",
    )
    timeline: List[TimelineEntryDTO] = Field(
        default_factory=list,
        description="Per-frame risk predictions accumulated across the video.",
    )
    peak_count: Optional[int] = Field(
        default=None, description="Maximum mode-selected headcount across analyzed frames."
    )
    metadata: Optional[VideoMetadataDTO] = Field(
        default=None,
        description="Video stream metadata extracted during processing.",
    )
    model_info: Optional[ModelInfoDTO] = Field(
        default=None,
        description="Metadata describing the model architecture used for inference.",
    )
    calibration: Optional[CalibrationStatusDTO] = Field(
        default=None,
        description="Camera perspective calibration status.",
    )
    virtual_lines: List[VirtualLineDTO] = Field(
        default_factory=list,
        description="Virtual counting lines and directional flow totals.",
    )
    active_indicators: List[IndicatorDTO] = Field(
        default_factory=list,
        description="Active non-normal risk indicators across the sequence.",
    )
    measurement_summary: Optional[dict] = Field(
        default=None,
        description="Overall summary statistics for counting, flow, and risk.",
    )
    mot_predictions: List[dict] = Field(
        default_factory=list,
        description="Per-object MOT-compatible bounding boxes anchored to source_frame_index.",
    )
    has_mot_predictions: bool = Field(
        default=False,
        description="Whether per-object MOT tracking predictions are available for export.",
    )

    @model_validator(mode="after")
    def _sync_has_mot_predictions(self) -> "InferenceResultDTO":
        if self.mot_predictions and not self.has_mot_predictions:
            self.has_mot_predictions = True
        if self.source_video_path and not self.has_source_video:
            self.has_source_video = True
        return self


class JobResponse(BaseModel):
    """Schema representing the status and details of an inference job."""

    model_config = ConfigDict(from_attributes=True, extra="allow")

    job_id: str = Field(..., description="Unique UUID identifier for the job.")
    status: JobStatusEnum = Field(
        ..., description="Current lifecycle state of the job."
    )
    source_filename: Optional[str] = Field(
        default=None,
        description="Original uploaded or sample video filename if recorded.",
    )
    counting_mode: Optional[str] = Field(
        default=None,
        description="Requested counting mode (discrete_tracking, standalone_density, or hybrid).",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the job was accepted into the queue.",
    )
    started_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when the background worker began executing.",
    )
    completed_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when the job reached terminal state.",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error description if the job failed.",
    )
    result: Optional[InferenceResultDTO] = Field(
        default=None,
        description="Inference output data when the job has completed.",
    )


class SampleInferenceRequest(BaseModel):
    """Request body for running inference on a verified local sample video."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(..., min_length=1, description="Sample video identifier.")
    enable_calibration: bool = Field(
        default=False, description="Whether to request ground-plane metric calibration."
    )
    enable_density_estimation: bool = Field(
        default=False, description="Whether to enable CSRNet continuous density estimation."
    )
    counting_mode: str = Field(
        default="discrete_tracking",
        description="Counting mode: discrete_tracking, standalone_density, or hybrid.",
    )
