"""Dataset schemas and data transfer objects for CrowdDNA M3.

Provides standardized Pydantic models for dataset manifests, frame-level
annotations, track-level bounding boxes, and ground-truth metadata adhering
to the Milestone M3 Shared Dataset Schema Contract.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class DatasetAvailabilityStatus(str, Enum):
    """Explicit data readiness and provenance verification status."""

    AVAILABLE_AND_VERIFIED = "AVAILABLE_AND_VERIFIED"
    DOWNLOADED_NOT_VERIFIED = "DOWNLOADED_NOT_VERIFIED"
    UNVERIFIED_PENDING_DOWNLOAD = "UNVERIFIED_PENDING_DOWNLOAD"
    UNAVAILABLE = "UNAVAILABLE"
    ACCESS_RESTRICTED = "ACCESS_RESTRICTED"
    LICENSE_RESTRICTED = "LICENSE_RESTRICTED"
    PARTIALLY_AVAILABLE = "PARTIALLY_AVAILABLE"


class PointAnnotation(BaseModel):
    """Head-center or single-point pedestrian coordinate annotation (e.g. Mall, ShanghaiTech)."""

    model_config = ConfigDict(extra="ignore")

    point_id: Optional[int] = Field(
        default=None,
        description="Optional per-frame point index; None if no temporal identity exists",
    )
    x: float = Field(..., description="Horizontal pixel coordinate (u)")
    y: float = Field(..., description="Vertical pixel coordinate (v)")
    confidence: float = Field(default=1.0, description="Annotation confidence [0.0, 1.0]")
    annotation_kind: str = Field(
        default="head_point",
        description="Coordinate convention, e.g. 'head_point' or 'foot_point'",
    )


class BoundingBox(BaseModel):
    """Standardized 2D bounding box in pixel coordinates.

    Coordinates represent top-left (x1, y1) and bottom-right (x2, y2).
    """

    model_config = ConfigDict(extra="ignore")

    x1: float = Field(..., description="Top-left x pixel coordinate")
    y1: float = Field(..., description="Top-left y pixel coordinate")
    x2: float = Field(..., description="Bottom-right x pixel coordinate")
    y2: float = Field(..., description="Bottom-right y pixel coordinate")

    @property
    def width(self) -> float:
        """Return width of bounding box in pixels."""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """Return height of bounding box in pixels."""
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Return area of bounding box in square pixels."""
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        """Return 2D center coordinate (cx, cy)."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Return 2D ground contact point (u, v) at bottom center."""
        return ((self.x1 + self.x2) / 2.0, self.y2)


class TrackAnnotation(BaseModel):
    """Track-level pedestrian annotation within a single video frame."""

    model_config = ConfigDict(extra="ignore")

    track_id: int = Field(..., description="Persistent track identifier across frames")
    bbox: BoundingBox = Field(..., description="2D pedestrian bounding box")
    feet_point: Tuple[float, float] = Field(
        ...,
        description="(u, v) bottom-center ground contact point in pixel coordinates",
    )
    ground_coord_m: Optional[Tuple[float, float]] = Field(
        default=None,
        description="(X_w, Y_w) metric coordinates on ground plane if calibrated",
    )
    velocity_mps: Optional[Tuple[float, float]] = Field(
        default=None,
        description="(vx, vy) estimated pedestrian velocity in m/s if calibrated",
    )
    confidence: float = Field(
        default=1.0,
        description="Annotation or detection confidence score [0.0, 1.0]",
    )


class FrameAnnotationDTO(BaseModel):
    """Unified standardized frame-level annotation data transfer object."""

    model_config = ConfigDict(extra="ignore")

    dataset_name: str = Field(..., description="Source dataset identifier (e.g., 'mot20', 'pets2009', 'nygc')")
    sequence_id: str = Field(..., description="Video sequence identifier")
    camera_id: str = Field(..., description="Sensor or camera viewpoint identifier")
    frame_index: int = Field(..., description="Zero- or one-indexed frame number")
    timestamp_s: float = Field(..., description="Timestamp in seconds relative to sequence start")
    tracks: List[TrackAnnotation] = Field(
        default_factory=list,
        description="List of pedestrian track annotations present in this frame",
    )
    head_points: List[PointAnnotation] = Field(
        default_factory=list,
        description="Point-only annotations when dataset provides head/body dots without bounding boxes",
    )
    annotation_modality: str = Field(
        default="bbox",
        description="Native annotation modality ('bbox', 'head_point', or 'trajectory')",
    )
    total_count: int = Field(..., description="Total verified pedestrian count in this frame")
    consensus_flow_class: Optional[int] = Field(
        default=None,
        description="Consensus flow state (0: Safe/Free Flow, 1: Congesting, 2: Severe Gridlock)",
    )
    label_confidence: Optional[float] = Field(
        default=None,
        description="Inter-annotator consensus confidence score [0.0, 1.0]",
    )


class DatasetManifest(BaseModel):
    """Provenance, legal compliance, and archive integrity manifest for datasets."""

    model_config = ConfigDict(extra="ignore")

    dataset_name: str = Field(
        ...,
        description="Unique dataset identifier (e.g. 'pets2009', 'mot20', 'nygc')",
    )
    official_source_url: str = Field(
        ...,
        description="Canonical authoritative download URL",
    )
    license_type: str = Field(
        ...,
        description="License identifier (e.g. 'CC BY-NC-SA 3.0', 'U. Reading Academic')",
    )
    archive_sha256: str = Field(
        ...,
        description="SHA-256 cryptographic checksum of original archive",
    )
    total_sequences: int = Field(
        ...,
        description="Number of distinct video sequences",
    )
    total_frames: int = Field(
        ...,
        description="Total frame count across all sequences",
    )
    fps: float = Field(
        ...,
        description="Native recording frame rate in frames per second",
    )
    resolution: Tuple[int, int] = Field(
        ...,
        description="(width, height) resolution in pixels",
    )
    is_calibrated: bool = Field(
        default=False,
        description="Whether official camera calibration matrices are provided",
    )
    calibration_level: str = Field(
        default="none",
        description="Depth of spatial calibration ('none', 'perspective_map', 'metric_3d_metadata')",
    )
    availability_status: DatasetAvailabilityStatus = Field(
        default=DatasetAvailabilityStatus.UNVERIFIED_PENDING_DOWNLOAD,
        description="Current local accessibility and verification state",
    )
    local_extraction_path: Optional[str] = Field(
        default=None,
        description="Relative local directory containing extracted sequences if present",
    )
    annotation_types: List[str] = Field(
        ...,
        description="Supported annotation types, e.g. ['bbox', 'track_id', '3d_world', 'head_point']",
    )
