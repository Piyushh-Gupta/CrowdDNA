"""Versioned spatial DTOs with explicit coordinates and observation provenance."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crowdflow_dna.calibration import CalibrationConfig

Finite = Annotated[float, Field(allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]
Clock = Literal["media_pts", "nominal_cfr", "session_receipt", "session_source_aligned"]


class SpatialDTO(BaseModel):
    """Immutable, closed spatial transport model."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ImageSize(SpatialDTO):
    """Dimensions of decoded source pixels before display resizing."""

    width: Annotated[int, Field(strict=True, gt=0, le=4096)]
    height: Annotated[int, Field(strict=True, gt=0, le=2160)]


class ImagePoint(SpatialDTO):
    """Normalized image coordinates with a top-left origin."""

    u: Unit
    v: Unit


class GroundPoint(SpatialDTO):
    """Planar metres in the coordinate system of one calibration revision."""

    x_m: Finite
    y_m: Finite


class SchematicPlane(SpatialDTO):
    """Dimensionless image-plane schematic."""

    mode: Literal["schematic"] = "schematic"


class GroundPlane(SpatialDTO):
    """Ground controls stored by a trusted calibration revision."""

    mode: Literal["ground_plane"] = "ground_plane"
    calibration_revision: UUID
    image_size: ImageSize
    image_controls: tuple[ImagePoint, ImagePoint, ImagePoint, ImagePoint]
    ground_controls: tuple[GroundPoint, GroundPoint, GroundPoint, GroundPoint]

    def calibration_config(self) -> CalibrationConfig:
        """Build the existing metric calibrator's ordered pixel/metre inputs."""
        return CalibrationConfig(
            enabled=True,
            image_points=[(p.u * self.image_size.width, p.v * self.image_size.height) for p in self.image_controls],
            world_points_m=[(p.x_m, p.y_m) for p in self.ground_controls],
        )

    @model_validator(mode="after")
    def validate_controls(self) -> "GroundPlane":
        """Require the existing homography geometry and finite-projection checks."""
        self.calibration_config().validate()
        return self


Plane = Annotated[SchematicPlane | GroundPlane, Field(discriminator="mode")]


class Scene(SpatialDTO):
    """Single artifact, decoded image size, time basis and coordinate frame."""

    schema_version: Literal[1] = 1
    artifact_kind: Literal["job", "live"]
    artifact_id: UUID
    image_size: ImageSize
    clock: Clock
    plane: Plane

    @model_validator(mode="after")
    def validate_resolution(self) -> "Scene":
        """Bind the calibration to the actual decoded source dimensions."""
        if isinstance(self.plane, GroundPlane) and self.plane.image_size != self.image_size:
            raise ValueError("Calibration dimensions must match the source image.")
        return self


class ObservedFootpoint(SpatialDTO):
    """One detector-supported track footpoint scoped to the observation epoch."""

    track_id: PositiveInt
    point: ImagePoint


class Observation(SpatialDTO):
    """One analyzed frame or an explicit invalid observation on the scene clock."""

    ordinal: PositiveInt
    epoch: Annotated[int, Field(strict=True, ge=0)]
    seconds: Seconds
    sample_step: PositiveInt
    geometry_revision: PositiveInt | None = None
    gate_revision: PositiveInt | None = None
    valid: bool = Field(strict=True)
    tracks: tuple[ObservedFootpoint, ...] = Field(max_length=1000)

    @model_validator(mode="after")
    def validate_tracks(self) -> "Observation":
        """Reject conflicting track IDs and samples on invalid frames."""
        if (not self.valid and self.tracks) or len({p.track_id for p in self.tracks}) != len(self.tracks):
            raise ValueError("Tracks require a valid observation and unique identities within the frame.")
        return self


class SceneWindow(SpatialDTO):
    """Bounded ordered observations for one scene and one clock."""

    scene: Scene
    observations: tuple[Observation, ...] = Field(max_length=128)

    @model_validator(mode="after")
    def validate_order(self) -> "SceneWindow":
        """Require increasing clock time and allow ordinal resets only at epoch changes."""
        for before, after in zip(self.observations, self.observations[1:]):
            if after.seconds <= before.seconds or after.epoch < before.epoch or (
                after.epoch == before.epoch and after.ordinal <= before.ordinal
            ):
                raise ValueError("Observations must advance time and source order.")
        return self
