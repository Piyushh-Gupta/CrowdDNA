"""Spatial DTO, projection and observed playback regression coverage."""

from uuid import UUID

from pydantic import ValidationError
import pytest

from crowdflow_dna.spatial.playback import observed_segments
from crowdflow_dna.spatial.schemas import (
    GroundPlane,
    GroundPoint,
    ImagePoint,
    ImageSize,
    Observation,
    ObservedFootpoint,
    Scene,
    SceneWindow,
    SchematicPlane,
)
from crowdflow_dna.spatial.transforms import GroundProjection, image_pixel, normalize_pixel, scene_position


ID = UUID("133a133a-1257-49cf-8b47-242d52557b80")
SIZE = ImageSize(width=1000, height=800)


def _plane(reverse: bool = False) -> GroundPlane:
    # Image trapezoid corresponds to a surveyed ground rectangle.
    image = ((.25, .25), (.75, .25), (1, .75), (0, .75))
    ground = ((0, 0), (10, 0), (10, 8), (0, 8))
    order = range(3, -1, -1) if reverse else range(4)
    return GroundPlane(
        calibration_revision=ID, image_size=SIZE,
        image_controls=tuple(ImagePoint(u=image[i][0], v=image[i][1]) for i in order),
        ground_controls=tuple(GroundPoint(x_m=ground[i][0], y_m=ground[i][1]) for i in order),
    )


def _scene(plane: GroundPlane | SchematicPlane | None = None) -> Scene:
    return Scene(
        artifact_kind="job", artifact_id=ID, image_size=SIZE,
        clock="nominal_cfr", plane=plane or SchematicPlane(),
    )


def _row(
    ordinal: int, seconds: float, *, epoch: int = 0, valid: bool = True, visible: bool = True, step: int = 3,
) -> Observation:
    tracks = (ObservedFootpoint(track_id=7, point=ImagePoint(u=.4, v=.5)),) if visible else ()
    return Observation(ordinal=ordinal, epoch=epoch, seconds=seconds, sample_step=step, valid=valid, tracks=tracks)


def test_spatial_scene_round_trip_and_version() -> None:
    """Serialize schematic and calibrated scenes with distinct plane tags."""
    for plane in (SchematicPlane(), _plane()):
        window = SceneWindow(scene=_scene(plane), observations=(_row(1, 0),))
        assert SceneWindow.model_validate_json(window.model_dump_json()) == window
    with pytest.raises(ValidationError, match="schema_version"):
        Scene.model_validate({**_scene().model_dump(), "schema_version": 2})
    with pytest.raises(ValidationError, match="calibration_revision"):
        SchematicPlane(calibration_revision=ID)


@pytest.mark.parametrize("reverse", [False, True])
def test_projective_ground_controls_and_interior(reverse: bool) -> None:
    """Reuse calibrated projection for both polygon windings."""
    plane = _plane(reverse=reverse)
    projection = GroundProjection(plane)
    for image, ground in zip(plane.image_controls, plane.ground_controls, strict=True):
        actual = projection.project(image)
        assert actual is not None
        assert (actual.x_m, actual.y_m) == pytest.approx((ground.x_m, ground.y_m), abs=1e-6)
    midpoint = projection.project(ImagePoint(u=.50, v=.50))
    assert midpoint is not None
    assert (midpoint.x_m, midpoint.y_m) == pytest.approx((5, 16 / 3))
    assert projection.project(ImagePoint(u=.10, v=.30)) is None


def test_reject_degenerate_calibration_and_source_resolution_mismatch() -> None:
    """Keep invalid controls and resized source images out of calibrated scenes."""
    data = _plane().model_dump()
    with pytest.raises(ValidationError):
        GroundPlane.model_validate({**data, "ground_controls": [data["ground_controls"][0]] * 4})
    with pytest.raises(ValidationError, match="dimensions"):
        Scene.model_validate({**_scene(_plane()).model_dump(), "image_size": {"width": 900, "height": 800}})


@pytest.mark.parametrize("x,y", [(-1, 0), (0, 801), (float("nan"), 0), (0, float("inf"))])
def test_pixel_normalization_fails_closed(x: float, y: float) -> None:
    """Reject invalid image points without clamping them to the footprint."""
    with pytest.raises(ValidationError):
        normalize_pixel(x, y, SIZE)


def test_pixel_round_trip_retains_dimensions() -> None:
    """Convert through native image coordinates without a display-size dependency."""
    assert image_pixel(normalize_pixel(390, 320, SIZE), SIZE) == pytest.approx((390, 320))
    with pytest.raises(ValidationError, match="width"):
        ImageSize(width=4097, height=2160)


def test_scene_position_preserves_the_coordinate_space() -> None:
    """Place both coordinate types on the plane with explicit axis orientation."""
    assert scene_position(ImagePoint(u=.5, v=.25)) == (.5, 0., .25)
    assert scene_position(GroundPoint(x_m=5, y_m=2)) == (5., 0., -2.)


def test_invalid_or_ambiguous_observations_are_rejected() -> None:
    """Keep invalid and ambiguous track samples outside the scene."""
    with pytest.raises(ValidationError, match="valid observation"):
        _row(1, 0, valid=False)
    row = _row(1, 0)
    with pytest.raises(ValidationError, match="unique identities"):
        Observation.model_validate({**row.model_dump(), "tracks": row.tracks * 2})
    with pytest.raises(ValidationError, match="advance"):
        SceneWindow(scene=_scene(), observations=(row, _row(4, 0)))
    with pytest.raises(ValidationError, match="advance"):
        SceneWindow(scene=_scene(), observations=(_row(4, 0), _row(2, .1)))


def test_segments_break_on_gaps_and_keep_epoch_identity() -> None:
    """Keep measured samples only across missed frames, invalidity and cadence changes."""
    window = SceneWindow(scene=_scene(), observations=(
        _row(1, 0), _row(4, .12), _row(7, .24, visible=False),
        _row(10, .36), _row(13, .48, valid=False, visible=False),
        _row(16, .60), _row(22, .72), _row(25, 1.1),
        _row(27, 1.2, step=2), _row(29, 1.3, step=2),
        _row(1, 1.4, epoch=1), _row(4, 1.52, epoch=1),
    ))
    first = observed_segments(window, track_id=7, epoch=0, max_gap_s=.21)
    second = observed_segments(window, track_id=7, epoch=1, max_gap_s=.21)
    assert [[p.ordinal for p in group] for group in first] == [[1, 4], [10], [16], [22], [25], [27, 29]]
    assert [[(p.epoch, p.ordinal) for p in group] for group in second] == [[(1, 1), (1, 4)]]
    assert observed_segments(window, track_id=8, epoch=1, max_gap_s=.21) == ()
    with pytest.raises(ValueError, match="finite and positive"):
        observed_segments(window, track_id=7, epoch=0, max_gap_s=float("inf"))
