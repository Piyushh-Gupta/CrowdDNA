"""Read-only playback selection over timestamped observations."""

from dataclasses import dataclass
from math import isfinite

from crowdflow_dna.spatial.schemas import ImagePoint, Observation, SceneWindow


@dataclass(frozen=True)
class TrackSample:
    """Observed anchor identified by epoch and source ordinal."""

    epoch: int
    ordinal: int
    seconds: float
    point: ImagePoint


def observed_segments(
    window: SceneWindow, *, track_id: int, epoch: int, max_gap_s: float
) -> tuple[tuple[TrackSample, ...], ...]:
    """Return observed-only segments for one artifact-local tracker identity.

    The caller supplies the maximum supported interval from trusted cadence
    metadata. Absent tracks, invalid observations, skipped analyzed ordinals,
    step changes and excessive elapsed time break the path.
    """
    if not isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("The maximum observation gap must be finite and positive.")
    segments: list[list[TrackSample]] = []
    previous: Observation | None = None
    for row in window.observations:
        if row.epoch != epoch:
            continue
        anchor = next((track.point for track in row.tracks if track.track_id == track_id), None)
        if anchor is None:
            previous = None
            continue
        if (
            previous is None
            or previous.sample_step != row.sample_step
            or previous.ordinal + row.sample_step != row.ordinal
            or row.seconds - previous.seconds > max_gap_s
        ):
            segments.append([])
        segments[-1].append(TrackSample(row.epoch, row.ordinal, row.seconds, anchor))
        previous = row
    return tuple(tuple(segment) for segment in segments)
