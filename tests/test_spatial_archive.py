"""Playback alignment and bounded archive responses."""

import json
from uuid import UUID

from crowdflow_dna.api.schemas.inference import InferenceResultDTO, VideoMetadataDTO
from crowdflow_dna.api.spatial_archive import MAX_BYTES, MediaIndex, encode_window, upload_frames
from crowdflow_dna.spatial.schemas import ImageSize

SIZE = ImageSize(width=640, height=360)
ARTIFACT = UUID(int=1)


def test_vfr_joins_verified_pts_and_omits_ambiguous_or_missing_samples() -> None:
    """A decoded input timestamp can be repeated at several ingest output ordinals."""
    media = MediaIndex(SIZE, (0, 44_000, 91_000, 151_000), (1, 2, 2, 3, 4))
    result = InferenceResultDTO(
        metadata=VideoMetadataDTO(width=640, height=360, frame_count=4, sample_rate=1),
        timeline=[dict(frame_index=i, source_frame_index=i + 1, timestamp_s=s)
                  for i, s in enumerate((0, .04, .08, None, .16))],
    )
    scene, frames = upload_frames(ARTIFACT, media, result, [], 0, 160_000)
    payload = json.loads(encode_window(scene, frames, 0, 160_000))
    assert [(f["media_us"], f["sequence"], f["observation"]["ordinal"]) for f in payload["frames"]] == [
        (0, 1, 1), (151_000, 5, 4),
    ]
    assert payload["frames"][1]["analysis_seconds"] == .16
    assert payload["scene"]["plane"] == {"mode": "schematic"}


def test_window_budget_does_not_claim_omitted_timestamps() -> None:
    """Move the covered end to the first whole observation beyond the cap."""
    media = MediaIndex(SIZE, (0,))
    result = InferenceResultDTO(
        metadata=VideoMetadataDTO(width=640, height=360, frame_count=1),
        timeline=[dict(frame_index=0, source_frame_index=1, timestamp_s=0)],
    )
    scene, _ = upload_frames(ARTIFACT, media, result, [], 0, 100)
    payload = encode_window(scene, ({"media_us": i, "payload": "a" * 180_000} for i in range(10)), 0, 100)
    assert len(payload) <= MAX_BYTES
    result = json.loads(payload)
    assert result["end_us"] == 2 and len(result["frames"]) == 2
