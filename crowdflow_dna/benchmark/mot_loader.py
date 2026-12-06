"""MOTChallenge metadata parsing, ground-truth loading, and frame alignment checks."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

from crowdflow_dna.evaluation.perception import GroundTruthRecord

# Official MOTChallenge / TrackEval pedestrian & distractor class conventions:
#   1: pedestrian (active target)
#   2: person on vehicle (distractor)
#   7: static person (distractor)
#   8: distractor
#   12: reflection (distractor)
MOT_PEDESTRIAN_CLASS = 1
MOT_DISTRACTOR_CLASSES: frozenset[int] = frozenset({2, 7, 8, 12})


@dataclass(frozen=True)
class SequenceInfo:
    """Parsed metadata from a MOTChallenge ``seqinfo.ini`` file."""

    name: str
    im_dir: str
    frame_rate: float
    seq_length: int
    im_width: int
    im_height: int
    im_ext: str


@dataclass(frozen=True)
class SampledFrameMapping:
    """Explicit mapping between processed frame index, source frame, and timestamp."""

    processed_frame_index: int
    source_frame_index: int  # 1-based frame index matching gt.txt
    source_frame_zero_based: int
    timestamp_s: float


@dataclass
class MOTSequenceData:
    """Complete loaded MOT sequence metadata, ground truth, and frame paths."""

    sequence_dir: Path
    seqinfo: SequenceInfo
    image_paths: Dict[int, Path]  # 1-based frame index -> image Path
    ground_truth: List[GroundTruthRecord]
    video_path: Optional[Path]
    min_visibility: float


def parse_seqinfo(seqinfo_path: Path) -> SequenceInfo:
    """Parse a MOTChallenge ``seqinfo.ini`` file.

    Args:
        seqinfo_path: Path to ``seqinfo.ini``.

    Returns:
        Populated :class:`SequenceInfo`.
    """
    if not seqinfo_path.is_file():
        raise FileNotFoundError(f"seqinfo.ini not found: {seqinfo_path}")

    parser = configparser.ConfigParser()
    parser.read(seqinfo_path, encoding="utf-8")
    if "Sequence" not in parser:
        raise ValueError(f"Missing [Sequence] section in {seqinfo_path}")

    sec = parser["Sequence"]
    return SequenceInfo(
        name=sec.get("name", seqinfo_path.parent.name),
        im_dir=sec.get("imDir", "img1"),
        frame_rate=float(sec.get("frameRate", "25")),
        seq_length=int(sec.get("seqLength", "0")),
        im_width=int(sec.get("imWidth", "1920")),
        im_height=int(sec.get("imHeight", "1080")),
        im_ext=sec.get("imExt", ".jpg"),
    )


def _natural_frame_number(path: Path) -> int:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    if not digits:
        raise ValueError(f"Cannot extract numeric frame index from filename: {path.name}")
    return int(digits)


def load_mot_ground_truth(
    gt_path: Path,
    min_visibility: float = 0.0,
    valid_classes: Optional[Set[int]] = None,
    distractor_classes: Optional[Set[int]] = None,
) -> List[GroundTruthRecord]:
    """Load MOTChallenge ``gt.txt`` following official class/distractor rules.

    Active pedestrian annotations require:
    - ``conf >= 1`` (consider flag == 1),
    - ``class_id in valid_classes`` (default ``{1}``),
    - ``visibility >= min_visibility``.

    Annotations matching ``distractor_classes`` (``{2, 7, 8, 12}``) or
    target pedestrians marked ``conf == 0`` or ``visibility < min_visibility``
    are retained with ``ignore=True`` so overlapping predictions are not
    penalized as false positives nor rewarded as true positives.
    Non-person classes (vehicles, bikes, etc.) are excluded completely.
    """
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
    if not 0.0 <= min_visibility <= 1.0:
        raise ValueError(f"min_visibility must be in [0.0, 1.0], got {min_visibility}")

    valid_cls = valid_classes if valid_classes is not None else {MOT_PEDESTRIAN_CLASS}
    distractor_cls = (
        distractor_classes if distractor_classes is not None else set(MOT_DISTRACTOR_CLASSES)
    )

    records: List[GroundTruthRecord] = []
    with open(gt_path, "r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            clean = raw_line.split("#")[0].strip()
            if not clean:
                continue
            cols = [c.strip() for c in clean.split(",")]
            if len(cols) < 6:
                raise ValueError(
                    f"Malformed row {line_num} in {gt_path}: expected >= 6 columns, got {len(cols)}"
                )
            frame_idx = int(float(cols[0]))
            track_id = int(float(cols[1]))
            x = float(cols[2])
            y = float(cols[3])
            w = float(cols[4])
            h = float(cols[5])
            conf = float(cols[6]) if len(cols) > 6 else 1.0
            class_id = int(float(cols[7])) if len(cols) > 7 else MOT_PEDESTRIAN_CLASS
            visibility = float(cols[8]) if len(cols) > 8 else 1.0

            if w <= 0.0 or h <= 0.0:
                continue

            if class_id in valid_cls:
                is_ignored = (conf <= 0.0) or (visibility < min_visibility)
            elif class_id in distractor_cls:
                is_ignored = True
            else:
                # Non-pedestrian objects (e.g., vehicles, non-motorized vehicles, occluders)
                continue

            records.append(
                GroundTruthRecord(
                    frame_index=frame_idx,
                    track_id=track_id,
                    bbox=(x, y, x + w, y + h),
                    visibility=visibility,
                    class_id=class_id,
                    ignore=is_ignored,
                )
            )
    return records


def load_mot_sequence(
    sequence_dir: str | Path,
    min_visibility: float = 0.0,
) -> MOTSequenceData:
    """Load sequence metadata, images, video path, and filtered ground truth."""
    seq_path = Path(sequence_dir)
    seqinfo = parse_seqinfo(seq_path / "seqinfo.ini")
    img_dir = seq_path / seqinfo.im_dir
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Sequence image directory not found: {img_dir}")

    pattern = f"*{seqinfo.im_ext}" if seqinfo.im_ext else "*.jpg"
    files = sorted(img_dir.glob(pattern), key=_natural_frame_number)
    image_paths: Dict[int, Path] = {_natural_frame_number(p): p for p in files}

    if seqinfo.seq_length > 0 and len(image_paths) != seqinfo.seq_length:
        raise ValueError(
            f"Sequence {seqinfo.name}: seqinfo seqLength={seqinfo.seq_length}, "
            f"but found {len(image_paths)} frame images in {img_dir}"
        )

    gt_records = load_mot_ground_truth(
        seq_path / "gt" / "gt.txt",
        min_visibility=min_visibility,
    )

    candidate_video = seq_path / f"{seqinfo.name}.mp4"
    video_path = candidate_video if candidate_video.is_file() else None

    return MOTSequenceData(
        sequence_dir=seq_path,
        seqinfo=seqinfo,
        image_paths=image_paths,
        ground_truth=gt_records,
        video_path=video_path,
        min_visibility=min_visibility,
    )


def build_sampled_frame_mappings(
    total_source_frames: int,
    source_fps: float,
    sample_rate: int = 1,
    max_source_frames: Optional[int] = None,
) -> List[SampledFrameMapping]:
    """Build exact processed-to-source frame mappings matching video ingestion sampling.

    Args:
        total_source_frames: Total frames in the source video/sequence.
        source_fps: Original video FPS.
        sample_rate: Sampling interval ``k`` (>= 1), taking 0-based frames ``0, k, 2k, ...``
            (1-based MOT frames ``1, 1+k, 1+2k, ...``).
        max_source_frames: Optional prefix limit on source frames.
    """
    if total_source_frames <= 0:
        raise ValueError(f"total_source_frames must be positive, got {total_source_frames}")
    if source_fps <= 0.0:
        raise ValueError(f"source_fps must be positive, got {source_fps}")
    if sample_rate < 1:
        raise ValueError(f"sample_rate must be >= 1, got {sample_rate}")

    limit = (
        min(total_source_frames, max_source_frames)
        if max_source_frames is not None
        else total_source_frames
    )

    mappings: List[SampledFrameMapping] = []
    proc_idx = 0
    for zero_idx in range(0, limit, sample_rate):
        mappings.append(
            SampledFrameMapping(
                processed_frame_index=proc_idx,
                source_frame_index=zero_idx + 1,
                source_frame_zero_based=zero_idx,
                timestamp_s=round(float(zero_idx) / float(source_fps), 6),
            )
        )
        proc_idx += 1
    return mappings


def validate_frame_alignment(
    mappings: Sequence[SampledFrameMapping],
    prediction_frames: Sequence[int],
    available_gt_frames: Set[int],
) -> None:
    """Strictly validate frame alignment between sampled frames, predictions, and GT.

    Raises:
        ValueError: If mappings are empty, non-monotonic, duplicated, out of bounds,
            or predictions reference frames not in ``mappings``.
    """
    if not mappings:
        raise ValueError("Frame alignment failed: sampled frame mapping is empty.")

    source_indices = [m.source_frame_index for m in mappings]
    proc_indices = [m.processed_frame_index for m in mappings]

    if len(set(source_indices)) != len(source_indices):
        raise ValueError("Frame alignment failed: duplicate source_frame_index values detected.")
    if len(set(proc_indices)) != len(proc_indices):
        raise ValueError("Frame alignment failed: duplicate processed_frame_index values detected.")
    if source_indices != sorted(source_indices):
        raise ValueError("Frame alignment failed: source_frame_index must be strictly increasing.")

    expected_set = set(source_indices)
    extra_pred_frames = set(prediction_frames) - expected_set
    if extra_pred_frames:
        sample = sorted(extra_pred_frames)[:5]
        raise ValueError(
            f"Frame alignment failed: predictions contain unaligned frame indices {sample}."
        )

    overlap_gt = expected_set & available_gt_frames
    if not overlap_gt:
        raise ValueError(
            "Frame alignment failed: zero sampled frames overlap with valid ground-truth frames."
        )
