"""Oxford Town Centre dataset adapter (Benfold & Reid, CVPR 2011).

Parses TownCentre-groundtruth CSV records:
<personNumber>, <frameNumber>, <headValid>, <bodyValid>,
<headLeft>, <headTop>, <headRight>, <headBottom>,
<bodyLeft>, <bodyTop>, <bodyRight>, <bodyBottom>

Normalizes valid body bounding boxes into FrameAnnotationDTO records.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Union

import cv2

from crowdflow_dna.dataset.adapters.base import DatasetAdapter
from crowdflow_dna.dataset.schemas import (
    BoundingBox,
    FrameAnnotationDTO,
    TrackAnnotation,
)


class TownCentreAdapter(DatasetAdapter):
    """Adapter for the Oxford Town Centre pedestrian tracking dataset."""

    LICENSE: str = "Oxford University Academic Research License"
    DEFAULT_FPS: float = 25.0

    def __init__(self, fps: float = DEFAULT_FPS) -> None:
        """Initialize Oxford Town Centre adapter.

        Args:
            fps: Video frame rate (default 25.0 FPS).
        """
        super().__init__(name="town_centre")
        self.fps = fps

    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str = "TownCentre",
        camera_id: str = "Oxford_HighStreet",
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse TownCentre-groundtruth CSV into unified FrameAnnotationDTO list.

        Args:
            annotation_path: Path to CSV/.top file or folder containing it.
            sequence_id: Sequence identifier.
            camera_id: Camera viewpoint identifier.
            **kwargs: Optional overrides (fps, require_body_valid).

        Returns:
            List of FrameAnnotationDTO instances sorted by frame_index.

        Raises:
            FileNotFoundError: If ground-truth file does not exist.
            ValueError: If annotation rows are syntactically malformed.
        """
        path = Path(annotation_path)
        if path.is_dir():
            candidates = (
                list(path.glob("*groundtruth*.top"))
                + list(path.glob("*groundtruth*.csv"))
                + list(path.glob("*.top"))
                + list(path.glob("*.csv"))
            )
            if not candidates:
                raise FileNotFoundError(f"No TownCentre ground-truth file found in {path}")
            path = candidates[0]

        if not path.is_file():
            raise FileNotFoundError(f"TownCentre ground truth not found at: {path}")

        fps = float(kwargs.get("fps", self.fps))
        require_body_valid = bool(kwargs.get("require_body_valid", True))
        frames_dict: Dict[int, List[TrackAnnotation]] = defaultdict(list)

        with open(path, "r", encoding="utf-8") as f:
            for row_idx, line in enumerate(f):
                line_str = line.split("#")[0].strip()
                if not line_str:
                    continue

                row = [col.strip() for col in line_str.split(",")]
                if len(row) < 12:
                    raise ValueError(
                        f"Malformed row {row_idx + 1} in {path}: expected 12 columns, got {len(row)}"
                    )

                try:
                    person_id = int(float(row[0]))
                    frame_num = int(float(row[1]))
                    body_valid = int(float(row[3]))
                    b_left = float(row[8])
                    b_top = float(row[9])
                    b_right = float(row[10])
                    b_bottom = float(row[11])
                except ValueError as e:
                    raise ValueError(f"Non-numeric field at row {row_idx + 1} in {path}: {row}") from e

                if require_body_valid and body_valid != 1:
                    continue

                if b_right <= b_left or b_bottom <= b_top:
                    continue

                bbox = BoundingBox(x1=b_left, y1=b_top, x2=b_right, y2=b_bottom)
                feet = self.compute_bottom_center(b_left, b_top, b_right, b_bottom)
                frames_dict[frame_num].append(
                    TrackAnnotation(
                        track_id=person_id,
                        bbox=bbox,
                        feet_point=feet,
                        confidence=1.0,
                    )
                )

        result: List[FrameAnnotationDTO] = []
        for f_idx in sorted(frames_dict.keys()):
            tracks = frames_dict[f_idx]
            result.append(
                FrameAnnotationDTO(
                    dataset_name=self.name,
                    sequence_id=sequence_id,
                    camera_id=camera_id,
                    frame_index=f_idx,
                    timestamp_s=round(float(f_idx) / max(0.1, fps), 4),
                    tracks=tracks,
                    annotation_modality="bbox",
                    total_count=len(tracks),
                )
            )
        return result

    def get_video_stream(
        self,
        sequence_path: Union[str, Path],
        **kwargs: Any,
    ) -> Iterator[Any]:
        """Yield frame paths from image directory or video frames from AVI/MP4."""
        path = Path(sequence_path)
        if path.is_dir():
            img_files = sorted(
                list(path.glob("*.jpg")) + list(path.glob("*.png")),
                key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
            )
            for p in img_files:
                yield p
            return

        if path.is_file():
            cap = cv2.VideoCapture(str(path))
            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    yield frame
            finally:
                cap.release()
            return

        raise FileNotFoundError(f"TownCentre media source not found: {path}")

    def validate_integrity(self, target_path: Union[str, Path]) -> bool:
        """Check presence of TownCentre annotation file and either video file or frames."""
        path = Path(target_path)
        if not path.is_dir():
            return False
        has_gt = any(path.glob("*groundtruth*.top")) or any(path.glob("*groundtruth*.csv")) or any(path.glob("*.csv"))
        has_video = any(path.glob("*.avi")) or any(path.glob("*.mp4")) or any((path / "frames").glob("*.jpg"))
        return bool(has_gt and has_video)
