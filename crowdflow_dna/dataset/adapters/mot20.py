"""MOT20 dataset adapter for extreme-density pedestrian tracking benchmarks.

Implements ingestion for the MOT20 challenge dataset, parsing bounding boxes,
pedestrian track IDs, and visibility flags under Creative Commons Attribution-
NonCommercial-ShareAlike 3.0 (CC BY-NC-SA 3.0).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Union

from crowdflow_dna.dataset.adapters.base import DatasetAdapter
from crowdflow_dna.dataset.schemas import (
    BoundingBox,
    FrameAnnotationDTO,
    TrackAnnotation,
)


class MOT20Adapter(DatasetAdapter):
    """Adapter for MOT20 format tracking ground-truth annotations."""

    LICENSE: str = "CC BY-NC-SA 3.0"
    DEFAULT_FPS: float = 25.0

    def __init__(self, fps: float = DEFAULT_FPS) -> None:
        """Initialize MOT20 adapter.

        Args:
            fps: Native sequence frame rate (default 25.0 FPS).
        """
        super().__init__(name="mot20")
        self.fps = fps

    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str,
        camera_id: str = "cam0",
        valid_classes: Optional[Set[int]] = None,
        min_visibility: float = 0.0,
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse MOT20 gt.txt ground-truth file into standardized FrameAnnotationDTO list.

        MOT20 CSV format per line:
        <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>

        Args:
            annotation_path: Path to gt.txt file or sequence directory containing gt/gt.txt.
            sequence_id: Sequence identifier (e.g., 'MOT20-01').
            camera_id: Camera identifier string.
            valid_classes: Class IDs considered active pedestrians (default: {1} for pedestrian).
            min_visibility: Minimum visibility threshold [0.0, 1.0].
            **kwargs: Additional parameters (e.g. override fps).

        Returns:
            Sorted list of FrameAnnotationDTO records.

        Raises:
            FileNotFoundError: If annotation file cannot be found.
            ValueError: If file is malformed.
        """
        path = Path(annotation_path)
        if path.is_dir():
            candidate_gt = path / "gt" / "gt.txt"
            if not candidate_gt.exists():
                candidate_gt = path / "gt.txt"
            path = candidate_gt

        if not path.is_file():
            raise FileNotFoundError(f"MOT20 ground truth file not found at: {path}")

        if valid_classes is None:
            valid_classes = {1}  # 1 = Pedestrian in MOT challenge

        fps = float(kwargs.get("fps", self.fps))

        # Group annotations by frame_index
        frames_dict: Dict[int, List[TrackAnnotation]] = defaultdict(list)

        with open(path, "r", encoding="utf-8") as f:
            for row_idx, line in enumerate(f):
                line_str = line.split("#")[0].strip()
                if not line_str:
                    continue

                row = [col.strip() for col in line_str.split(",")]
                if len(row) < 6:
                    raise ValueError(
                        f"Malformed row {row_idx + 1} in {path}: expected at least 6 fields, got {len(row)}"
                    )

                try:
                    frame_num = int(float(row[0].strip()))
                    track_id = int(float(row[1].strip()))
                    bb_left = float(row[2].strip())
                    bb_top = float(row[3].strip())
                    bb_width = float(row[4].strip())
                    bb_height = float(row[5].strip())

                    # conf flag (1 = active evaluation box)
                    conf = float(row[6].strip()) if len(row) > 6 else 1.0

                    # class label (1 = pedestrian)
                    cls_id = int(float(row[7].strip())) if len(row) > 7 else 1

                    # visibility ratio [0.0, 1.0]
                    vis = float(row[8].strip()) if len(row) > 8 else 1.0
                except (IndexError, ValueError) as e:
                    raise ValueError(f"Malformed row {row_idx + 1} in {path}: {row}") from e

                # Filter inactive boxes, non-pedestrian classes, or low visibility
                if conf < 1.0 or cls_id not in valid_classes or vis < min_visibility:
                    continue

                x1 = bb_left
                y1 = bb_top
                x2 = bb_left + max(0.0, bb_width)
                y2 = bb_top + max(0.0, bb_height)

                bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                feet_point = self.compute_bottom_center(x1, y1, x2, y2)

                frames_dict[frame_num].append(
                    TrackAnnotation(
                        track_id=track_id,
                        bbox=bbox,
                        feet_point=feet_point,
                        confidence=vis,
                    )
                )

        if not frames_dict:
            return []

        sorted_frame_indices = sorted(frames_dict.keys())
        min_frame = sorted_frame_indices[0]

        dto_list: List[FrameAnnotationDTO] = []
        for frame_idx in sorted_frame_indices:
            tracks = frames_dict[frame_idx]
            # Elapsed time in seconds relative to first observed frame
            timestamp_s = (frame_idx - min_frame) / fps if fps > 0 else float(frame_idx)

            dto_list.append(
                FrameAnnotationDTO(
                    dataset_name="mot20",
                    sequence_id=sequence_id,
                    camera_id=camera_id,
                    frame_index=frame_idx,
                    timestamp_s=round(timestamp_s, 4),
                    tracks=tracks,
                    total_count=len(tracks),
                )
            )

        return dto_list

    def get_video_stream(
        self,
        sequence_path: Union[str, Path],
        pattern: str = "*.jpg",
        **kwargs: Any,
    ) -> Iterator[Path]:
        """Yield image file paths for sequence frames in sorted order.

        Args:
            sequence_path: Sequence directory.
            pattern: File glob pattern (e.g., '*.jpg').
            **kwargs: Ignored keyword arguments.

        Returns:
            Iterator of Paths pointing to consecutive frame images.

        Raises:
            FileNotFoundError: If sequence path does not exist.
        """
        path = Path(sequence_path)
        if not path.exists():
            raise FileNotFoundError(f"Sequence path does not exist: {path}")

        img_dir = path / "img1" if (path / "img1").is_dir() else path
        files = sorted(img_dir.glob(pattern), key=lambda p: p.stem)
        yield from files

    def validate_integrity(self, target_path: Union[str, Path]) -> bool:
        """Validate structure and accessibility of a MOT20 sequence directory.

        Args:
            target_path: Path to sequence folder.

        Returns:
            True if sequence contains valid ground truth and frames, False otherwise.
        """
        path = Path(target_path)
        if not path.is_dir():
            return False

        gt_file = path / "gt" / "gt.txt"
        if not gt_file.is_file():
            gt_file = path / "gt.txt"
        if not gt_file.is_file() or gt_file.stat().st_size == 0:
            return False

        img_dir = path / "img1" if (path / "img1").is_dir() else path
        has_images = any(img_dir.glob("*.jpg")) or any(img_dir.glob("*.png"))
        return has_images
