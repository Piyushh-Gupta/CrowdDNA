"""NYGC Grand Central Pedestrian Dataset adapter for macroscopic crowd dynamics.

Parses Grand Central concourse continuous pedestrian trajectories (CUHK MMLab),
generating standardized FrameAnnotationDTO sequences for macroscopic flow,
velocity divergence, and sequence buffering benchmarks.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple, Union

from crowdflow_dna.dataset.adapters.base import DatasetAdapter
from crowdflow_dna.dataset.schemas import (
    BoundingBox,
    FrameAnnotationDTO,
    TrackAnnotation,
)


class NYGCAdapter(DatasetAdapter):
    """Adapter for Grand Central concourse trajectory files."""

    LICENSE: str = "CUHK Academic Research Agreement"
    DEFAULT_FPS: float = 25.0
    DEFAULT_PED_WIDTH: float = 20.0
    DEFAULT_PED_HEIGHT: float = 40.0

    def __init__(self, fps: float = DEFAULT_FPS) -> None:
        """Initialize NYGC adapter.

        Args:
            fps: Concourse video frame rate (default 25.0 FPS).
        """
        super().__init__(name="nygc")
        self.fps = fps

    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str = "GrandCentral",
        camera_id: str = "Concourse_Balcony",
        default_bbox_size: Tuple[float, float] = (DEFAULT_PED_WIDTH, DEFAULT_PED_HEIGHT),
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse Grand Central trajectory data into standardized FrameAnnotationDTO list.

        Supports CSV or whitespace-delimited trajectory records:
        - Format A (Point trajectory): `frame, track_id, x, y`
        - Format B (Box trajectory): `frame, track_id, x1, y1, x2, y2`

        Args:
            annotation_path: Path to trajectory file or directory containing trajectory file.
            sequence_id: Sequence identifier.
            camera_id: Concourse viewpoint identifier.
            default_bbox_size: (width, height) used to construct bounding box when only point coordinates are provided.
            **kwargs: Additional parameters (e.g. override fps).

        Returns:
            Sorted list of FrameAnnotationDTO records.

        Raises:
            FileNotFoundError: If trajectory file is missing.
            ValueError: If file syntax is invalid.
        """
        path = Path(annotation_path)
        if path.is_dir():
            candidates = list(path.glob("*.txt")) + list(path.glob("*.csv")) + list(path.glob("*.traj"))
            if candidates:
                path = candidates[0]
            else:
                raise FileNotFoundError(f"No trajectory file found in directory: {path}")

        if not path.is_file():
            raise FileNotFoundError(f"NYGC trajectory file not found: {path}")

        fps = float(kwargs.get("fps", self.fps))
        box_w, box_h = default_bbox_size

        frames_dict: Dict[int, List[TrackAnnotation]] = defaultdict(list)

        with open(path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line_str = line.split("#")[0].strip()
                if not line_str:
                    continue

                # Handle CSV or whitespace delimitation
                if "," in line_str:
                    tokens = [t.strip() for t in line_str.split(",")]
                else:
                    tokens = line_str.split()

                if len(tokens) < 4:
                    raise ValueError(f"Malformed trajectory line {line_idx + 1} in {path}: {line_str}")

                try:
                    frame_idx = int(float(tokens[0]))
                    track_id = int(float(tokens[1]))

                    if len(tokens) >= 6:
                        # Full bounding box: frame, track_id, x1, y1, x2, y2
                        x1 = float(tokens[2])
                        y1 = float(tokens[3])
                        x2 = float(tokens[4])
                        y2 = float(tokens[5])
                        bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                        feet_point = self.compute_bottom_center(x1, y1, x2, y2)
                    else:
                        # Point trajectory: frame, track_id, x, y
                        # (x, y) represents foot contact on the concourse floor
                        px = float(tokens[2])
                        py = float(tokens[3])
                        x1 = px - (box_w / 2.0)
                        y1 = py - box_h
                        x2 = px + (box_w / 2.0)
                        y2 = py
                        bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                        feet_point = (px, py)
                except ValueError as e:
                    raise ValueError(f"Invalid numeric values at line {line_idx + 1} in {path}: {e}") from e

                frames_dict[frame_idx].append(
                    TrackAnnotation(
                        track_id=track_id,
                        bbox=bbox,
                        feet_point=feet_point,
                    )
                )

        if not frames_dict:
            return []

        sorted_frame_indices = sorted(frames_dict.keys())
        min_frame = sorted_frame_indices[0]

        dto_list: List[FrameAnnotationDTO] = []
        for f_idx in sorted_frame_indices:
            tracks = frames_dict[f_idx]
            timestamp_s = (f_idx - min_frame) / fps if fps > 0 else float(f_idx)

            dto_list.append(
                FrameAnnotationDTO(
                    dataset_name="nygc",
                    sequence_id=sequence_id,
                    camera_id=camera_id,
                    frame_index=f_idx,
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
        """Yield frame file paths for Grand Central concourse sequence.

        Args:
            sequence_path: Sequence directory.
            pattern: Frame file pattern.
            **kwargs: Ignored keyword arguments.

        Returns:
            Iterator yielding Path instances for frames.

        Raises:
            FileNotFoundError: If sequence path does not exist.
        """
        path = Path(sequence_path)
        if not path.exists():
            raise FileNotFoundError(f"NYGC sequence path does not exist: {path}")

        files = sorted(path.glob(pattern), key=lambda p: p.stem)
        yield from files

    def validate_integrity(self, target_path: Union[str, Path]) -> bool:
        """Validate presence of Grand Central trajectory files.

        Args:
            target_path: Path to trajectory folder or sequence directory.

        Returns:
            True if trajectory file is found and non-empty, False otherwise.
        """
        path = Path(target_path)
        if not path.is_dir():
            return False

        candidates = list(path.glob("*.txt")) + list(path.glob("*.csv")) + list(path.glob("*.traj"))
        return any(c.is_file() and c.stat().st_size > 0 for c in candidates)
