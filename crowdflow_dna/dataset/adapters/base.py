"""Abstract base adapter for ingestion of pedestrian and crowd surveillance datasets.

All dataset-specific adapters inherit from DatasetAdapter and normalize vendor/challenge
formats into standardized FrameAnnotationDTO sequences.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator, List, Tuple, Union

from crowdflow_dna.dataset.schemas import FrameAnnotationDTO


class DatasetAdapter(ABC):
    """Abstract base class defining the dataset ingestion adapter interface."""

    def __init__(self, name: str) -> None:
        """Initialize adapter with dataset name.

        Args:
            name: Normalized dataset identifier (e.g., 'mot20', 'pets2009', 'nygc').
        """
        self.name = name.lower()

    @abstractmethod
    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str,
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse native annotation files into unified FrameAnnotationDTO records.

        Args:
            annotation_path: Path to dataset annotation file or directory.
            sequence_id: Unique sequence identifier (e.g., 'MOT20-01', 'S2_L1_View001').
            **kwargs: Adapter-specific configuration options (fps, camera_id, etc.).

        Returns:
            List of standardized FrameAnnotationDTO instances sorted by frame_index.
        """
        pass

    @abstractmethod
    def get_video_stream(
        self,
        sequence_path: Union[str, Path],
        **kwargs: Any,
    ) -> Iterator[Any]:
        """Provide an iterator yielding frame image paths or frame data for a sequence.

        Args:
            sequence_path: Path to sequence media directory or video file.
            **kwargs: Adapter-specific parameters (e.g. extension pattern).

        Returns:
            Iterator yielding frame image paths (Path) or frame contents.
        """
        pass

    @abstractmethod
    def validate_integrity(self, target_path: Union[str, Path]) -> bool:
        """Validate structural integrity and presence of expected sequence files.

        Args:
            target_path: Path to sequence folder or archive extraction directory.

        Returns:
            True if all required files are present and syntactically valid, False otherwise.
        """
        pass

    @staticmethod
    def compute_bottom_center(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> Tuple[float, float]:
        """Compute the bottom-center contact point (u, v) for a bounding box.

        Args:
            x1: Top-left x coordinate.
            y1: Top-left y coordinate.
            x2: Bottom-right x coordinate.
            y2: Bottom-right y coordinate.

        Returns:
            (u, v) ground contact coordinates.
        """
        return ((x1 + x2) / 2.0, y2)
