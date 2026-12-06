"""MOT17 dataset adapter for multi-camera pedestrian tracking benchmarks.

Parses MOT17 ground-truth CSV files (with optional seqinfo.ini metadata extraction)
into standardized FrameAnnotationDTO records under CC BY-NC-SA 3.0.
"""

from __future__ import annotations

import configparser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from crowdflow_dna.dataset.adapters.mot20 import MOT20Adapter
from crowdflow_dna.dataset.schemas import FrameAnnotationDTO


class MOT17Adapter(MOT20Adapter):
    """Adapter for MOT17 Challenge tracking ground-truth annotations."""

    LICENSE: str = "CC BY-NC-SA 3.0"
    DEFAULT_FPS: float = 30.0

    def __init__(self, fps: float = DEFAULT_FPS) -> None:
        """Initialize MOT17 adapter.

        Args:
            fps: Default frame rate if seqinfo.ini is unavailable (default 30.0 FPS).
        """
        super().__init__(fps=fps)
        self.name = "mot17"

    @staticmethod
    def read_seqinfo(sequence_dir: Union[str, Path]) -> Dict[str, Any]:
        """Extract sequence metadata from MOT17 seqinfo.ini if present.

        Args:
            sequence_dir: Directory containing seqinfo.ini.

        Returns:
            Dictionary containing frame_rate, seq_length, width, height, name.
        """
        ini_path = Path(sequence_dir) / "seqinfo.ini"
        if not ini_path.is_file():
            return {}

        parser = configparser.ConfigParser()
        parser.read(ini_path, encoding="utf-8")
        if "Sequence" not in parser:
            return {}

        seq = parser["Sequence"]
        return {
            "name": seq.get("name", ""),
            "fps": float(seq.get("frameRate", "30.0")),
            "seq_length": int(seq.get("seqLength", "0")),
            "width": int(seq.get("imWidth", "1920")),
            "height": int(seq.get("imHeight", "1080")),
            "im_dir": seq.get("imDir", "img1"),
        }

    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str,
        camera_id: str = "cam0",
        valid_classes: Optional[Set[int]] = None,
        min_visibility: float = 0.0,
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse MOT17 gt.txt using seqinfo.ini FPS if directory is passed."""
        path = Path(annotation_path)
        fps = kwargs.get("fps")
        if fps is None and path.is_dir():
            meta = self.read_seqinfo(path)
            if "fps" in meta:
                kwargs["fps"] = meta["fps"]

        frames = super().parse_annotations(
            annotation_path=annotation_path,
            sequence_id=sequence_id,
            camera_id=camera_id,
            valid_classes=valid_classes,
            min_visibility=min_visibility,
            **kwargs,
        )
        for frame in frames:
            frame.dataset_name = "mot17"
        return frames
