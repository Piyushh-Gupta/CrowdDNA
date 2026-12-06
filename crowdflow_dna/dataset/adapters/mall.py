"""Mall Crowd Counting dataset adapter (Loy, Xiang, Gong, CVPR 2012).

Parses head-center point annotations (mall_gt.mat or normalized JSON/CSV) strictly as
point annotations (`annotation_modality="head_point"`). Never fabricates bounding
boxes or tracking identities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, List, Union

import numpy as np
from scipy.io import loadmat

from crowdflow_dna.dataset.adapters.base import DatasetAdapter
from crowdflow_dna.dataset.schemas import FrameAnnotationDTO, PointAnnotation


class MallDatasetAdapter(DatasetAdapter):
    """Adapter for the stationary indoor Mall crowd counting dataset."""

    LICENSE: str = "Academic Research Use (QMUL / CUHK)"
    DEFAULT_FPS: float = 2.0

    def __init__(self, fps: float = DEFAULT_FPS) -> None:
        """Initialize Mall dataset adapter.

        Args:
            fps: Nominal sampling frame rate (~2.0 FPS).
        """
        super().__init__(name="mall")
        self.fps = fps

    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str = "Mall_CCTV",
        camera_id: str = "Mall_Overhead",
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse mall_gt.mat or JSON point annotations into FrameAnnotationDTO records.

        Args:
            annotation_path: Path to `mall_gt.mat`, normalized `.json`, or directory.
            sequence_id: Sequence identifier.
            camera_id: Camera viewpoint identifier.
            **kwargs: Optional overrides (`fps`).

        Returns:
            Sorted list of FrameAnnotationDTO objects with `annotation_modality='head_point'`
            and empty `tracks` list.
        """
        path = Path(annotation_path)
        if path.is_dir():
            mat_cand = path / "mall_gt.mat"
            json_cand = path / "mall_gt.json"
            if mat_cand.is_file():
                path = mat_cand
            elif json_cand.is_file():
                path = json_cand
            else:
                raise FileNotFoundError(f"Neither mall_gt.mat nor mall_gt.json found in {path}")

        if not path.is_file():
            raise FileNotFoundError(f"Mall annotation file not found: {path}")

        fps = float(kwargs.get("fps", self.fps))

        if path.suffix.lower() == ".json":
            return self._parse_json(path, sequence_id=sequence_id, camera_id=camera_id, fps=fps)
        return self._parse_mat(path, sequence_id=sequence_id, camera_id=camera_id, fps=fps)

    def _parse_mat(
        self,
        mat_path: Path,
        sequence_id: str,
        camera_id: str,
        fps: float,
    ) -> List[FrameAnnotationDTO]:
        """Parse standard MATLAB `mall_gt.mat` file (`frame` cell array -> `loc`)."""
        try:
            mat = loadmat(str(mat_path))
        except Exception as exc:
            raise ValueError(f"Failed to load MATLAB file {mat_path}: {exc}") from exc

        if "frame" not in mat:
            raise ValueError(f"Expected key 'frame' in {mat_path}; found {list(mat.keys())}")

        raw_frames = mat["frame"].squeeze()
        if raw_frames.ndim == 0:
            raw_frames = np.array([raw_frames.item()])

        dtos: List[FrameAnnotationDTO] = []
        for idx, entry in enumerate(raw_frames, start=1):
            # entry may be a void record containing 'loc'
            loc = None
            if hasattr(entry, "dtype") and entry.dtype.names and "loc" in entry.dtype.names:
                loc = entry["loc"]
            elif isinstance(entry, np.ndarray) and entry.dtype.names and "loc" in entry.dtype.names:
                loc = entry["loc"][0, 0]

            points: List[PointAnnotation] = []
            if loc is not None:
                pts_arr = np.asarray(loc, dtype=np.float64)
                if pts_arr.ndim == 2 and pts_arr.shape[1] >= 2:
                    for p_i, row in enumerate(pts_arr):
                        points.append(
                            PointAnnotation(
                                point_id=p_i,
                                x=float(row[0]),
                                y=float(row[1]),
                                annotation_kind="head_point",
                            )
                        )

            dtos.append(
                FrameAnnotationDTO(
                    dataset_name=self.name,
                    sequence_id=sequence_id,
                    camera_id=camera_id,
                    frame_index=idx,
                    timestamp_s=round(float(idx) / max(0.1, fps), 4),
                    tracks=[],
                    head_points=points,
                    annotation_modality="head_point",
                    total_count=len(points),
                )
            )
        return dtos

    def _parse_json(
        self,
        json_path: Path,
        sequence_id: str,
        camera_id: str,
        fps: float,
    ) -> List[FrameAnnotationDTO]:
        """Parse JSON point list: `{'frames': [{'frame_index': 1, 'points': [[x, y], ...]}]}`."""
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Malformed JSON in {json_path}: {exc}") from exc

        if not isinstance(payload, dict) or "frames" not in payload:
            raise ValueError(f"Invalid Mall JSON schema in {json_path}: missing 'frames'")

        dtos: List[FrameAnnotationDTO] = []
        for item in payload["frames"]:
            f_idx = int(item["frame_index"])
            raw_pts = item.get("points", [])
            points = [
                PointAnnotation(point_id=i, x=float(p[0]), y=float(p[1]), annotation_kind="head_point")
                for i, p in enumerate(raw_pts)
            ]
            dtos.append(
                FrameAnnotationDTO(
                    dataset_name=self.name,
                    sequence_id=sequence_id,
                    camera_id=camera_id,
                    frame_index=f_idx,
                    timestamp_s=round(float(f_idx) / max(0.1, fps), 4),
                    tracks=[],
                    head_points=points,
                    annotation_modality="head_point",
                    total_count=len(points),
                )
            )
        return sorted(dtos, key=lambda d: d.frame_index)

    def get_video_stream(self, sequence_path: Union[str, Path], **kwargs: Any) -> Iterator[Path]:
        """Yield sorted Mall frame image paths from sequence frames directory."""
        path = Path(sequence_path)
        frames_dir = path / "frames" if (path / "frames").is_dir() else path
        if not frames_dir.is_dir():
            raise FileNotFoundError(f"Mall frames directory not found: {frames_dir}")

        img_files = sorted(
            list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")),
            key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
        )
        for p in img_files:
            yield p

    def validate_integrity(self, target_path: Union[str, Path]) -> bool:
        """Validate presence of Mall annotation file and frame images."""
        path = Path(target_path)
        if not path.is_dir():
            return False
        has_gt = (path / "mall_gt.mat").is_file() or (path / "mall_gt.json").is_file()
        frames_dir = path / "frames" if (path / "frames").is_dir() else path
        has_imgs = any(frames_dir.glob("*.jpg")) or any(frames_dir.glob("*.png"))
        return bool(has_gt and has_imgs)
