"""ShanghaiTech Part B dataset adapter (Zhang et al., CVPR 2016).

Parses static outdoor surveillance crowd images and head-center point annotations
(`GT_IMG_*.mat` or JSON fallback). Preserves static modality: no tracking IDs
or synthetic bounding boxes are invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, List, Union

import numpy as np
from scipy.io import loadmat

from crowdflow_dna.dataset.adapters.base import DatasetAdapter
from crowdflow_dna.dataset.schemas import FrameAnnotationDTO, PointAnnotation


class ShanghaiTechAdapter(DatasetAdapter):
    """Adapter for ShanghaiTech Part B static point-annotated images."""

    LICENSE: str = "Academic Research Use"

    def __init__(self) -> None:
        super().__init__(name="shanghaitech_part_b")

    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str = "PartB_test",
        camera_id: str = "ShanghaiStreet",
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse GT_IMG_*.mat files from a directory or a single annotation file.

        Args:
            annotation_path: Path to `ground-truth` directory or single `.mat`/`.json` file.
            sequence_id: Split/subset identifier (e.g., 'PartB_test').
            camera_id: Camera placeholder label.

        Returns:
            List of FrameAnnotationDTO objects with `annotation_modality='head_point'`.
        """
        path = Path(annotation_path)
        files: List[Path]
        if path.is_dir():
            files = sorted(
                list(path.glob("GT_IMG_*.mat")) + list(path.glob("GT_IMG_*.json")),
                key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
            )
            if not files:
                raise FileNotFoundError(f"No GT_IMG_*.mat or .json files found in {path}")
        elif path.is_file():
            files = [path]
        else:
            raise FileNotFoundError(f"ShanghaiTech annotation path not found: {path}")

        dtos: List[FrameAnnotationDTO] = []
        for idx, gt_file in enumerate(files, start=1):
            digits = "".join(filter(str.isdigit, gt_file.stem))
            f_idx = int(digits) if digits else idx
            points = self._load_single_file(gt_file)
            dtos.append(
                FrameAnnotationDTO(
                    dataset_name=self.name,
                    sequence_id=f"{sequence_id}_{gt_file.stem}",
                    camera_id=camera_id,
                    frame_index=f_idx,
                    timestamp_s=0.0,  # Static image corpus; no video timeline
                    tracks=[],
                    head_points=points,
                    annotation_modality="head_point",
                    total_count=len(points),
                )
            )
        return sorted(dtos, key=lambda d: d.frame_index)

    @staticmethod
    def _load_single_file(file_path: Path) -> List[PointAnnotation]:
        if file_path.suffix.lower() == ".json":
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Malformed JSON in {file_path}: {exc}") from exc
            pts = data.get("points", [])
            return [
                PointAnnotation(point_id=i, x=float(p[0]), y=float(p[1]), annotation_kind="head_point")
                for i, p in enumerate(pts)
            ]

        try:
            mat = loadmat(str(file_path))
        except Exception as exc:
            raise ValueError(f"Malformed MATLAB file {file_path}: {exc}") from exc

        if "image_info" not in mat:
            raise ValueError(f"Missing 'image_info' key in {file_path}")

        info = mat["image_info"]
        # Unwrap nested MATLAB cell/struct containers cleanly until reaching (N, 2) array
        node = info
        if hasattr(node, "dtype") and node.dtype.names and "location" in node.dtype.names:
            node = node["location"]
        while isinstance(node, np.ndarray) and (node.dtype == object or node.dtype.names):
            if hasattr(node, "dtype") and node.dtype.names and "location" in node.dtype.names:
                node = node["location"]
            if node.size == 0:
                return []
            node = node.flat[0]

        pts_arr = np.asarray(node, dtype=np.float64)
        points: List[PointAnnotation] = []
        if pts_arr.ndim == 2 and pts_arr.shape[1] >= 2:
            for i, row in enumerate(pts_arr):
                points.append(
                    PointAnnotation(point_id=i, x=float(row[0]), y=float(row[1]), annotation_kind="head_point")
                )
        return points

    def get_video_stream(self, sequence_path: Union[str, Path], **kwargs: Any) -> Iterator[Path]:
        """Yield sorted static image paths (`images/IMG_*.jpg`)."""
        path = Path(sequence_path)
        img_dir = path / "images" if (path / "images").is_dir() else path
        if not img_dir.is_dir():
            raise FileNotFoundError(f"ShanghaiTech image directory not found: {img_dir}")

        img_files = sorted(
            list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")),
            key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
        )
        for p in img_files:
            yield p

    def validate_integrity(self, target_path: Union[str, Path]) -> bool:
        """Check matching images and ground-truth folders."""
        path = Path(target_path)
        if not path.is_dir():
            return False
        img_dir = path / "images" if (path / "images").is_dir() else path
        gt_dir = path / "ground-truth" if (path / "ground-truth").is_dir() else path
        imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        gts = list(gt_dir.glob("GT_IMG_*.mat")) + list(gt_dir.glob("GT_IMG_*.json"))
        return len(imgs) > 0 and len(imgs) == len(gts)
