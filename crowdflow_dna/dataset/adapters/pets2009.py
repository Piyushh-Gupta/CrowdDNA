"""PETS 2009 dataset adapter for multi-sensor tracking and metric calibration.

Parses University of Reading PETS 2009 benchmark XML and CSV ground truth,
extracting 2D bounding boxes, bottom-center feet points, and surveyed 3D world
coordinates (X_w, Y_w) in meters.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple, Union
import xml.etree.ElementTree as ET

if TYPE_CHECKING:
    import numpy as np
    from crowdflow_dna.annotation.workflow import TemporalWindow

from crowdflow_dna.dataset.adapters.base import DatasetAdapter
from crowdflow_dna.dataset.schemas import (
    BoundingBox,
    FrameAnnotationDTO,
    TrackAnnotation,
)


class PETS2009Adapter(DatasetAdapter):
    """Adapter for PETS 2009 multi-camera ground-truth tracking and calibration datasets."""

    LICENSE: str = "University of Reading Academic License"
    DEFAULT_FPS: float = 25.0

    def __init__(self, fps: float = DEFAULT_FPS) -> None:
        """Initialize PETS 2009 adapter.

        Args:
            fps: Native sequence frame rate (default 25.0 FPS, or 7.0 FPS for specific runs).
        """
        super().__init__(name="pets2009")
        self.fps = fps

    def parse_annotations(
        self,
        annotation_path: Union[str, Path],
        sequence_id: str,
        camera_id: str = "View_001",
        **kwargs: Any,
    ) -> List[FrameAnnotationDTO]:
        """Parse PETS 2009 XML or CSV ground-truth data into standardized FrameAnnotationDTO list.

        Args:
            annotation_path: Path to XML or CSV file, or directory containing ground truth.
            sequence_id: Sequence identifier (e.g. 'S2_L1').
            camera_id: Camera viewpoint identifier (e.g. 'View_001').
            **kwargs: Additional parameters (e.g. override fps).

        Returns:
            Sorted list of FrameAnnotationDTO records.

        Raises:
            FileNotFoundError: If annotation file is missing.
            ValueError: If file syntax is invalid.
        """
        path = Path(annotation_path)
        if path.is_dir():
            # Look for XML or CSV inside directory
            xml_candidates = list(path.glob("*.xml"))
            csv_candidates = list(path.glob("*.csv")) + list(path.glob("*.txt"))
            if xml_candidates:
                path = xml_candidates[0]
            elif csv_candidates:
                path = csv_candidates[0]
            else:
                raise FileNotFoundError(f"No XML or CSV annotation file found in {path}")

        if not path.is_file():
            raise FileNotFoundError(f"PETS 2009 annotation file not found: {path}")

        fps = float(kwargs.get("fps", self.fps))

        if path.suffix.lower() == ".xml":
            return self._parse_xml(path, sequence_id=sequence_id, camera_id=camera_id, fps=fps)
        return self._parse_csv(path, sequence_id=sequence_id, camera_id=camera_id, fps=fps)

    def _parse_xml(
        self,
        xml_path: Path,
        sequence_id: str,
        camera_id: str,
        fps: float,
    ) -> List[FrameAnnotationDTO]:
        """Parse CVML-style PETS 2009 XML annotations."""
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except ET.ParseError as e:
            raise ValueError(f"Malformed XML in {xml_path}: {e}") from e

        frames_dict: Dict[int, List[TrackAnnotation]] = defaultdict(list)

        # XML structure typically: <dataset><frame number="0"><objectlist><object id="0">...
        for frame_elem in root.iter("frame"):
            frame_num_str = frame_elem.attrib.get("number")
            if frame_num_str is None:
                continue
            frame_idx = int(frame_num_str)

            for obj_elem in frame_elem.iter("object"):
                track_id_str = obj_elem.attrib.get("id")
                if track_id_str is None:
                    continue
                track_id = int(track_id_str)

                # Look for bounding box: <box h="45" w="20" xc="100" yc="200"/>
                box_elem = obj_elem.find("box")
                if box_elem is None:
                    continue

                try:
                    w = float(box_elem.attrib.get("w", 0.0))
                    h = float(box_elem.attrib.get("h", 0.0))
                    xc = float(box_elem.attrib.get("xc", 0.0))
                    yc = float(box_elem.attrib.get("yc", 0.0))
                except ValueError:
                    continue

                x1 = xc - (w / 2.0)
                y1 = yc - (h / 2.0)
                x2 = xc + (w / 2.0)
                y2 = yc + (h / 2.0)

                bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                feet_point = self.compute_bottom_center(x1, y1, x2, y2)

                # Look for 3D world coordinates: <point x="10.2" y="-3.4"/>
                ground_coord_m: Optional[Tuple[float, float]] = None
                for pt_elem in obj_elem.iter("point"):
                    px = pt_elem.attrib.get("x")
                    py = pt_elem.attrib.get("y")
                    if px is not None and py is not None:
                        try:
                            ground_coord_m = (float(px), float(py))
                            break
                        except ValueError:
                            pass

                frames_dict[frame_idx].append(
                    TrackAnnotation(
                        track_id=track_id,
                        bbox=bbox,
                        feet_point=feet_point,
                        ground_coord_m=ground_coord_m,
                    )
                )

        return self._build_dto_list(frames_dict, sequence_id, camera_id, fps)

    def _parse_csv(
        self,
        csv_path: Path,
        sequence_id: str,
        camera_id: str,
        fps: float,
    ) -> List[FrameAnnotationDTO]:
        """Parse tabular/CSV PETS 2009 ground truth."""
        frames_dict: Dict[int, List[TrackAnnotation]] = defaultdict(list)

        with open(csv_path, "r", encoding="utf-8") as f:
            for row_idx, line in enumerate(f):
                line_str = line.split("#")[0].strip()
                if not line_str:
                    continue

                row = [col.strip() for col in line_str.split(",")]
                if len(row) < 6:
                    raise ValueError(
                        f"Malformed row {row_idx + 1} in {csv_path}: expected at least 6 fields, got {len(row)}"
                    )

                # Expected formats:
                # 1. MOT / PETS 2009 official benchmark format (>= 9 cols):
                #    frame, track_id, bb_left, bb_top, bb_width, bb_height, conf, X_w, Y_w, Z_w
                # 2. Simplified CSV format (6-8 cols):
                #    frame, track_id, x1, y1, x2, y2, [X_w, Y_w]
                try:
                    frame_idx = int(float(row[0].strip()))
                    track_id = int(float(row[1].strip()))
                    val2 = float(row[2].strip())
                    val3 = float(row[3].strip())
                    val4 = float(row[4].strip())
                    val5 = float(row[5].strip())

                    ground_coord_m: Optional[Tuple[float, float]] = None

                    if len(row) >= 9:
                        # MOT / PETS format: left, top, width, height, conf, X_w, Y_w, ...
                        x1 = val2
                        y1 = val3
                        x2 = x1 + val4
                        y2 = y1 + val5
                        xw = float(row[7].strip())
                        yw = float(row[8].strip())
                        ground_coord_m = (xw, yw)
                    else:
                        x1 = val2
                        y1 = val3
                        if val4 <= val2 or val5 <= val3:
                            # Width / height representation
                            x2 = x1 + val4
                            y2 = y1 + val5
                        else:
                            # Corner representation
                            x2 = val4
                            y2 = val5

                        if len(row) >= 8:
                            xw = float(row[6].strip())
                            yw = float(row[7].strip())
                            ground_coord_m = (xw, yw)
                except (IndexError, ValueError) as e:
                    raise ValueError(f"Malformed row {row_idx + 1} in {csv_path}: {row}") from e

                bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                feet_point = self.compute_bottom_center(x1, y1, x2, y2)

                frames_dict[frame_idx].append(
                    TrackAnnotation(
                        track_id=track_id,
                        bbox=bbox,
                        feet_point=feet_point,
                        ground_coord_m=ground_coord_m,
                    )
                )

        return self._build_dto_list(frames_dict, sequence_id, camera_id, fps)

    def _build_dto_list(
        self,
        frames_dict: Dict[int, List[TrackAnnotation]],
        sequence_id: str,
        camera_id: str,
        fps: float,
    ) -> List[FrameAnnotationDTO]:
        """Convert grouped frames dictionary into sorted list of FrameAnnotationDTO."""
        if not frames_dict:
            return []

        sorted_indices = sorted(frames_dict.keys())
        min_frame = sorted_indices[0]

        dto_list: List[FrameAnnotationDTO] = []
        for f_idx in sorted_indices:
            tracks = frames_dict[f_idx]
            timestamp_s = (f_idx - min_frame) / fps if fps > 0 else float(f_idx)

            dto_list.append(
                FrameAnnotationDTO(
                    dataset_name="pets2009",
                    sequence_id=sequence_id,
                    camera_id=camera_id,
                    frame_index=f_idx,
                    timestamp_s=round(timestamp_s, 4),
                    tracks=tracks,
                    total_count=len(tracks),
                )
            )

        return dto_list

    @staticmethod
    def _natural_sort_key(p: Union[str, Path]) -> Tuple[Any, ...]:
        """Extract alphanumeric segments for natural numerical sorting of file stems."""
        stem = p.stem if isinstance(p, Path) else Path(p).stem
        parts = re.split(r"(\d+)", stem)
        return tuple(int(part) if part.isdigit() else part.lower() for part in parts)

    def get_video_stream(
        self,
        sequence_path: Union[str, Path],
        pattern: str = "*.jpg",
        **kwargs: Any,
    ) -> Iterator[Path]:
        """Yield frame image file paths for PETS sequence in natural sorted order.

        Args:
            sequence_path: Sequence directory.
            pattern: File glob pattern (e.g. '*.jpg').
            **kwargs: Ignored keyword arguments.

        Returns:
            Iterator yielding Path instances for frames.

        Raises:
            FileNotFoundError: If sequence path does not exist.
        """
        path = Path(sequence_path)
        if not path.exists():
            raise FileNotFoundError(f"PETS 2009 sequence path does not exist: {path}")

        img_dir = path / "img" if (path / "img").is_dir() else path
        files = sorted(img_dir.glob(pattern), key=self._natural_sort_key)
        yield from files

    @staticmethod
    def load_frame(frame_path: Union[str, Path]) -> np.ndarray:
        """Load and decode a JPEG frame image into a BGR numpy array.

        Args:
            frame_path: Path to JPEG image file.

        Returns:
            np.ndarray of shape (H, W, 3) in BGR format.

        Raises:
            FileNotFoundError: If image file does not exist.
            ValueError: If image file cannot be decoded.
        """
        import cv2

        path = Path(frame_path)
        if not path.is_file():
            raise FileNotFoundError(f"Frame image not found: {path}")

        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Corrupted or invalid frame image: {path}")
        return img

    @staticmethod
    def parse_calibration_xml(xml_path: Union[str, Path]) -> Dict[str, Any]:
        """Parse PETS 2009 camera calibration XML metadata (e.g. View_001.xml).

        Args:
            xml_path: Path to calibration XML file.

        Returns:
            Dictionary containing camera_id, image dimensions (width, height),
            intrinsic parameters, and extrinsic parameters.

        Raises:
            FileNotFoundError: If calibration file is missing.
            ValueError: If XML syntax is malformed.
        """
        path = Path(xml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Calibration XML file not found: {path}")

        try:
            tree = ET.parse(path)
            root = tree.getroot()
        except ET.ParseError as e:
            raise ValueError(f"Malformed calibration XML in {path}: {e}") from e

        camera_id = root.attrib.get("name") or root.attrib.get("id") or path.stem

        def _find_elem(tag_name: str) -> Optional[ET.Element]:
            for child in root:
                if child.tag.lower() == tag_name.lower():
                    return child
            return root.find(tag_name)

        geom_elem = _find_elem("geometry")
        intr_elem = _find_elem("intrinsic")
        extr_elem = _find_elem("extrinsic")

        def _get_val(elem: Optional[ET.Element], key: str, default: Optional[float] = None) -> Optional[float]:
            if elem is not None:
                # 1. Check XML attributes (case-insensitive)
                for attr_k, attr_v in elem.attrib.items():
                    if attr_k.lower() == key.lower():
                        try:
                            return float(attr_v.strip())
                        except ValueError:
                            pass
                # 2. Check child tags
                child = elem.find(key)
                if child is not None and child.text:
                    try:
                        return float(child.text.strip())
                    except ValueError:
                        pass
            return default

        width = int(_get_val(geom_elem, "width", 768.0) or 768)
        height = int(_get_val(geom_elem, "height", 576.0) or 576)

        f_val = (
            _get_val(intr_elem, "focal")
            or _get_val(intr_elem, "f")
            or _get_val(geom_elem, "f")
            or _get_val(geom_elem, "focal")
        )
        cx_val = _get_val(intr_elem, "cx") or _get_val(geom_elem, "cx", width / 2.0)
        cy_val = _get_val(intr_elem, "cy") or _get_val(geom_elem, "cy", height / 2.0)
        sx_val = _get_val(intr_elem, "sx") or _get_val(geom_elem, "sx", 1.0)
        sy_val = _get_val(intr_elem, "sy") or _get_val(geom_elem, "sy", 1.0)
        kappa_val = _get_val(intr_elem, "kappa1") or _get_val(geom_elem, "kappa1", 0.0)

        nc_val = _get_val(geom_elem, "ncx") or _get_val(geom_elem, "nc", float(width))
        nr_val = _get_val(geom_elem, "nfx") or _get_val(geom_elem, "nr", float(height))

        intrinsics: Dict[str, Any] = {
            "nc": nc_val,
            "nr": nr_val,
            "sx": sx_val,
            "sy": sy_val,
            "cx": cx_val,
            "cy": cy_val,
            "f": f_val,
            "kappa1": kappa_val,
        }

        extr_container = extr_elem if extr_elem is not None else geom_elem
        extrinsics: Dict[str, Any] = {
            "tx": _get_val(extr_container, "tx"),
            "ty": _get_val(extr_container, "ty"),
            "tz": _get_val(extr_container, "tz"),
            "rx": _get_val(extr_container, "rx"),
            "ry": _get_val(extr_container, "ry"),
            "rz": _get_val(extr_container, "rz"),
        }

        return {
            "camera_id": camera_id,
            "width": width,
            "height": height,
            "intrinsics": intrinsics,
            "extrinsics": extrinsics,
        }

    def extract_temporal_windows(
        self,
        sequence_path: Union[str, Path],
        sequence_id: str,
        window_size_frames: int = 10,
        stride_frames: int = 10,
        fps: Optional[float] = None,
        camera_id: Optional[str] = "View_001",
        max_windows: Optional[int] = None,
    ) -> List[TemporalWindow]:
        """Extract temporal sliding windows from an image sequence directory.

        Args:
            sequence_path: Directory containing JPEG sequence frames.
            sequence_id: Unique sequence identifier (e.g. 'PETS2009-S2L1').
            window_size_frames: Number of frames per window (default 10).
            stride_frames: Step size in frames between consecutive windows (default 10).
            fps: Sequence frame rate (defaults to adapter fps, e.g. 7.0 or 25.0).
            camera_id: Camera viewpoint identifier (default 'View_001').
            max_windows: Optional limit on extracted windows.

        Returns:
            List of validated TemporalWindow objects.
        """
        from crowdflow_dna.annotation.workflow import WindowExtractor

        path = Path(sequence_path)
        if not path.is_dir():
            raise FileNotFoundError(f"Sequence directory not found: {path}")

        frames = list(self.get_video_stream(path))
        total_frames = len(frames)
        effective_fps = float(fps) if fps is not None else self.fps

        extractor = WindowExtractor(
            window_size_frames=window_size_frames,
            stride_frames=stride_frames,
        )
        return extractor.extract_windows(
            sequence_id=sequence_id,
            total_frames=total_frames,
            fps=effective_fps,
            camera_id=camera_id,
            max_windows=max_windows,
        )

    def validate_integrity(self, target_path: Union[str, Path]) -> bool:
        """Validate structure of PETS 2009 sequence directory.

        Args:
            target_path: Path to sequence folder.

        Returns:
            True if sequence contains valid ground-truth file and frames, False otherwise.
        """
        path = Path(target_path)
        if not path.is_dir():
            return False

        has_xml = any(path.glob("*.xml")) or (
            any((path / "gt").glob("*.xml")) if (path / "gt").is_dir() else False
        )
        has_csv = (
            any(path.glob("*.csv"))
            or any(path.glob("*.txt"))
            or (any((path / "gt").glob("*.txt")) if (path / "gt").is_dir() else False)
        )
        if not (has_xml or has_csv):
            return False

        candidate_dirs = [path]
        for sub in ("img", "S2_L1_View_001", "S2_L2_View_001"):
            if (path / sub).is_dir():
                candidate_dirs.append(path / sub)
                if (path / sub / "img1").is_dir():
                    candidate_dirs.append(path / sub / "img1")
        has_images = any(
            any(d.glob("*.jpg")) or any(d.glob("*.jpeg")) or any(d.glob("*.png"))
            for d in candidate_dirs
        )
        return has_images
