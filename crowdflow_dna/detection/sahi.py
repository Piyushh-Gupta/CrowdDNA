"""Sliced (SAHI-style) pedestrian detector for dense and small-object scenes.

Slices high-resolution surveillance frames into overlapping patches, runs batched
YOLOv8 inference across patches (and optionally the full downscaled frame for large
foreground pedestrians), and merges duplicate boxes via Non-Maximum Suppression (NMS)
and Intersection-over-Smaller-Area (IoS) deduplication.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from crowdflow_dna.detection.detector import BoundingBox, Yolov8Detector

logger = logging.getLogger(__name__)


def compute_slice_windows(
    image_width: int,
    image_height: int,
    slice_width: int = 640,
    slice_height: int = 640,
    overlap_ratio: float = 0.20,
) -> List[Tuple[int, int, int, int]]:
    """Compute overlapping (x1, y1, x2, y2) crop windows covering an image."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")
    if slice_width <= 0 or slice_height <= 0:
        raise ValueError(f"Invalid slice dimensions: {slice_width}x{slice_height}")
    if not 0.0 <= overlap_ratio < 0.9:
        raise ValueError(f"overlap_ratio must be in [0.0, 0.9), got {overlap_ratio}")

    if image_width <= slice_width and image_height <= slice_height:
        return [(0, 0, image_width, image_height)]

    step_x = max(1, int(round(slice_width * (1.0 - overlap_ratio))))
    step_y = max(1, int(round(slice_height * (1.0 - overlap_ratio))))

    windows: List[Tuple[int, int, int, int]] = []
    y1 = 0
    while True:
        y2 = min(image_height, y1 + slice_height)
        eff_y1 = max(0, y2 - slice_height)

        x1 = 0
        while True:
            x2 = min(image_width, x1 + slice_width)
            eff_x1 = max(0, x2 - slice_width)
            windows.append((eff_x1, eff_y1, x2, y2))
            if x2 >= image_width:
                break
            x1 += step_x

        if y2 >= image_height:
            break
        y1 += step_y

    # Preserve order while deduplicating identical terminal slices
    return list(dict.fromkeys(windows))


def merge_boxes_nms_ios(
    boxes: List[BoundingBox],
    iou_threshold: float = 0.50,
    ios_threshold: float = 0.65,
) -> List[BoundingBox]:
    """Deduplicate overlapping boxes using greedy NMS + IoS suppression."""
    if not boxes:
        return []

    arr = np.array(boxes, dtype=np.float64)
    order = np.argsort(-arr[:, 4])  # descending confidence
    arr = arr[order]

    areas = np.maximum(0.0, arr[:, 2] - arr[:, 0]) * np.maximum(0.0, arr[:, 3] - arr[:, 1])
    kept: List[BoundingBox] = []
    suppressed = np.zeros(len(arr), dtype=bool)

    for i in range(len(arr)):
        if suppressed[i]:
            continue
        box_i = arr[i]
        kept.append(
            (
                float(box_i[0]),
                float(box_i[1]),
                float(box_i[2]),
                float(box_i[3]),
                float(box_i[4]),
                int(box_i[5]),
            )
        )
        if i + 1 >= len(arr):
            break

        rest = arr[i + 1 :]
        ix1 = np.maximum(box_i[0], rest[:, 0])
        iy1 = np.maximum(box_i[1], rest[:, 1])
        ix2 = np.minimum(box_i[2], rest[:, 2])
        iy2 = np.minimum(box_i[3], rest[:, 3])

        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[i] + areas[i + 1 :] - inter
        min_area = np.minimum(areas[i], areas[i + 1 :])

        iou = np.where(union > 0.0, inter / union, 0.0)
        ios = np.where(min_area > 0.0, inter / min_area, 0.0)

        suppress_mask = (iou >= iou_threshold) | (ios >= ios_threshold)
        suppressed[i + 1 :] |= suppress_mask

    return kept


class SlicedYolov8Detector:
    """SAHI-style multi-tile wrapper around Yolov8Detector."""

    def __init__(
        self,
        base_detector: Optional[Yolov8Detector] = None,
        slice_width: int = 960,
        slice_height: int = 960,
        overlap_ratio: float = 0.20,
        include_full_frame: bool = True,
        merge_iou_threshold: float = 0.50,
        merge_ios_threshold: float = 0.65,
        patch_imgsz: int = 640,
        full_frame_imgsz: int = 1280,
    ) -> None:
        self.detector = base_detector or Yolov8Detector()
        self.slice_width = int(slice_width)
        self.slice_height = int(slice_height)
        self.overlap_ratio = float(overlap_ratio)
        self.include_full_frame = bool(include_full_frame)
        self.merge_iou_threshold = float(merge_iou_threshold)
        self.merge_ios_threshold = float(merge_ios_threshold)
        self.patch_imgsz = int(patch_imgsz)
        self.full_frame_imgsz = int(full_frame_imgsz)

    @property
    def device(self) -> str:
        """Expose underlying detector execution device."""
        return self.detector.device

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
    ) -> List[BoundingBox]:
        """Run sliced + optional global detection and merge overlapping boxes."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        eff_conf = (
            float(conf_threshold)
            if conf_threshold is not None
            else self.detector._confidence_threshold
        )
        eff_patch_imgsz = int(imgsz) if imgsz is not None else self.patch_imgsz

        windows = compute_slice_windows(
            image_width=w,
            image_height=h,
            slice_width=self.slice_width,
            slice_height=self.slice_height,
            overlap_ratio=self.overlap_ratio,
        )

        crops = [frame[y1:y2, x1:x2] for (x1, y1, x2, y2) in windows]
        all_boxes: List[BoundingBox] = []

        # Batched patch inference through underlying Ultralytics model
        results = self.detector._model(
            crops,
            verbose=False,
            device=self.detector.device,
            imgsz=eff_patch_imgsz,
            conf=eff_conf,
        )
        for (ox, oy, _, _), res in zip(windows, results):
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clses = boxes.cls.cpu().numpy()
            for (bx1, by1, bx2, by2), c, cid in zip(xyxy, confs, clses):
                if int(cid) == 0 and float(c) >= eff_conf:
                    all_boxes.append(
                        (
                            float(bx1 + ox),
                            float(by1 + oy),
                            float(bx2 + ox),
                            float(by2 + oy),
                            float(c),
                            0,
                        )
                    )

        if self.include_full_frame and len(windows) > 1:
            global_boxes = self.detector.detect(
                frame,
                conf_threshold=eff_conf,
                imgsz=self.full_frame_imgsz,
            )
            all_boxes.extend(global_boxes)

        return merge_boxes_nms_ios(
            all_boxes,
            iou_threshold=self.merge_iou_threshold,
            ios_threshold=self.merge_ios_threshold,
        )
