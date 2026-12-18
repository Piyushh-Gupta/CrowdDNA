"""Pedestrian detection module for CrowdFlow DNA.

Wraps YOLOv8 nano to detect pedestrians in individual video frames
extracted by the Ingestion module, producing bounding boxes for the
Tracking module.
"""

import logging
import threading
from typing import List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from crowdflow_dna import config
from crowdflow_dna.device import get_safe_device
from crowdflow_dna.errors import ModelInferenceError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------

# BoundingBox represents a single pedestrian detection.
# Components (all absolute pixel coordinates unless noted):
#   x1, y1  – top-left corner of the bounding box (float)
#   x2, y2  – bottom-right corner of the bounding box (float)
#   confidence – YOLO confidence score in range [0.0, 1.0] (float)
#   class_id   – COCO class index; 0 = person (int)
#
# Downstream consumers (Tracking module) must accept this exact tuple shape.
BoundingBox = Tuple[float, float, float, float, float, int]

# COCO class index for "person". Detections with any other class_id are
# discarded by this module and never passed downstream.
_PERSON_CLASS_ID: int = 0
_TORCH_LOAD_LOCK = threading.Lock()


class Yolov8Detector:
    """Detects pedestrians in individual video frames using YOLOv8 nano.

    Wraps the ultralytics YOLO model, filtering all results to only return
    person detections (class_id == 0) that meet the configured confidence
    threshold. Other classes are silently discarded.

    Example usage::

        detector = Yolov8Detector()
        detections: List[BoundingBox] = detector.detect(frame)
        # detections == [(x1, y1, x2, y2, conf, 0), ...]
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        iou_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
        half: bool = False,
    ) -> None:
        """Initialise the detector and load YOLO model weights.

        Args:
            model_path: Path or hub-name of the YOLO model weights file.
                Defaults to ``'yolov8n.pt'``, which ultralytics downloads
                automatically on first use.
            device: Target torch device ('cpu', 'cuda', etc.). If None,
                auto-detects and falls back to 'cpu' if CUDA capability is unsupported.
            conf_threshold: Minimum confidence threshold. Defaults to None
                (which uses ``config.CONFIDENCE_THRESHOLD``).
            imgsz: Input resolution size for inference (defaults to
                ``config.DETECTOR_IMGSZ`` on CUDA or ``config.DETECTOR_CPU_IMGSZ`` on CPU).
            iou_threshold: NMS IoU threshold (defaults to ``config.NMS_IOU_THRESHOLD``).
            max_det: Maximum detections per frame (defaults to ``config.DETECTOR_MAX_DET``).
            half: Enable FP16 half precision on compatible CUDA devices.

        Raises:
            ModelInferenceError: If the model file cannot be found or
                the weights fail to load.
        """
        self._confidence_threshold: float = (
            float(conf_threshold) if conf_threshold is not None else float(config.CONFIDENCE_THRESHOLD)
        )
        self.device: str = str(get_safe_device(requested=device))
        default_imgsz = (
            int(getattr(config, "DETECTOR_IMGSZ", 1600))
            if self.device.startswith("cuda")
            else int(getattr(config, "DETECTOR_CPU_IMGSZ", 1280))
        )
        self.imgsz: int = int(imgsz) if imgsz is not None else default_imgsz
        self.iou_threshold: float = (
            float(iou_threshold)
            if iou_threshold is not None
            else float(getattr(config, "NMS_IOU_THRESHOLD", 0.65))
        )
        self.max_det: int = (
            int(max_det) if max_det is not None else int(getattr(config, "DETECTOR_MAX_DET", 1000))
        )
        self.half: bool = bool(half and self.device.startswith("cuda"))
        self.model_path: str = str(model_path)

        # PyTorch defaults to weights_only=True which breaks older YOLO weights.
        # Guard the temporary torch.load wrapper under a lock for concurrent startup.
        try:
            with _TORCH_LOAD_LOCK:
                _original_load = torch.load

                def _safe_load(*args, **kwargs):
                    if "weights_only" not in kwargs:
                        kwargs["weights_only"] = False
                    return _original_load(*args, **kwargs)

                try:
                    torch.load = _safe_load
                    self._model: YOLO = YOLO(model_path)
                finally:
                    torch.load = _original_load
        except Exception as exc:
            raise ModelInferenceError(
                f"Failed to load YOLO model from '{model_path}': {exc}"
            ) from exc

        logger.info(
            "Yolov8Detector initialised with model=%s, imgsz=%d, conf=%.2f, nms_iou=%.2f, max_det=%d, device=%s",
            model_path,
            self.imgsz,
            self._confidence_threshold,
            self.iou_threshold,
            self.max_det,
            self.device,
        )

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        iou_threshold: Optional[float] = None,
        max_det: Optional[int] = None,
    ) -> List[BoundingBox]:
        """Detect pedestrians in a single video frame.

        Args:
            frame: A BGR image as a NumPy ndarray (H, W, 3), as returned by
                ``VideoIngestor.load()``.
            conf_threshold: Optional override for the confidence threshold.
            imgsz: Optional override for the image resolution size.
            iou_threshold: Optional override for NMS IoU threshold.
            max_det: Optional override for maximum detections per frame.

        Returns:
            A list of :data:`BoundingBox` tuples
            ``(x1, y1, x2, y2, confidence, class_id)`` containing only
            person detections (``class_id == 0``) that exceed
            the confidence threshold. Returns an empty list when no
            qualifying pedestrians are present; never raises in that case.

        Raises:
            ModelInferenceError: If the underlying YOLO call raises an
                unexpected exception.
        """
        effective_conf = float(conf_threshold) if conf_threshold is not None else self._confidence_threshold
        effective_imgsz = int(imgsz) if imgsz is not None else self.imgsz
        effective_iou = float(iou_threshold) if iou_threshold is not None else self.iou_threshold
        effective_max_det = int(max_det) if max_det is not None else self.max_det

        try:
            results = self._model(
                frame,
                verbose=False,
                device=self.device,
                imgsz=effective_imgsz,
                conf=effective_conf,
                iou=effective_iou,
                max_det=effective_max_det,
                classes=[_PERSON_CLASS_ID],
                half=self.half,
            )
        except Exception as exc:
            raise ModelInferenceError(
                f"YOLO inference failed on the provided frame: {exc}"
            ) from exc

        detections: List[BoundingBox] = []

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            # Move tensors to CPU and convert to NumPy once per result.
            xyxy: np.ndarray = boxes.xyxy.cpu().numpy()   # shape (N, 4)
            confs: np.ndarray = boxes.conf.cpu().numpy()  # shape (N,)
            clses: np.ndarray = boxes.cls.cpu().numpy()   # shape (N,)

            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clses):
                if int(cls_id) != _PERSON_CLASS_ID:
                    continue
                if float(conf) + 1e-6 < effective_conf:
                    continue
                detections.append((
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                    float(conf),
                    int(cls_id),
                ))

        logger.debug("detect(): %d person(s) found in frame", len(detections))
        return detections
