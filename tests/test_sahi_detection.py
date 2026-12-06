"""Unit tests for SlicedYolov8Detector (SAHI-style tiled pedestrian detection)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from crowdflow_dna.detection.sahi import (
    SlicedYolov8Detector,
    compute_slice_windows,
    merge_boxes_nms_ios,
)


def test_compute_slice_windows_covers_full_1080p_frame() -> None:
    """Sliding slices must cover all edge pixels of a 1920x1080 frame cleanly."""
    windows = compute_slice_windows(1920, 1080, slice_width=960, slice_height=960, overlap_ratio=0.20)
    assert len(windows) >= 4
    assert windows[0] == (0, 0, 960, 960)
    assert any(x2 == 1920 and y2 == 1080 for (_, _, x2, y2) in windows)


def test_merge_boxes_nms_ios_suppresses_duplicates() -> None:
    """NMS + IoS deduplication must suppress overlapping and contained duplicate detections."""
    boxes = [
        (100.0, 100.0, 200.0, 300.0, 0.90, 0),
        (102.0, 102.0, 198.0, 298.0, 0.70, 0),  # near duplicate
        (120.0, 130.0, 180.0, 250.0, 0.60, 0),  # nested partial fragment (high IoS)
        (400.0, 100.0, 480.0, 280.0, 0.85, 0),  # distinct pedestrian
    ]
    merged = merge_boxes_nms_ios(boxes, iou_threshold=0.50, ios_threshold=0.65)
    assert len(merged) == 2
    assert merged[0][4] == 0.90
    assert merged[1][4] == 0.85


def test_sliced_detector_offsets_and_merges_with_mock() -> None:
    """Verify patch box coordinates are translated back to full-frame coordinate space."""
    mock_base = MagicMock()
    mock_base.device = "cpu"
    mock_base._confidence_threshold = 0.25

    def fake_model_call(crops, **kwargs):
        results = []
        for idx, _ in enumerate(crops):
            res = MagicMock()
            boxes = MagicMock()
            if idx == 1:
                boxes.__len__ = MagicMock(return_value=1)
                boxes.xyxy.cpu().numpy.return_value = np.array([[10.0, 20.0, 60.0, 140.0]], dtype=np.float32)
                boxes.conf.cpu().numpy.return_value = np.array([0.82], dtype=np.float32)
                boxes.cls.cpu().numpy.return_value = np.array([0.0], dtype=np.float32)
            else:
                boxes.__len__ = MagicMock(return_value=0)
            res.boxes = boxes
            results.append(res)
        return results

    mock_base._model.side_effect = fake_model_call
    mock_base.detect.return_value = [(400.0, 100.0, 450.0, 220.0, 0.75, 0)]

    sahi = SlicedYolov8Detector(
        base_detector=mock_base,
        slice_width=640,
        slice_height=640,
        overlap_ratio=0.0,
        include_full_frame=True,
    )
    frame = np.zeros((640, 1280, 3), dtype=np.uint8)
    out = sahi.detect(frame)
    # Patch index 1 starts at x_offset=640 -> x1=650, x2=700; plus global box at 400..450
    xs = sorted([b[0] for b in out])
    assert xs == [400.0, 650.0]


def test_sliced_detector_skips_redundant_full_frame_on_single_window() -> None:
    """When frame fits in 1 slice (len(windows)==1), full-frame pass must not execute redundantly."""
    mock_base = MagicMock()
    mock_base.device = "cpu"
    mock_base._confidence_threshold = 0.25

    res = MagicMock()
    res.boxes = MagicMock()
    res.boxes.__len__ = MagicMock(return_value=1)
    res.boxes.xyxy.cpu().numpy.return_value = np.array([[50.0, 60.0, 100.0, 160.0]], dtype=np.float32)
    res.boxes.conf.cpu().numpy.return_value = np.array([0.88], dtype=np.float32)
    res.boxes.cls.cpu().numpy.return_value = np.array([0.0], dtype=np.float32)
    mock_base._model.return_value = [res]

    sahi = SlicedYolov8Detector(
        base_detector=mock_base,
        slice_width=960,
        slice_height=960,
        include_full_frame=True,
    )
    small_frame = np.zeros((576, 768, 3), dtype=np.uint8)
    out = sahi.detect(small_frame)
    assert len(out) == 1
    mock_base.detect.assert_not_called()
