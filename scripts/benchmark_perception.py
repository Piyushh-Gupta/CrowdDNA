"""Perception and tracking benchmark execution script for CrowdDNA M3.

Executes standardized evaluation of YOLOv8 detector and IoU ByteTracker against
authentic public benchmark ground truth on:
- PETS 2009 S2_L1 (View 001)
- MOT20-01 (Tuning Sequence)
- MOT20-02 (Extreme Density Evaluation Sequence)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from crowdflow_dna.dataset.adapters.pets2009 import PETS2009Adapter
from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluationResult,
    PerceptionEvaluator,
)
from crowdflow_dna.tracking.tracker import ByteTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark_perception")


def benchmark_sequence(
    sequence_id: str,
    frames_dir: Path,
    gt_records: List[GroundTruthRecord],
    detector: Yolov8Detector,
    tracker: ByteTracker,
    max_frames: Optional[int] = None,
    fps: float = 25.0,
) -> PerceptionEvaluationResult:
    """Run detector and tracker on sequence frames and evaluate against ground truth.

    Args:
        sequence_id: Unique sequence identifier.
        frames_dir: Directory containing ordered frame images.
        gt_records: Ground truth records for sequence.
        detector: Initialized Yolov8Detector instance.
        tracker: Initialized ByteTracker instance.
        max_frames: Optional frame limit.
        fps: Video frame rate.

    Returns:
        PerceptionEvaluationResult containing all detection and tracking metrics.
    """
    logger.info("Starting perception benchmark for %s...", sequence_id)

    # Sort frame files naturally
    img_files = sorted(
        list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")),
        key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
    )

    if max_frames is not None:
        img_files = img_files[:max_frames]

    logger.info("Found %d frames to process in %s", len(img_files), frames_dir)

    all_preds: List[DetectionRecord] = []
    t_start = time.time()
    t_det_total = 0.0
    t_track_total = 0.0

    for idx, img_path in enumerate(img_files):
        frame_idx = idx + 1
        frame = cv2.imread(str(img_path))
        if frame is None:
            logger.warning("Could not read frame %s", img_path)
            continue

        # Detection
        t0 = time.time()
        raw_detections = detector.detect(frame)
        t_det_total += time.time() - t0

        # Tracking
        t1 = time.time()
        tracks = tracker.update(raw_detections)
        t_track_total += time.time() - t1

        # Map tracked items to DetectionRecord
        # Each track has track_id and bbox (x1, y1, x2, y2)
        # Match back confidence from raw_detections where possible
        det_map = {(round(d[0], 1), round(d[1], 1)): d[4] for d in raw_detections}

        for trk in tracks:
            key = (round(trk.bbox[0], 1), round(trk.bbox[1], 1))
            conf = det_map.get(key, 0.85)

            all_preds.append(
                DetectionRecord(
                    frame_index=frame_idx,
                    bbox=trk.bbox,
                    confidence=conf,
                    track_id=trk.track_id,
                    class_id=0,
                )
            )

        if (idx + 1) % 100 == 0 or (idx + 1) == len(img_files):
            elapsed = time.time() - t_start
            fps_proc = (idx + 1) / elapsed
            logger.info("  Processed [%d/%d] frames (%.1f FPS)", idx + 1, len(img_files), fps_proc)

    total_time = time.time() - t_start
    avg_fps = len(img_files) / total_time if total_time > 0 else 0.0

    # Filter GT records to processed frame range
    if max_frames is not None:
        eval_gt = [g for g in gt_records if g.frame_index <= max_frames]
    else:
        eval_gt = gt_records

    logger.info("Evaluating predictions (%d) against ground truth (%d)...", len(all_preds), len(eval_gt))
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    metadata = {
        "sequence_id": sequence_id,
        "processed_frames": len(img_files),
        "total_time_s": round(total_time, 2),
        "avg_fps": round(avg_fps, 2),
        "detection_latency_ms": round(t_det_total / len(img_files) * 1000, 2) if img_files else 0.0,
        "tracking_latency_ms": round(t_track_total / len(img_files) * 1000, 2) if img_files else 0.0,
        "detector_model": "yolov8n",
        "tracker_algorithm": "Hungarian-IoU (ByteTrack variant)",
    }

    result = evaluator.evaluate_sequence(
        sequence_id=sequence_id,
        predictions=all_preds,
        ground_truth=eval_gt,
        metadata=metadata,
    )

    logger.info("Benchmark complete for %s: MOTA=%.4f, IDF1=%.4f, HOTA=%.4f, AP50=%.4f",
                sequence_id, result.tracking.mota, result.tracking.idf1, result.tracking.hota, result.detection.ap50)

    return result


def load_pets09_ground_truth(gt_path: Path) -> List[GroundTruthRecord]:
    """Parse PETS 2009 ground truth file into GroundTruthRecord list."""
    adapter = PETS2009Adapter(fps=7.0)
    dtos = adapter.parse_annotations(gt_path, sequence_id="S2_L1")
    records: List[GroundTruthRecord] = []
    for dto in dtos:
        for trk in dto.tracks:
            records.append(
                GroundTruthRecord(
                    frame_index=dto.frame_index,
                    track_id=trk.track_id,
                    bbox=(trk.bbox.x1, trk.bbox.y1, trk.bbox.x2, trk.bbox.y2),
                    visibility=1.0,
                    class_id=1,
                    ignore=False,
                )
            )
    return records


def load_mot20_ground_truth(gt_path: Path) -> List[GroundTruthRecord]:
    """Parse MOT20 ground truth into GroundTruthRecord list with ignore flags."""
    records: List[GroundTruthRecord] = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.split("#")[0].strip()
            if not line_str:
                continue
            cols = [c.strip() for c in line_str.split(",")]
            if len(cols) < 6:
                continue
            frame_idx = int(float(cols[0]))
            track_id = int(float(cols[1]))
            x = float(cols[2])
            y = float(cols[3])
            w = float(cols[4])
            h = float(cols[5])
            conf = float(cols[6]) if len(cols) > 6 else 1.0
            class_id = int(float(cols[7])) if len(cols) > 7 else 1
            vis = float(cols[8]) if len(cols) > 8 else 1.0

            # In MOT20:
            # class 1 = active pedestrian
            # class 2 = person on vehicle
            # class 7 = static person
            # class 8 = distractor
            # class 12 = reflection
            # If class != 1 or conf == 0 or vis < 0.1, mark ignore=True (evaluated standardly)
            is_pedestrian = (class_id == 1)
            is_active = (conf > 0) and (vis >= 0.1)
            should_ignore = not (is_pedestrian and is_active)

            records.append(
                GroundTruthRecord(
                    frame_index=frame_idx,
                    track_id=track_id,
                    bbox=(x, y, x + w, y + h),
                    visibility=vis,
                    class_id=class_id,
                    ignore=should_ignore,
                )
            )
    return records


def run_full_benchmark(output_json: Path) -> Dict[str, Any]:
    """Execute benchmarks across PETS09 and MOT20 sequences."""
    results: Dict[str, Any] = {}

    # 1. Benchmark PETS09 S2_L1 (795 frames)
    pets_gt_path = Path("data/raw/pets2009/gt/gt.txt")
    pets_img_dir = Path("data/raw/pets2009/S2_L1_View_001")
    if pets_gt_path.exists() and pets_img_dir.exists():
        pets_gt = load_pets09_ground_truth(pets_gt_path)
        detector = Yolov8Detector(model_path="yolov8n.pt")
        tracker = ByteTracker()
        pets_res = benchmark_sequence(
            sequence_id="PETS09-S2L1",
            frames_dir=pets_img_dir,
            gt_records=pets_gt,
            detector=detector,
            tracker=tracker,
            max_frames=795,
            fps=7.0,
        )
        results["PETS09-S2L1"] = {
            "metadata": pets_res.metadata,
            "detection": pets_res.detection.__dict__,
            "tracking": pets_res.tracking.__dict__,
        }

    # 2. Benchmark MOT20-01 (429 frames, tuning sequence)
    mot01_gt_path = Path("data/raw/mot20/train/MOT20-01/gt/gt.txt")
    mot01_img_dir = Path("data/raw/mot20/train/MOT20-01/img1")
    if mot01_gt_path.exists() and mot01_img_dir.exists():
        mot01_gt = load_mot20_ground_truth(mot01_gt_path)
        detector = Yolov8Detector(model_path="yolov8n.pt")
        tracker = ByteTracker()
        mot01_res = benchmark_sequence(
            sequence_id="MOT20-01",
            frames_dir=mot01_img_dir,
            gt_records=mot01_gt,
            detector=detector,
            tracker=tracker,
            max_frames=429,
            fps=25.0,
        )
        results["MOT20-01"] = {
            "metadata": mot01_res.metadata,
            "detection": mot01_res.detection.__dict__,
            "tracking": mot01_res.tracking.__dict__,
        }

    # 3. Benchmark MOT20-02 (500 frames representative evaluation sequence)
    mot02_gt_path = Path("data/raw/mot20/train/MOT20-02/gt/gt.txt")
    mot02_img_dir = Path("data/raw/mot20/train/MOT20-02/img1")
    if mot02_gt_path.exists() and mot02_img_dir.exists():
        mot02_gt = load_mot20_ground_truth(mot02_gt_path)
        detector = Yolov8Detector(model_path="yolov8n.pt")
        tracker = ByteTracker()
        mot02_res = benchmark_sequence(
            sequence_id="MOT20-02",
            frames_dir=mot02_img_dir,
            gt_records=mot02_gt,
            detector=detector,
            tracker=tracker,
            max_frames=500,  # 500 dense frames for comprehensive benchmark
            fps=25.0,
        )
        results["MOT20-02"] = {
            "metadata": mot02_res.metadata,
            "detection": mot02_res.detection.__dict__,
            "tracking": mot02_res.tracking.__dict__,
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved complete benchmark results to %s", output_json)
    return results


if __name__ == "__main__":
    out_file = Path("docs/m3/benchmark_results.json")
    run_full_benchmark(out_file)
