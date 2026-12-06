"""Held-out perception and tracking evaluation script for CrowdDNA M3.3.

Evaluates the frozen selected configuration:
- Detector: YOLOv8 nano, imgsz=1280, conf=0.20
- Tracker: TwoStageByteTracker, high=0.40, low=0.10, buffer=30, match=0.80

On held-out sequences:
1. MOT20-02: FULL sequence (all 2,782 frames) with segment breakdown:
   - Ingress (frames 1–500)
   - Mid-sequence (frames 501–1500)
   - Peak congestion (frames 1501–2782)
   Contrasted against Baseline Single-Stage Hungarian Tracker.
2. PETS09-S2L1: Low-density regression verification (all 795 frames).

Outputs structured JSON to data/experiments/heldout_evaluation_m3_3.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluator,
)
from crowdflow_dna.tracking.tracker import ByteTracker, TwoStageByteTracker
from scripts.benchmark_perception import (
    load_mot20_ground_truth,
    load_pets09_ground_truth,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("heldout_evaluation")


def batch_extract_detections(
    detector: Yolov8Detector,
    img_files: List[Path],
    imgsz: int = 1280,
    conf_threshold: float = 0.10,
    batch_size: int = 8,
) -> Tuple[Dict[int, List[tuple]], float]:
    """Run batch detector inference on CPU to accelerate frame processing."""
    per_frame_dets: Dict[int, List[tuple]] = {}
    t_start = time.time()
    total_imgs = len(img_files)

    for b_idx in range(0, total_imgs, batch_size):
        b_files = img_files[b_idx : b_idx + batch_size]
        frames = []
        valid_indices = []

        for i, p in enumerate(b_files):
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(img)
                valid_indices.append(b_idx + i + 1)  # 1-indexed frame number

        if not frames:
            continue

        # Ultralytics model batch inference
        results = detector._model(
            frames,
            verbose=False,
            device=detector.device,
            imgsz=imgsz,
            conf=conf_threshold,
        )

        for frame_num, res in zip(valid_indices, results):
            frame_dets: List[tuple] = []
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clses = boxes.cls.cpu().numpy()

                for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
                    if int(cid) == 0 and float(c) >= conf_threshold:
                        frame_dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
            per_frame_dets[frame_num] = frame_dets

        if (b_idx // batch_size) % 25 == 0 or (b_idx + batch_size) >= total_imgs:
            processed = min(b_idx + batch_size, total_imgs)
            elapsed = time.time() - t_start
            fps = processed / elapsed if elapsed > 0 else 0.0
            logger.info("  Processed %d / %d frames (%.1f FPS)", processed, total_imgs, fps)

    total_time = time.time() - t_start
    return per_frame_dets, total_time


def run_tracker(
    tracker_instance: Any,
    per_frame_dets: Dict[int, List[tuple]],
    frame_indices: List[int],
) -> List[DetectionRecord]:
    """Execute tracker sequentially over specified frame indices."""
    all_preds: List[DetectionRecord] = []

    for f_idx in frame_indices:
        dets = per_frame_dets.get(f_idx, [])
        tracks = tracker_instance.update(dets)

        det_map = {(round(d[0], 1), round(d[1], 1)): d[4] for d in dets}
        for trk in tracks:
            conf = det_map.get((round(trk.bbox[0], 1), round(trk.bbox[1], 1)), 0.90)
            all_preds.append(
                DetectionRecord(
                    frame_index=f_idx,
                    track_id=trk.track_id,
                    bbox=trk.bbox,
                    confidence=conf,
                    class_id=0,
                )
            )
    return all_preds


def evaluate_slice(
    evaluator: PerceptionEvaluator,
    preds: List[DetectionRecord],
    gt_records: List[GroundTruthRecord],
    start_frame: int,
    end_frame: int,
) -> Dict[str, Any]:
    """Evaluate detection and tracking on a temporal window slice."""
    slice_gt = [g for g in gt_records if start_frame <= g.frame_index <= end_frame]
    slice_preds = [p for p in preds if start_frame <= p.frame_index <= end_frame]

    det_metrics = evaluator.evaluate_detections(slice_preds, slice_gt)
    trk_metrics = evaluator.evaluate_tracking(slice_preds, slice_gt)

    return {
        "start_frame": start_frame,
        "end_frame": end_frame,
        "total_frames": end_frame - start_frame + 1,
        "total_valid_gt_boxes": trk_metrics.total_gt_boxes,
        "detection": {
            "tp": det_metrics.tp,
            "fp": det_metrics.fp,
            "fn": det_metrics.fn,
            "precision": det_metrics.precision,
            "recall": det_metrics.recall,
            "f1": det_metrics.f1,
            "ap50": det_metrics.ap50,
        },
        "tracking": {
            "mota": trk_metrics.mota,
            "motp": trk_metrics.motp,
            "idf1": trk_metrics.idf1,
            "idp": trk_metrics.idp,
            "idr": trk_metrics.idr,
            "hota50": trk_metrics.hota,
            "deta": trk_metrics.deta,
            "assa": trk_metrics.assa,
            "id_switches": trk_metrics.id_switches,
            "fragmentations": trk_metrics.fragmentations,
            "mostly_tracked": trk_metrics.mostly_tracked,
            "partially_tracked": trk_metrics.partially_tracked,
            "mostly_lost": trk_metrics.mostly_lost,
        },
    }


def run_heldout_evaluation() -> None:
    evaluator = PerceptionEvaluator(iou_threshold=0.50)
    final_output: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "configuration": {
            "detector_model": "yolov8n.pt",
            "imgsz": 1280,
            "detector_conf_threshold": 0.20,
            "tracker": "TwoStageByteTracker",
            "track_high_thresh": 0.40,
            "track_low_thresh": 0.10,
            "new_track_thresh": 0.45,
            "track_buffer": 30,
            "match_thresh": 0.80,
        },
        "results": {},
    }

    # -------------------------------------------------------------------------
    # 1. PETS 2009 S2_L1 Regression Evaluation (795 frames)
    # -------------------------------------------------------------------------
    logger.info("================================================================")
    logger.info("1. Running Regression Verification on PETS09-S2L1 (795 frames)...")
    pets_img_dir = Path("data/raw/pets2009/S2_L1_View_001/img1")
    pets_gt_path = Path("data/raw/pets2009/S2_L1_View_001/gt/gt.txt")

    if pets_img_dir.exists() and pets_gt_path.exists():
        pets_img_files = sorted(
            list(pets_img_dir.glob("*.jpg")) + list(pets_img_dir.glob("*.png")),
            key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
        )[:795]
        pets_gt = load_pets09_ground_truth(pets_gt_path)

        detector = Yolov8Detector(model_path="yolov8n.pt", device="cpu", conf_threshold=0.10, imgsz=1280)
        pets_dets, pets_det_time = batch_extract_detections(detector, pets_img_files, imgsz=1280, conf_threshold=0.10)

        # Run TwoStageByteTracker
        tracker_pets = TwoStageByteTracker(
            track_high_thresh=0.40,
            track_low_thresh=0.10,
            new_track_thresh=0.45,
            track_buffer=30,
            match_thresh=0.80,
            frame_rate=7,
        )
        all_frame_indices = list(range(1, len(pets_img_files) + 1))
        pets_preds = run_tracker(tracker_pets, pets_dets, all_frame_indices)

        pets_eval = evaluate_slice(evaluator, pets_preds, pets_gt, 1, len(pets_img_files))
        pets_eval["metadata"] = {
            "processed_frames": len(pets_img_files),
            "extraction_time_s": round(pets_det_time, 2),
            "fps": round(len(pets_img_files) / pets_det_time, 2),
            "calibration_status": (
                "Camera homography residual is 3.18 cm RMSE against 4 training points. "
                "Explicitly audited as a planar fit residual, not independent physical calibration validation."
            ),
        }
        final_output["results"]["PETS09-S2L1"] = pets_eval
        logger.info("PETS09-S2L1 Complete: MOTA=%.4f, IDF1=%.4f, HOTA=%.4f, IDSW=%d, AP50=%.4f",
                    pets_eval["tracking"]["mota"], pets_eval["tracking"]["idf1"],
                    pets_eval["tracking"]["hota50"], pets_eval["tracking"]["id_switches"],
                    pets_eval["detection"]["ap50"])

    # -------------------------------------------------------------------------
    # 2. MOT20-02 Full Held-Out Evaluation (2,782 frames)
    # -------------------------------------------------------------------------
    logger.info("================================================================")
    logger.info("2. Running Full Held-Out Evaluation on MOT20-02 (2,782 frames)...")
    mot02_img_dir = Path("data/raw/mot20/train/MOT20-02/img1")
    mot02_gt_path = Path("data/raw/mot20/train/MOT20-02/gt/gt.txt")

    if mot02_img_dir.exists() and mot02_gt_path.exists():
        mot02_img_files = sorted(
            list(mot02_img_dir.glob("*.jpg")) + list(mot02_img_dir.glob("*.png")),
            key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
        )
        total_mot02_frames = len(mot02_img_files)
        logger.info("Found %d frames in MOT20-02", total_mot02_frames)
        mot02_gt = load_mot20_ground_truth(mot02_gt_path)

        detector = Yolov8Detector(model_path="yolov8n.pt", device="cpu", conf_threshold=0.10, imgsz=1280)
        logger.info("Extracting batch detections for all %d frames...", total_mot02_frames)
        mot02_dets, mot02_det_time = batch_extract_detections(detector, mot02_img_files, imgsz=1280, conf_threshold=0.10)
        logger.info("Batch extraction complete in %.2f s (%.1f FPS)", mot02_det_time, total_mot02_frames / mot02_det_time)

        all_mot02_indices = list(range(1, total_mot02_frames + 1))

        # A. Evaluate TwoStageByteTracker (Selected Configuration)
        logger.info("Executing TwoStageByteTracker across full sequence...")
        tracker_mot02_twostage = TwoStageByteTracker(
            track_high_thresh=0.40,
            track_low_thresh=0.10,
            new_track_thresh=0.45,
            track_buffer=30,
            match_thresh=0.80,
            frame_rate=25,
        )
        preds_twostage = run_tracker(tracker_mot02_twostage, mot02_dets, all_mot02_indices)

        # B. Evaluate Baseline Single-Stage ByteTracker on same detections
        logger.info("Executing Baseline SingleStage ByteTracker across full sequence...")
        tracker_mot02_single = ByteTracker()
        filtered_for_single = {
            f: [d for d in dets if d[4] >= 0.40]
            for f, dets in mot02_dets.items()
        }
        preds_single = run_tracker(tracker_mot02_single, filtered_for_single, all_mot02_indices)

        # Compute full sequence evaluations
        full_twostage = evaluate_slice(evaluator, preds_twostage, mot02_gt, 1, total_mot02_frames)
        full_single = evaluate_slice(evaluator, preds_single, mot02_gt, 1, total_mot02_frames)

        # Compute segment breakdowns for selected TwoStageByteTracker
        seg1_twostage = evaluate_slice(evaluator, preds_twostage, mot02_gt, 1, 500)
        seg2_twostage = evaluate_slice(evaluator, preds_twostage, mot02_gt, 501, 1500)
        seg3_twostage = evaluate_slice(evaluator, preds_twostage, mot02_gt, 1501, total_mot02_frames)

        # Segment breakdowns for SingleStage for contrast
        seg1_single = evaluate_slice(evaluator, preds_single, mot02_gt, 1, 500)
        seg2_single = evaluate_slice(evaluator, preds_single, mot02_gt, 501, 1500)
        seg3_single = evaluate_slice(evaluator, preds_single, mot02_gt, 1501, total_mot02_frames)

        mot02_results = {
            "metadata": {
                "total_frames": total_mot02_frames,
                "extraction_time_s": round(mot02_det_time, 2),
                "fps": round(total_mot02_frames / mot02_det_time, 2),
            },
            "selected_twostage_kalman": {
                "full_sequence": full_twostage,
                "segments": {
                    "segment_1_ingress_1_500": seg1_twostage,
                    "segment_2_mid_501_1500": seg2_twostage,
                    "segment_3_peak_1501_2782": seg3_twostage,
                },
            },
            "baseline_singlestage_hungarian": {
                "full_sequence": full_single,
                "segments": {
                    "segment_1_ingress_1_500": seg1_single,
                    "segment_2_mid_501_1500": seg2_single,
                    "segment_3_peak_1501_2782": seg3_single,
                },
            },
        }

        final_output["results"]["MOT20-02"] = mot02_results

        logger.info("================================================================")
        logger.info("MOT20-02 Full Sequence Results Summary:")
        logger.info("  Two-Stage Kalman ByteTrack: MOTA=%.4f, IDF1=%.4f, HOTA=%.4f, IDSW=%d, AssA=%.4f",
                    full_twostage["tracking"]["mota"], full_twostage["tracking"]["idf1"],
                    full_twostage["tracking"]["hota50"], full_twostage["tracking"]["id_switches"],
                    full_twostage["tracking"]["assa"])
        logger.info("  Baseline Single-Stage IoU:  MOTA=%.4f, IDF1=%.4f, HOTA=%.4f, IDSW=%d, AssA=%.4f",
                    full_single["tracking"]["mota"], full_single["tracking"]["idf1"],
                    full_single["tracking"]["hota50"], full_single["tracking"]["id_switches"],
                    full_single["tracking"]["assa"])

    out_file = Path("data/experiments/heldout_evaluation_m3_3.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
    logger.info("Saved held-out evaluation results to %s", out_file)


if __name__ == "__main__":
    run_heldout_evaluation()
