"""Controlled tracker comparison experiment on MOT20-01 (tuning sequence).

Directly contrasts:
1. Baseline single-stage Hungarian IoU tracker (ByteTracker)
2. Two-stage Kalman ByteTracker with temporal track buffer (TwoStageByteTracker)

Evaluates on identical detector detections across resolutions and thresholds:
- MOTA, MOTP, ID Switches, Fragmentations, FP, FN
- IDF1, IDP, IDR
- HOTA@0.50, DetA, AssA
- Mostly Tracked (MT), Partially Tracked (PT), Mostly Lost (ML)
- Tracking latency (ms/frame) and throughput (FPS)

Outputs full structured JSON results to data/experiments/tracker_comparison_mot20_01.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    PerceptionEvaluator,
)
from crowdflow_dna.tracking.tracker import ByteTracker, TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("tracker_comparison")


def run_tracker_on_detections(
    tracker_name: str,
    tracker_instance: Any,
    per_frame_dets: Dict[int, List[tuple]],
    total_frames: int,
) -> Tuple_Results:
    """Execute tracker across pre-computed detections and record execution time."""
    all_preds: List[DetectionRecord] = []
    t_start = time.time()

    for f_idx in range(1, total_frames + 1):
        dets = per_frame_dets.get(f_idx, [])
        tracks = tracker_instance.update(dets)

        # Match confidence from raw detection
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

    elapsed = time.time() - t_start
    avg_latency_ms = round((elapsed / total_frames) * 1000.0, 3)
    fps = round(total_frames / elapsed, 1)

    return all_preds, avg_latency_ms, fps


Tuple_Results = Any


def run_experiment() -> None:
    mot20_dir = Path("data/raw/mot20/train/MOT20-01")
    gt_path = mot20_dir / "gt" / "gt.txt"
    img_dir = mot20_dir / "img1"

    gt_records = load_mot20_ground_truth(gt_path)
    valid_gt = [g for g in gt_records if not g.ignore]

    img_files = sorted(
        list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")),
        key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
    )
    total_frames = len(img_files)
    logger.info("Loaded MOT20-01: %d frames, %d valid GT boxes", total_frames, len(valid_gt))

    # We evaluate tracking under two detection conditions:
    # 1. imgsz=640 (fast baseline)
    # 2. imgsz=1280 (high-resolution dense scene detector)
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    results: Dict[str, Any] = {
        "sequence_id": "MOT20-01",
        "total_frames": total_frames,
        "total_valid_gt": len(valid_gt),
        "experiments": {},
    }

    for res in [640, 1280]:
        logger.info("==========================================")
        logger.info("Extracting base detections at imgsz=%d...", res)
        detector = Yolov8Detector(model_path="yolov8n.pt", device="cpu", conf_threshold=0.01, imgsz=res)

        # Precompute per-frame detections at low threshold 0.10
        per_frame_raw: Dict[int, List[tuple]] = {}
        for idx, img_path in enumerate(img_files):
            frame_idx = idx + 1
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            dets = detector.detect(frame, conf_threshold=0.10, imgsz=res)
            per_frame_raw[frame_idx] = dets

        logger.info("Extracted detections for %d frames at imgsz=%d", len(per_frame_raw), res)

        # Test trackers under detection thresholds [0.25, 0.40]
        for det_thresh in [0.25, 0.40]:
            # Filter detections for this run
            filtered_dets: Dict[int, List[tuple]] = {
                f: [d for d in dets if d[4] >= det_thresh]
                for f, dets in per_frame_raw.items()
            }

            exp_key = f"res{res}_det{det_thresh}"
            results["experiments"][exp_key] = {
                "imgsz": res,
                "detection_threshold": det_thresh,
                "trackers": {},
            }

            # 1. Baseline Single-Stage Hungarian Tracker
            tracker_base = ByteTracker()
            preds_base, lat_base, fps_base = run_tracker_on_detections(
                "SingleStage_ByteTracker", tracker_base, filtered_dets, total_frames
            )
            m_base = evaluator.evaluate_tracking(preds_base, gt_records)

            results["experiments"][exp_key]["trackers"]["baseline_single_stage"] = {
                "algorithm": "Single-Stage Hungarian IoU",
                "mota": m_base.mota,
                "motp": m_base.motp,
                "idf1": m_base.idf1,
                "idp": m_base.idp,
                "idr": m_base.idr,
                "hota50": m_base.hota,
                "deta": m_base.deta,
                "assa": m_base.assa,
                "id_switches": m_base.id_switches,
                "fragmentations": m_base.fragmentations,
                "mostly_tracked": m_base.mostly_tracked,
                "partially_tracked": m_base.partially_tracked,
                "mostly_lost": m_base.mostly_lost,
                "tracking_latency_ms": lat_base,
                "tracking_fps": fps_base,
            }

            logger.info("[%s] Single-Stage -> MOTA: %.4f, IDF1: %.4f, HOTA: %.4f, IDSW: %d, AssA: %.4f",
                        exp_key, m_base.mota, m_base.idf1, m_base.hota, m_base.id_switches, m_base.assa)

            # 2. Two-Stage Kalman ByteTracker (buffer=30)
            tracker_twostage_30 = TwoStageByteTracker(
                track_high_thresh=det_thresh,
                track_low_thresh=0.10,
                new_track_thresh=det_thresh + 0.05,
                track_buffer=30,
                match_thresh=0.80,
                frame_rate=25,
            )
            preds_ts30, lat_ts30, fps_ts30 = run_tracker_on_detections(
                "TwoStage_ByteTracker_b30", tracker_twostage_30, per_frame_raw, total_frames
            )
            m_ts30 = evaluator.evaluate_tracking(preds_ts30, gt_records)

            results["experiments"][exp_key]["trackers"]["twostage_kalman_buffer30"] = {
                "algorithm": "Two-Stage Kalman ByteTrack (buffer=30)",
                "mota": m_ts30.mota,
                "motp": m_ts30.motp,
                "idf1": m_ts30.idf1,
                "idp": m_ts30.idp,
                "idr": m_ts30.idr,
                "hota50": m_ts30.hota,
                "deta": m_ts30.deta,
                "assa": m_ts30.assa,
                "id_switches": m_ts30.id_switches,
                "fragmentations": m_ts30.fragmentations,
                "mostly_tracked": m_ts30.mostly_tracked,
                "partially_tracked": m_ts30.partially_tracked,
                "mostly_lost": m_ts30.mostly_lost,
                "tracking_latency_ms": lat_ts30,
                "tracking_fps": fps_ts30,
            }

            logger.info("[%s] Two-Stage (b=30) -> MOTA: %.4f, IDF1: %.4f, HOTA: %.4f, IDSW: %d, AssA: %.4f",
                        exp_key, m_ts30.mota, m_ts30.idf1, m_ts30.hota, m_ts30.id_switches, m_ts30.assa)

            # 3. Two-Stage Kalman ByteTracker (buffer=15)
            tracker_twostage_15 = TwoStageByteTracker(
                track_high_thresh=det_thresh,
                track_low_thresh=0.10,
                new_track_thresh=det_thresh + 0.05,
                track_buffer=15,
                match_thresh=0.80,
                frame_rate=25,
            )
            preds_ts15, lat_ts15, fps_ts15 = run_tracker_on_detections(
                "TwoStage_ByteTracker_b15", tracker_twostage_15, per_frame_raw, total_frames
            )
            m_ts15 = evaluator.evaluate_tracking(preds_ts15, gt_records)

            results["experiments"][exp_key]["trackers"]["twostage_kalman_buffer15"] = {
                "algorithm": "Two-Stage Kalman ByteTrack (buffer=15)",
                "mota": m_ts15.mota,
                "motp": m_ts15.motp,
                "idf1": m_ts15.idf1,
                "idp": m_ts15.idp,
                "idr": m_ts15.idr,
                "hota50": m_ts15.hota,
                "deta": m_ts15.deta,
                "assa": m_ts15.assa,
                "id_switches": m_ts15.id_switches,
                "fragmentations": m_ts15.fragmentations,
                "mostly_tracked": m_ts15.mostly_tracked,
                "partially_tracked": m_ts15.partially_tracked,
                "mostly_lost": m_ts15.mostly_lost,
                "tracking_latency_ms": lat_ts15,
                "tracking_fps": fps_ts15,
            }

            logger.info("[%s] Two-Stage (b=15) -> MOTA: %.4f, IDF1: %.4f, HOTA: %.4f, IDSW: %d, AssA: %.4f",
                        exp_key, m_ts15.mota, m_ts15.idf1, m_ts15.hota, m_ts15.id_switches, m_ts15.assa)

    out_file = Path("data/experiments/tracker_comparison_mot20_01.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved tracker comparison experiment results to %s", out_file)


if __name__ == "__main__":
    run_experiment()
