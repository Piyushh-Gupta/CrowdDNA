"""Regression evaluation for PETS 2009 S2_L1 View 001.

Evaluates:
- TwoStageByteTracker (Selected Configuration)
- Baseline SingleStage ByteTracker
Across all 795 frames of PETS09-S2L1 (fps=7.0).
Outputs structured JSON to data/experiments/pets09_regression_m3_3.json.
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
    PerceptionEvaluator,
)
from crowdflow_dna.tracking.tracker import ByteTracker, TwoStageByteTracker
from scripts.benchmark_perception import load_pets09_ground_truth

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pets09_regression")


def batch_extract(
    detector: Yolov8Detector,
    img_files: List[Path],
    imgsz: int = 1280,
    conf_threshold: float = 0.10,
    batch_size: int = 8,
) -> Tuple[Dict[int, List[tuple]], float]:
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
                valid_indices.append(b_idx + i + 1)

        if not frames:
            continue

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

    total_time = time.time() - t_start
    return per_frame_dets, total_time


def run_tracker(
    tracker_instance: Any,
    per_frame_dets: Dict[int, List[tuple]],
    frame_indices: List[int],
) -> List[DetectionRecord]:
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


def run_pets_regression() -> None:
    pets_img_dir = Path("data/raw/pets2009/S2_L1_View_001")
    pets_gt_path = Path("data/raw/pets2009/gt/gt.txt")

    img_files = sorted(
        list(pets_img_dir.glob("*.jpg")) + list(pets_img_dir.glob("*.png")),
        key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
    )[:795]
    total_frames = len(img_files)
    logger.info("Found %d PETS frames in %s", total_frames, pets_img_dir)

    gt_records = load_pets09_ground_truth(pets_gt_path)
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    detector = Yolov8Detector(model_path="yolov8n.pt", device="cpu", conf_threshold=0.10, imgsz=1280)
    logger.info("Extracting detections at imgsz=1280 for %d frames...", total_frames)
    per_frame_dets, extract_time = batch_extract(detector, img_files, imgsz=1280, conf_threshold=0.10)
    logger.info("Extraction complete in %.2f s (%.1f FPS)", extract_time, total_frames / extract_time)

    frame_indices = list(range(1, total_frames + 1))

    # 1. Selected TwoStageByteTracker
    tracker_twostage = TwoStageByteTracker(
        track_high_thresh=0.40,
        track_low_thresh=0.10,
        new_track_thresh=0.45,
        track_buffer=30,
        match_thresh=0.80,
        frame_rate=7,
    )
    preds_twostage = run_tracker(tracker_twostage, per_frame_dets, frame_indices)
    det_m_ts = evaluator.evaluate_detections(preds_twostage, gt_records)
    trk_m_ts = evaluator.evaluate_tracking(preds_twostage, gt_records)

    # 2. Baseline SingleStage ByteTracker
    filtered_for_single = {
        f: [d for d in dets if d[4] >= 0.40]
        for f, dets in per_frame_dets.items()
    }
    tracker_single = ByteTracker()
    preds_single = run_tracker(tracker_single, filtered_for_single, frame_indices)
    det_m_ss = evaluator.evaluate_detections(preds_single, gt_records)
    trk_m_ss = evaluator.evaluate_tracking(preds_single, gt_records)

    results = {
        "sequence_id": "PETS09-S2L1",
        "total_frames": total_frames,
        "metadata": {
            "processed_frames": total_frames,
            "extraction_time_s": round(extract_time, 2),
            "fps": round(total_frames / extract_time, 2),
            "calibration_status": (
                "Camera homography residual is 3.18 cm RMSE against 4 training points. "
                "Explicitly audited as a planar fit residual, not independent physical calibration validation."
            ),
        },
        "selected_twostage_kalman": {
            "detection": {
                "tp": det_m_ts.tp,
                "fp": det_m_ts.fp,
                "fn": det_m_ts.fn,
                "precision": det_m_ts.precision,
                "recall": det_m_ts.recall,
                "f1": det_m_ts.f1,
                "ap50": det_m_ts.ap50,
            },
            "tracking": {
                "mota": trk_m_ts.mota,
                "motp": trk_m_ts.motp,
                "idf1": trk_m_ts.idf1,
                "idp": trk_m_ts.idp,
                "idr": trk_m_ts.idr,
                "hota50": trk_m_ts.hota,
                "deta": trk_m_ts.deta,
                "assa": trk_m_ts.assa,
                "id_switches": trk_m_ts.id_switches,
                "fragmentations": trk_m_ts.fragmentations,
                "mostly_tracked": trk_m_ts.mostly_tracked,
                "partially_tracked": trk_m_ts.partially_tracked,
                "mostly_lost": trk_m_ts.mostly_lost,
            },
        },
        "baseline_singlestage_hungarian": {
            "detection": {
                "tp": det_m_ss.tp,
                "fp": det_m_ss.fp,
                "fn": det_m_ss.fn,
                "precision": det_m_ss.precision,
                "recall": det_m_ss.recall,
                "f1": det_m_ss.f1,
                "ap50": det_m_ss.ap50,
            },
            "tracking": {
                "mota": trk_m_ss.mota,
                "motp": trk_m_ss.motp,
                "idf1": trk_m_ss.idf1,
                "idp": trk_m_ss.idp,
                "idr": trk_m_ss.idr,
                "hota50": trk_m_ss.hota,
                "deta": trk_m_ss.deta,
                "assa": trk_m_ss.assa,
                "id_switches": trk_m_ss.id_switches,
                "fragmentations": trk_m_ss.fragmentations,
                "mostly_tracked": trk_m_ss.mostly_tracked,
                "partially_tracked": trk_m_ss.partially_tracked,
                "mostly_lost": trk_m_ss.mostly_lost,
            },
        },
    }

    out_file = Path("data/experiments/pets09_regression_m3_3.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved PETS 2009 regression results to %s", out_file)
    logger.info("PETS09 Selected: MOTA=%.4f, IDF1=%.4f, HOTA=%.4f, IDSW=%d, AP50=%.4f",
                trk_m_ts.mota, trk_m_ts.idf1, trk_m_ts.hota, trk_m_ts.id_switches, det_m_ts.ap50)
    logger.info("PETS09 Baseline: MOTA=%.4f, IDF1=%.4f, HOTA=%.4f, IDSW=%d, AP50=%.4f",
                trk_m_ss.mota, trk_m_ss.idf1, trk_m_ss.hota, trk_m_ss.id_switches, det_m_ss.ap50)


if __name__ == "__main__":
    run_pets_regression()
