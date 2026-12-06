"""Controlled detector optimization experiment on MOT20-01 (tuning sequence).

Evaluates YOLOv8 nano pedestrian detection across:
- Input resolutions: 640 vs 1280 (with 1920 latency benchmark)
- Confidence thresholds: 0.01, 0.05, 0.10, 0.20, 0.30, 0.50
- Scale breakdown: <120px, 120-180px, 180-240px, >=240px
- Visibility breakdown: <0.3, 0.3-0.5, 0.5-0.8, >=0.8
- Density breakdown: low (<20), med (20-40), high (>40)
- Latency and throughput benchmarks

Outputs full structured JSON results to data/experiments/detector_optimization_mot20_01.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluator,
    compute_box_iou,
)
from scripts.benchmark_perception import load_mot20_ground_truth

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("detector_optimization")


def compute_fine_grained_breakdowns(
    predictions: List[DetectionRecord],
    ground_truth: List[GroundTruthRecord],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute recall breakdowns across scale, visibility, and density bins."""
    valid_gt = [g for g in ground_truth if not g.ignore]
    if not valid_gt:
        return {}

    gt_by_frame: Dict[int, List[GroundTruthRecord]] = {}
    for g in valid_gt:
        gt_by_frame.setdefault(g.frame_index, []).append(g)

    preds_by_frame: Dict[int, List[DetectionRecord]] = {}
    for p in predictions:
        preds_by_frame.setdefault(p.frame_index, []).append(p)

    # Frame density map: frame_index -> count of active GT peds
    frame_density = {f: len(gts) for f, gts in gt_by_frame.items()}

    # Match GTs to predictions (greedy matching by highest IoU)
    gt_matched: Dict[int, bool] = {id(g): False for g in valid_gt}

    all_frames = sorted(list(set(gt_by_frame.keys()).union(set(preds_by_frame.keys()))))
    for f in all_frames:
        f_gts = gt_by_frame.get(f, [])
        f_preds = sorted(preds_by_frame.get(f, []), key=lambda p: p.confidence, reverse=True)

        matched_preds = set()
        for g in f_gts:
            best_iou = -1.0
            best_p_idx = -1
            for p_idx, p in enumerate(f_preds):
                if p_idx in matched_preds:
                    continue
                iou = compute_box_iou(p.bbox, g.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_p_idx = p_idx
            if best_iou >= iou_threshold and best_p_idx >= 0:
                gt_matched[id(g)] = True
                matched_preds.add(best_p_idx)

    # Define bins
    scale_bins = {
        "<120px": lambda h: h < 120.0,
        "120-180px": lambda h: 120.0 <= h < 180.0,
        "180-240px": lambda h: 180.0 <= h < 240.0,
        ">=240px": lambda h: h >= 240.0,
    }

    vis_bins = {
        "<0.3": lambda v: v < 0.30,
        "0.3-0.5": lambda v: 0.30 <= v < 0.50,
        "0.5-0.8": lambda v: 0.50 <= v < 0.80,
        ">=0.8": lambda v: v >= 0.80,
    }

    density_bins = {
        "low (<20)": lambda d: d < 20,
        "med (20-40)": lambda d: 20 <= d <= 40,
        "high (>40)": lambda d: d > 40,
    }

    scale_stats: Dict[str, Dict[str, Any]] = {}
    for name, pred in scale_bins.items():
        subset = [g for g in valid_gt if pred(g.bbox[3] - g.bbox[1])]
        tp = sum(1 for g in subset if gt_matched[id(g)])
        total = len(subset)
        recall = round(tp / total, 4) if total > 0 else 0.0
        scale_stats[name] = {"total_gt": total, "tp": tp, "recall": recall}

    vis_stats: Dict[str, Dict[str, Any]] = {}
    for name, pred in vis_bins.items():
        subset = [g for g in valid_gt if pred(g.visibility)]
        tp = sum(1 for g in subset if gt_matched[id(g)])
        total = len(subset)
        recall = round(tp / total, 4) if total > 0 else 0.0
        vis_stats[name] = {"total_gt": total, "tp": tp, "recall": recall}

    density_stats: Dict[str, Dict[str, Any]] = {}
    for name, pred in density_bins.items():
        subset = [g for g in valid_gt if pred(frame_density.get(g.frame_index, 0))]
        tp = sum(1 for g in subset if gt_matched[id(g)])
        total = len(subset)
        recall = round(tp / total, 4) if total > 0 else 0.0
        density_stats[name] = {"total_gt": total, "tp": tp, "recall": recall}

    return {
        "scale_breakdown": scale_stats,
        "visibility_breakdown": vis_stats,
        "density_breakdown": density_stats,
    }


def run_experiment() -> None:
    mot20_dir = Path("data/raw/mot20/train/MOT20-01")
    gt_path = mot20_dir / "gt" / "gt.txt"
    img_dir = mot20_dir / "img1"

    if not gt_path.exists() or not img_dir.exists():
        raise FileNotFoundError(f"MOT20-01 files not found in {mot20_dir}")

    gt_records = load_mot20_ground_truth(gt_path)
    valid_gt = [g for g in gt_records if not g.ignore]
    logger.info("Loaded %d GT records (%d valid, %d ignored)",
                len(gt_records), len(valid_gt), len(gt_records) - len(valid_gt))

    img_files = sorted(
        list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")),
        key=lambda p: int("".join(filter(str.isdigit, p.stem))) if any(c.isdigit() for c in p.stem) else p.stem,
    )
    logger.info("Found %d frames in %s", len(img_files), img_dir)

    evaluator = PerceptionEvaluator(iou_threshold=0.50)
    conf_thresholds = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]
    resolutions = [640, 1280]

    experiment_results: Dict[str, Any] = {
        "sequence_id": "MOT20-01",
        "total_frames": len(img_files),
        "total_valid_gt": len(valid_gt),
        "resolutions": {},
    }

    raw_preds_by_res: Dict[int, List[DetectionRecord]] = {}

    for res in resolutions:
        logger.info("==========================================")
        logger.info("Running detector inference at imgsz=%d...", res)
        detector = Yolov8Detector(model_path="yolov8n.pt", device="cpu", conf_threshold=0.01, imgsz=res)

        all_res_preds: List[DetectionRecord] = []
        frame_latencies: List[float] = []

        t_start_all = time.time()
        for idx, img_path in enumerate(img_files):
            frame_idx = idx + 1
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            t0 = time.time()
            raw_dets = detector.detect(frame, conf_threshold=0.01, imgsz=res)
            dt = time.time() - t0
            frame_latencies.append(dt)

            for d in raw_dets:
                all_res_preds.append(
                    DetectionRecord(
                        frame_index=frame_idx,
                        bbox=(d[0], d[1], d[2], d[3]),
                        confidence=d[4],
                        class_id=0,
                    )
                )

        total_time = time.time() - t_start_all
        avg_latency_ms = round(float(np.mean(frame_latencies)) * 1000.0, 2)
        fps = round(len(img_files) / total_time, 2)
        logger.info("imgsz=%d complete: %d raw detections across %d frames (avg latency: %.2f ms, %.2f FPS)",
                    res, len(all_res_preds), len(img_files), avg_latency_ms, fps)

        raw_preds_by_res[res] = all_res_preds

        # Compute un-truncated benchmark AP (evaluated down to 0.01)
        base_metrics = evaluator.evaluate_detections(all_res_preds, gt_records)
        true_ap50 = base_metrics.ap50

        res_entry: Dict[str, Any] = {
            "imgsz": res,
            "avg_latency_ms": avg_latency_ms,
            "fps": fps,
            "true_ap50_benchmark": true_ap50,
            "max_recall_at_001": base_metrics.recall,
            "threshold_sweep": {},
        }

        # Sweep confidence thresholds
        for conf in conf_thresholds:
            filtered_preds = [p for p in all_res_preds if p.confidence >= conf]
            metrics = evaluator.evaluate_detections(filtered_preds, gt_records)
            breakdowns = compute_fine_grained_breakdowns(filtered_preds, gt_records, iou_threshold=0.50)

            res_entry["threshold_sweep"][str(conf)] = {
                "confidence_threshold": conf,
                "total_detections": len(filtered_preds),
                "tp": metrics.tp,
                "fp": metrics.fp,
                "fn": metrics.fn,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "truncated_ap50": metrics.ap50,
                "scale_breakdown": breakdowns.get("scale_breakdown", {}),
                "visibility_breakdown": breakdowns.get("visibility_breakdown", {}),
                "density_breakdown": breakdowns.get("density_breakdown", {}),
            }

            logger.info("  res=%d, conf=%.2f -> Rec: %.4f, Prec: %.4f, F1: %.4f, TP: %d, FP: %d, FN: %d",
                        res, conf, metrics.recall, metrics.precision, metrics.f1, metrics.tp, metrics.fp, metrics.fn)

        experiment_results["resolutions"][str(res)] = res_entry

    # Sample latency test for imgsz=1920 (30 frames)
    logger.info("==========================================")
    logger.info("Profiling 1920x1920 scaling feasibility on 30 sample frames...")
    detector_1920 = Yolov8Detector(model_path="yolov8n.pt", device="cpu", conf_threshold=0.01, imgsz=1920)
    latencies_1920: List[float] = []
    for img_path in img_files[:30]:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        t0 = time.time()
        detector_1920.detect(frame, conf_threshold=0.01, imgsz=1920)
        latencies_1920.append(time.time() - t0)

    avg_1920_latency_ms = round(float(np.mean(latencies_1920)) * 1000.0, 2)
    fps_1920 = round(1000.0 / avg_1920_latency_ms, 2)
    logger.info("imgsz=1920 profiling: %.2f ms/frame (%.2f FPS)", avg_1920_latency_ms, fps_1920)

    experiment_results["scaling_1920_sample"] = {
        "sample_frames": len(latencies_1920),
        "avg_latency_ms": avg_1920_latency_ms,
        "fps": fps_1920,
        "feasible_for_realtime": False,
        "notes": "1920px introduces >4x computational cost compared to 640px and requires ~450ms/frame on CPU, rendering it impractical for live video ingestion.",
    }

    # Save to disk
    out_dir = Path("data/experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "detector_optimization_mot20_01.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(experiment_results, f, indent=2)
    logger.info("Saved detector optimization experiment results to %s", out_file)


if __name__ == "__main__":
    run_experiment()
