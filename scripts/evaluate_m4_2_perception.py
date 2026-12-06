"""Controlled M4.2 dense-crowd detection and tracking benchmark.

Evaluates detection (640px vs 1280px vs SAHI sliced inference) and tracking
configurations strictly on tuning sequence MOT20-01 first, then verifies the
selected configuration against M3 regression benchmarks MOT20-02 (1-500) and
PETS09-S2L1 (1-795). Outputs reproducible JSON to data/experiments/m4/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.detection.sahi import SlicedYolov8Detector
from crowdflow_dna.evaluation.perception import (
    DetectionRecord,
    GroundTruthRecord,
    PerceptionEvaluator,
    compute_box_iou,
)
from crowdflow_dna.tracking.tracker import ByteTracker, TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth, load_pets09_ground_truth

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("m4_2_perception")


def recall_by_height_band(
    preds: List[DetectionRecord],
    gt: List[GroundTruthRecord],
    iou_thresh: float = 0.50,
) -> Dict[str, Dict[str, Any]]:
    """Compute detection recall broken down by ground-truth bounding-box height."""
    valid_gt = [g for g in gt if not g.ignore]
    gt_by_f: Dict[int, List[GroundTruthRecord]] = {}
    pred_by_f: Dict[int, List[DetectionRecord]] = {}
    for g in valid_gt:
        gt_by_f.setdefault(g.frame_index, []).append(g)
    for p in preds:
        pred_by_f.setdefault(p.frame_index, []).append(p)

    matched = set()
    for f, gts in gt_by_f.items():
        fps = sorted(pred_by_f.get(f, []), key=lambda x: x.confidence, reverse=True)
        used = set()
        for g in gts:
            best_i, best_idx = -1.0, -1
            for idx, p in enumerate(fps):
                if idx in used:
                    continue
                iou = compute_box_iou(g.bbox, p.bbox)
                if iou > best_i:
                    best_i, best_idx = iou, idx
            if best_i >= iou_thresh and best_idx >= 0:
                matched.add(id(g))
                used.add(best_idx)

    bands = {
        "small_lt120px": lambda h: h < 120.0,
        "medium_120_180px": lambda h: 120.0 <= h < 180.0,
        "large_ge180px": lambda h: h >= 180.0,
    }
    out: Dict[str, Dict[str, Any]] = {}
    for label, fn in bands.items():
        sub = [g for g in valid_gt if fn(g.bbox[3] - g.bbox[1])]
        tp = sum(1 for g in sub if id(g) in matched)
        out[label] = {
            "total_gt": len(sub),
            "tp": tp,
            "recall": round(tp / len(sub), 4) if sub else 0.0,
        }
    return out


def extract_dets_batched(
    detector: Yolov8Detector,
    img_files: List[Path],
    imgsz: int,
    conf: float,
    batch_size: int = 16,
) -> tuple[Dict[int, List[tuple]], float, float]:
    """Run batched YOLO detection with warm-up timing and peak Python alloc tracking."""
    # Single-frame warm-up
    if img_files:
        w_img = cv2.imread(str(img_files[0]))
        if w_img is not None:
            _ = detector.detect(w_img, conf_threshold=conf, imgsz=imgsz)

    tracemalloc.start()
    per_frame: Dict[int, List[tuple]] = {}
    t0 = time.perf_counter()
    for b_idx in range(0, len(img_files), batch_size):
        chunk = img_files[b_idx : b_idx + batch_size]
        frames = [cv2.imread(str(p)) for p in chunk]
        results = detector._model(
            frames,
            verbose=False,
            device=detector.device,
            imgsz=imgsz,
            conf=conf,
        )
        for i, res in enumerate(results):
            f_num = b_idx + i + 1
            dets: List[tuple] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy()
                for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
                    if int(cid) == 0 and float(c) >= conf:
                        dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
            per_frame[f_num] = dets
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return per_frame, elapsed, peak / (1024 * 1024)


def extract_dets_sahi(
    sahi: SlicedYolov8Detector,
    img_files: List[Path],
    conf: float,
) -> tuple[Dict[int, List[tuple]], float, float]:
    """Run sliced SAHI detection across sequence frames."""
    if img_files:
        w_img = cv2.imread(str(img_files[0]))
        if w_img is not None:
            _ = sahi.detect(w_img, conf_threshold=conf)

    tracemalloc.start()
    per_frame: Dict[int, List[tuple]] = {}
    t0 = time.perf_counter()
    for idx, p in enumerate(img_files):
        f_num = idx + 1
        img = cv2.imread(str(p))
        if img is None:
            per_frame[f_num] = []
            continue
        per_frame[f_num] = sahi.detect(img, conf_threshold=conf)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return per_frame, elapsed, peak / (1024 * 1024)


def dets_to_records(per_frame: Dict[int, List[tuple]]) -> List[DetectionRecord]:
    records: List[DetectionRecord] = []
    for f_idx in sorted(per_frame.keys()):
        for d in per_frame[f_idx]:
            records.append(DetectionRecord(frame_index=f_idx, bbox=d[:4], confidence=d[4], class_id=0))
    return records


def eval_tracker_config(
    tracker: Any,
    per_frame: Dict[int, List[tuple]],
    gt: List[GroundTruthRecord],
    total_frames: int,
    evaluator: PerceptionEvaluator,
) -> Dict[str, Any]:
    """Run tracker over precomputed detections and compute CLEAR-MOT + HOTA_50 + count stats."""
    preds: List[DetectionRecord] = []
    gt_counts_by_f: Dict[int, int] = {}
    for g in gt:
        if not g.ignore:
            gt_counts_by_f[g.frame_index] = gt_counts_by_f.get(g.frame_index, 0) + 1

    pred_counts: List[int] = []
    gt_counts: List[int] = []
    t0 = time.perf_counter()
    for f_idx in range(1, total_frames + 1):
        dets = per_frame.get(f_idx, [])
        tracks = tracker.update(dets)
        pred_counts.append(len(tracks))
        gt_counts.append(gt_counts_by_f.get(f_idx, 0))
        for trk in tracks:
            preds.append(
                DetectionRecord(
                    frame_index=f_idx,
                    bbox=trk.bbox,
                    confidence=0.90,
                    track_id=trk.track_id,
                    class_id=0,
                )
            )
    trk_time = time.perf_counter() - t0
    metrics = evaluator.evaluate_tracking(preds, gt)

    import numpy as np
    yt = np.array(gt_counts, dtype=np.float64)
    yp = np.array(pred_counts, dtype=np.float64)
    count_mae = round(float(np.mean(np.abs(yp - yt))), 3)
    count_bias = round(float(np.mean(yp - yt)), 3)

    return {
        "mota": metrics.mota,
        "motp": metrics.motp,
        "idf1": metrics.idf1,
        "hota_50": metrics.hota_50,
        "deta": metrics.deta,
        "assa": metrics.assa,
        "id_switches": metrics.id_switches,
        "fragmentations": metrics.fragmentations,
        "mostly_tracked": metrics.mostly_tracked,
        "mostly_lost": metrics.mostly_lost,
        "track_count_mae": count_mae,
        "track_count_bias": count_bias,
        "tracker_latency_ms_per_frame": round((trk_time / total_frames) * 1000.0, 3),
    }


def main() -> None:
    detector = Yolov8Detector(model_path="yolov8n.pt")
    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    report: Dict[str, Any] = {
        "experiment_id": "EXP-M4-2-PERCEPTION-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detector.device,
        "tuning_sequence": {},
        "regression_benchmarks": {},
    }

    # --- STEP 1: IN-DOMAIN TUNING ON MOT20-01 (429 frames) ---
    mot01_dir = Path("data/raw/mot20/train/MOT20-01")
    mot01_imgs = sorted(list((mot01_dir / "img1").glob("*.jpg")), key=lambda p: int(p.stem))
    mot01_gt = load_mot20_ground_truth(mot01_dir / "gt" / "gt.txt")

    logger.info("=== MOT20-01 Detection Comparison (Tuning Sequence, 429 frames) ===")
    det_configs = {}

    for label, imgsz, conf in [
        ("yolov8n_640_conf025_m3_baseline", 640, 0.25),
        ("yolov8n_1280_conf020_m3_highres", 1280, 0.20),
    ]:
        pf, el, mem = extract_dets_batched(detector, mot01_imgs, imgsz=imgsz, conf=conf, batch_size=16)
        recs = dets_to_records(pf)
        dm = evaluator.evaluate_detections(recs, mot01_gt)
        bands = recall_by_height_band(recs, mot01_gt)
        det_configs[label] = {
            "per_frame": pf,
            "summary": {
                "imgsz": imgsz,
                "conf": conf,
                "precision": dm.precision,
                "recall": dm.recall,
                "f1": dm.f1,
                "ap50": dm.ap50,
                "latency_ms_per_frame": round((el / len(mot01_imgs)) * 1000.0, 2),
                "fps": round(len(mot01_imgs) / el, 2),
                "peak_python_alloc_mb": round(mem, 2),
                "scale_recall": bands,
            },
        }
        logger.info("  %s -> Recall=%.4f AP50=%.4f FPS=%.2f", label, dm.recall, dm.ap50, len(mot01_imgs) / el)

    # Evaluate SAHI 960x960 on MOT20-01 (subset of 100 frames for speed comparison or full 429 frames)
    # 429 frames with 6 tiles + 1 global takes ~4-5 min on CPU; evaluate on all 429 frames if <=5 min
    # Wait: 429 frames * ~250ms = ~107s! Let's run full 429 frames so it is 100% exact apples-to-apples!
    sahi = SlicedYolov8Detector(
        base_detector=detector,
        slice_width=960,
        slice_height=960,
        overlap_ratio=0.20,
        include_full_frame=True,
        patch_imgsz=640,
        full_frame_imgsz=1280,
    )
    pf_sahi, el_sahi, mem_sahi = extract_dets_sahi(sahi, mot01_imgs, conf=0.20)
    recs_sahi = dets_to_records(pf_sahi)
    dm_sahi = evaluator.evaluate_detections(recs_sahi, mot01_gt)
    bands_sahi = recall_by_height_band(recs_sahi, mot01_gt)
    det_configs["yolov8n_sahi_960_conf020"] = {
        "per_frame": pf_sahi,
        "summary": {
            "imgsz": "960_tiles_640+1280_global",
            "conf": 0.20,
            "precision": dm_sahi.precision,
            "recall": dm_sahi.recall,
            "f1": dm_sahi.f1,
            "ap50": dm_sahi.ap50,
            "latency_ms_per_frame": round((el_sahi / len(mot01_imgs)) * 1000.0, 2),
            "fps": round(len(mot01_imgs) / el_sahi, 2),
            "peak_python_alloc_mb": round(mem_sahi, 2),
            "scale_recall": bands_sahi,
        },
    }
    logger.info("  SAHI -> Recall=%.4f AP50=%.4f FPS=%.2f", dm_sahi.recall, dm_sahi.ap50, len(mot01_imgs) / el_sahi)

    # Compare tracker configs on best 1280 detections & SAHI detections on MOT20-01
    tracker_experiments: Dict[str, Any] = {}
    for det_key in ["yolov8n_1280_conf020_m3_highres", "yolov8n_sahi_960_conf020"]:
        pf = det_configs[det_key]["per_frame"]
        candidates = {
            "baseline_bytetracker_iou": ByteTracker(),
            "twostage_m3_default_grace0": TwoStageByteTracker(
                track_high_thresh=0.40, track_low_thresh=0.10, new_track_thresh=0.45,
                track_buffer=30, match_thresh=0.80, occlusion_grace_frames=0,
            ),
            "twostage_m4_tuned_thresh_grace0": TwoStageByteTracker(
                track_high_thresh=0.30, track_low_thresh=0.10, new_track_thresh=0.30,
                track_buffer=30, match_thresh=0.80, occlusion_grace_frames=0,
            ),
            "twostage_m4_tuned_thresh_grace2": TwoStageByteTracker(
                track_high_thresh=0.30, track_low_thresh=0.10, new_track_thresh=0.30,
                track_buffer=30, match_thresh=0.80, occlusion_grace_frames=2, frame_bounds=(1920, 1080),
            ),
            "twostage_m4_tuned_thresh_grace4": TwoStageByteTracker(
                track_high_thresh=0.30, track_low_thresh=0.10, new_track_thresh=0.30,
                track_buffer=30, match_thresh=0.80, occlusion_grace_frames=4, frame_bounds=(1920, 1080),
            ),
        }
        tracker_experiments[det_key] = {}
        for t_name, trk in candidates.items():
            res_t = eval_tracker_config(trk, pf, mot01_gt, len(mot01_imgs), evaluator)
            tracker_experiments[det_key][t_name] = res_t
            logger.info(
                "  [%s | %s] HOTA50=%.4f MOTA=%.4f IDF1=%.4f IDSW=%d CountMAE=%.3f Bias=%+.3f",
                det_key, t_name, res_t["hota_50"], res_t["mota"], res_t["idf1"],
                res_t["id_switches"], res_t["track_count_mae"], res_t["track_count_bias"],
            )

    report["tuning_sequence"]["MOT20-01"] = {
        "detections": {k: v["summary"] for k, v in det_configs.items()},
        "trackers": tracker_experiments,
    }

    # --- STEP 2: REGRESSION BENCHMARKS (MOT20-02 Ingress 500 + PETS09-S2L1 795) ---
    # Evaluate winning M4 tracker vs M3 tracker on MOT20-02 (frames 1-500) & PETS09-S2L1 (frames 1-795)
    # Using both 1280 and SAHI detections so comparison is completely transparent
    mot02_dir = Path("data/raw/mot20/train/MOT20-02")
    mot02_imgs = sorted(list((mot02_dir / "img1").glob("*.jpg")), key=lambda p: int(p.stem))[:500]
    mot02_gt = [g for g in load_mot20_ground_truth(mot02_dir / "gt" / "gt.txt") if g.frame_index <= 500]

    pf_m02_1280, el_m02_1280, _ = extract_dets_batched(detector, mot02_imgs, imgsz=1280, conf=0.20, batch_size=16)
    pf_m02_sahi, el_m02_sahi, _ = extract_dets_sahi(sahi, mot02_imgs, conf=0.20)

    dm_m02_1280 = evaluator.evaluate_detections(dets_to_records(pf_m02_1280), mot02_gt)
    dm_m02_sahi = evaluator.evaluate_detections(dets_to_records(pf_m02_sahi), mot02_gt)

    report["regression_benchmarks"]["MOT20-02_500"] = {
        "detection_1280": {
            "precision": dm_m02_1280.precision,
            "recall": dm_m02_1280.recall,
            "ap50": dm_m02_1280.ap50,
            "fps": round(500 / el_m02_1280, 2),
        },
        "detection_sahi_960": {
            "precision": dm_m02_sahi.precision,
            "recall": dm_m02_sahi.recall,
            "ap50": dm_m02_sahi.ap50,
            "fps": round(500 / el_m02_sahi, 2),
        },
        "tracking_1280_m3_default": eval_tracker_config(
            TwoStageByteTracker(0.40, 0.10, 0.45, 30, 0.80, occlusion_grace_frames=0),
            pf_m02_1280, mot02_gt, 500, evaluator,
        ),
        "tracking_1280_m4_tuned_grace0": eval_tracker_config(
            TwoStageByteTracker(0.30, 0.10, 0.30, 30, 0.80, occlusion_grace_frames=0),
            pf_m02_1280, mot02_gt, 500, evaluator,
        ),
        "tracking_1280_m4_tuned_grace2": eval_tracker_config(
            TwoStageByteTracker(0.30, 0.10, 0.30, 30, 0.80, occlusion_grace_frames=2, frame_bounds=(1920, 1080)),
            pf_m02_1280, mot02_gt, 500, evaluator,
        ),
        "tracking_sahi_m4_tuned_grace2": eval_tracker_config(
            TwoStageByteTracker(0.30, 0.10, 0.30, 30, 0.80, occlusion_grace_frames=2, frame_bounds=(1920, 1080)),
            pf_m02_sahi, mot02_gt, 500, evaluator,
        ),
    }

    # PETS09-S2L1 regression check
    pets_imgs = sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))
    pets_gt = load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt"))
    pf_pets_1280, el_pets_1280, _ = extract_dets_batched(detector, pets_imgs, imgsz=1280, conf=0.20, batch_size=16)

    report["regression_benchmarks"]["PETS09-S2L1_795"] = {
        "tracking_1280_m3_default": eval_tracker_config(
            TwoStageByteTracker(0.40, 0.10, 0.45, 30, 0.80, frame_rate=7, occlusion_grace_frames=0),
            pf_pets_1280, pets_gt, len(pets_imgs), evaluator,
        ),
        "tracking_1280_m4_tuned_grace0": eval_tracker_config(
            TwoStageByteTracker(0.30, 0.10, 0.30, 30, 0.80, frame_rate=7, occlusion_grace_frames=0),
            pf_pets_1280, pets_gt, len(pets_imgs), evaluator,
        ),
        "tracking_1280_m4_tuned_grace2": eval_tracker_config(
            TwoStageByteTracker(0.30, 0.10, 0.30, 30, 0.80, frame_rate=7, occlusion_grace_frames=2, frame_bounds=(768, 576)),
            pf_pets_1280, pets_gt, len(pets_imgs), evaluator,
        ),
    }

    out_path = Path("data/experiments/m4/m4_2_perception_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved M4.2 experiment report to %s", out_path)


if __name__ == "__main__":
    main()
