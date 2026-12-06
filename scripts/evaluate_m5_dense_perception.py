"""M5 Dense-Crowd Perception, Tracking, and Counting Evaluation Benchmark.

Benchmark protocol for CrowdDNA Milestone M5:
- In-domain evaluation on MOT20-01 (frames 1-1331)
- Regression ingress benchmark on MOT20-02 (frames 1-500)
- Peak-density stress test on MOT20-02 (frames 1501-2000)
- Sparse control on PETS09-S2L1 View 001 (frames 401-795)

Evaluates:
- M4 Locked Baseline (1280px, conf=0.20, TwoStageByteTracker grace=1 + boundary exit margin)
- M5 Dense Tuned (1280px, conf=0.15, TwoStageByteTracker grace=1 + boundary exit margin)
- Strict Tracking (grace=0)

Generates:
- data/experiments/m5/m5_dense_perception_benchmark.json
- data/experiments/m5/m5_counting_validation.json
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
from crowdflow_dna.evaluation.perception import DetectionRecord, GroundTruthRecord, PerceptionEvaluator
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth, load_pets09_ground_truth
from scripts.evaluate_m4_3_counting import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("m5_dense_perception")


def get_or_compute_detections(
    scene_id: str,
    img_files: List[Path],
    detector: Yolov8Detector,
    imgsz: int = 1280,
    min_conf: float = 0.10,
    batch_size: int = 16,
    cache_dir: Path = Path("data/experiments/m5/detections_cache"),
) -> Tuple[Dict[int, List[List[float]]], float]:
    """Retrieve cached detections or execute YOLOv8 inference with batching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{scene_id}_sz{imgsz}_conf{int(min_conf*100)}.json"

    if cache_file.exists():
        logger.info("Loading cached detections for %s from %s", scene_id, cache_file)
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {int(k): v for k, v in data["detections"].items()}, data.get("elapsed_s", 0.0)

    logger.info("Running detector on %d frames for %s (imgsz=%d, conf=%.2f)...", len(img_files), scene_id, imgsz, min_conf)
    t0 = time.perf_counter()
    frame_dets: Dict[int, List[List[float]]] = {}

    for b_idx in range(0, len(img_files), batch_size):
        chunk = img_files[b_idx : b_idx + batch_size]
        imgs = [cv2.imread(str(p)) for p in chunk]
        results = detector._model(imgs, verbose=False, device=detector.device, imgsz=imgsz, conf=min_conf)
        for p, res in zip(chunk, results):
            f_idx = int("".join(filter(str.isdigit, p.stem.split("_")[-1])))
            dets: List[List[float]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clses = res.boxes.cls.cpu().numpy()
                for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clses):
                    if int(cid) == 0:
                        dets.append([float(x1), float(y1), float(x2), float(y2), float(c), 0])
            frame_dets[f_idx] = dets

    elapsed = time.perf_counter() - t0
    logger.info("Finished inference on %s in %.2fs (%.2f FPS)", scene_id, elapsed, len(img_files) / max(1e-6, elapsed))

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump({"scene_id": scene_id, "elapsed_s": elapsed, "detections": frame_dets}, f)

    return frame_dets, elapsed


def evaluate_scene_config(
    scene_id: str,
    frame_dets: Dict[int, List[List[float]]],
    gt_records: List[GroundTruthRecord],
    fps: float,
    bounds: Tuple[int, int],
    det_conf_thresh: float,
    track_high_thresh: float,
    track_low_thresh: float,
    new_track_thresh: float,
    occlusion_grace_frames: int,
    coverage_gate: float = 0.10,
    iou_eval_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Execute tracking and counting evaluation on a scene given detections."""
    evaluator = PerceptionEvaluator(iou_threshold=iou_eval_thresh)
    fw, fh = bounds
    frame_area = float(fw * fh)

    tracker = TwoStageByteTracker(
        track_high_thresh=track_high_thresh,
        track_low_thresh=track_low_thresh,
        new_track_thresh=new_track_thresh,
        track_buffer=30,
        match_thresh=0.80,
        frame_rate=int(round(fps)),
        occlusion_grace_frames=occlusion_grace_frames,
        frame_bounds=bounds,
    )

    gt_by_frame: Dict[int, int] = {}
    for g in gt_records:
        if not g.ignore:
            gt_by_frame[g.frame_index] = gt_by_frame.get(g.frame_index, 0) + 1

    det_recs: List[DetectionRecord] = []
    trk_recs: List[DetectionRecord] = []
    gt_counts, trk_counts, hyb_counts = [], [], []

    sorted_frames = sorted(frame_dets.keys())
    for f_idx in sorted_frames:
        raw_dets = frame_dets[f_idx]
        filtered_dets = [tuple(d) for d in raw_dets if d[4] >= det_conf_thresh]

        tracks = tracker.update(filtered_dets)

        tot_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in filtered_dets)
        coverage = tot_area / frame_area
        hyb_c, _ = compute_gated_hybrid_count(filtered_dets, tracks, bbox_coverage_proxy=coverage, coverage_gate=coverage_gate)

        g_c = gt_by_frame.get(f_idx, 0)
        gt_counts.append(g_c)
        trk_counts.append(len(tracks))
        hyb_counts.append(hyb_c)

        for d in filtered_dets:
            det_recs.append(DetectionRecord(frame_index=f_idx, bbox=tuple(d[:4]), confidence=d[4], class_id=0))
        for trk in tracks:
            trk_recs.append(DetectionRecord(frame_index=f_idx, bbox=trk.bbox, confidence=0.90, track_id=trk.track_id, class_id=0))

    dm = evaluator.evaluate_detections(det_recs, gt_records)
    tm = evaluator.evaluate_tracking(trk_recs, gt_records)
    trk_metrics = compute_metrics(gt_counts, trk_counts)
    hyb_metrics = compute_metrics(gt_counts, hyb_counts)

    return {
        "scene_id": scene_id,
        "frames_evaluated": len(sorted_frames),
        "parameters": {
            "det_conf": det_conf_thresh,
            "track_high": track_high_thresh,
            "track_low": track_low_thresh,
            "new_track": new_track_thresh,
            "occlusion_grace_frames": occlusion_grace_frames,
            "coverage_gate": coverage_gate,
        },
        "detection": {
            "precision": dm.precision,
            "recall": dm.recall,
            "f1": dm.f1,
            "ap50": dm.ap50,
            "tp": dm.tp,
            "fp": dm.fp,
            "fn": dm.fn,
        },
        "tracking": {
            "mota": tm.mota,
            "idf1": tm.idf1,
            "hota_50": tm.hota_50,
            "id_switches": tm.id_switches,
            "mostly_tracked": tm.mostly_tracked,
            "mostly_lost": tm.mostly_lost,
        },
        "counting_track": trk_metrics,
        "counting_hybrid": hyb_metrics,
    }


def main() -> None:
    """Execute complete M5 dense perception and counting benchmark."""
    logger.info("Initializing M5 dense perception and counting evaluation...")
    detector = Yolov8Detector("yolov8n.pt")

    # Load image file lists
    m01_imgs = sorted(list(Path("data/raw/mot20/train/MOT20-01/img1").glob("*.jpg")), key=lambda p: int(p.stem))
    m01_gt = load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-01/gt/gt.txt"))

    m02_imgs = sorted(list(Path("data/raw/mot20/train/MOT20-02/img1").glob("*.jpg")), key=lambda p: int(p.stem))
    m02_gt = load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-02/gt/gt.txt"))

    m02_ingress_imgs = m02_imgs[:500]
    m02_ingress_gt = [g for g in m02_gt if g.frame_index <= 500]

    m02_peak_imgs = m02_imgs[1500:2000]
    m02_peak_gt = [g for g in m02_gt if 1501 <= g.frame_index <= 2000]

    p_imgs = sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))[400:]
    p_gt_all = load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt"))
    p_holdout_gt = [g for g in p_gt_all if g.frame_index >= 401]

    # Pre-compute or load detections
    m01_dets, m01_t = get_or_compute_detections("MOT20-01", m01_imgs, detector, imgsz=1280, min_conf=0.10)
    m02_ing_dets, m02_ing_t = get_or_compute_detections("MOT20-02_1_500", m02_ingress_imgs, detector, imgsz=1280, min_conf=0.10)
    m02_peak_dets, m02_peak_t = get_or_compute_detections("MOT20-02_1501_2000", m02_peak_imgs, detector, imgsz=1280, min_conf=0.10)
    p_dets, p_t = get_or_compute_detections("PETS09-S2L1_401_795", p_imgs, detector, imgsz=1280, min_conf=0.10)

    scenes = [
        ("MOT20-01", m01_dets, m01_gt, 25.0, (1920, 1080), m01_t),
        ("MOT20-02_1_500", m02_ing_dets, m02_ingress_gt, 25.0, (1920, 1080), m02_ing_t),
        ("MOT20-02_1501_2000", m02_peak_dets, m02_peak_gt, 25.0, (1920, 1080), m02_peak_t),
        ("PETS09-S2L1_401_795", p_dets, p_holdout_gt, 7.0, (768, 576), p_t),
    ]

    configs = {
        "M4_Locked_Grace1": {
            "det_conf": 0.20,
            "track_high": 0.30,
            "track_low": 0.10,
            "new_track": 0.30,
            "grace": 1,
        },
        "M5_DenseTuned_Grace1": {
            "det_conf": 0.15,
            "track_high": 0.25,
            "track_low": 0.10,
            "new_track": 0.25,
            "grace": 1,
        },
        "Strict_ByteTrack_Grace0": {
            "det_conf": 0.20,
            "track_high": 0.30,
            "track_low": 0.10,
            "new_track": 0.30,
            "grace": 0,
        },
    }

    benchmark_results: Dict[str, Any] = {
        "experiment_id": "EXP-M5-DENSE-PERCEPTION-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detector.device,
        "detector_model": "yolov8n.pt",
        "evaluation_protocol": "Standardized CLEAR-MOT, HOTA_50, and SI-compliant counting",
        "runs": {},
    }

    counting_results: Dict[str, Any] = {
        "experiment_id": "EXP-M5-COUNTING-VALIDATION-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detector.device,
        "scenes": {},
    }

    print("\n" + "=" * 115)
    print(f"{'Scene ID':<22} | {'Config':<22} | {'AP50':<6} | {'HOTA_50':<8} | {'MOTA':<7} | {'Trk MAE':<8} | {'Hyb MAE':<8} | {'Trk Bias':<8}")
    print("-" * 115)

    for cfg_name, cfg in configs.items():
        benchmark_results["runs"][cfg_name] = {}
        for sc_name, dets, gt, fps, bnds, el_t in scenes:
            res = evaluate_scene_config(
                scene_id=sc_name,
                frame_dets=dets,
                gt_records=gt,
                fps=fps,
                bounds=bnds,
                det_conf_thresh=cfg["det_conf"],
                track_high_thresh=cfg["track_high"],
                track_low_thresh=cfg["track_low"],
                new_track_thresh=cfg["new_track"],
                occlusion_grace_frames=cfg["grace"],
            )
            benchmark_results["runs"][cfg_name][sc_name] = res
            if sc_name not in counting_results["scenes"]:
                counting_results["scenes"][sc_name] = {}
            counting_results["scenes"][sc_name][cfg_name] = {
                "track": res["counting_track"],
                "hybrid": res["counting_hybrid"],
            }

            d_ap = res["detection"]["ap50"]
            t_hota = res["tracking"]["hota_50"]
            t_mota = res["tracking"]["mota"]
            t_mae = res["counting_track"]["mae"]
            h_mae = res["counting_hybrid"]["mae"]
            t_bias = res["counting_track"]["signed_bias"]

            print(f"{sc_name:<22} | {cfg_name:<22} | {d_ap:<6.4f} | {t_hota:<8.4f} | {t_mota:<7.4f} | {t_mae:<8.3f} | {h_mae:<8.3f} | {t_bias:<+8.3f}")

    print("=" * 115)

    # Save artifact outputs
    out_dir = Path("data/experiments/m5")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "m5_dense_perception_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
    logger.info("Saved %s", out_dir / "m5_dense_perception_benchmark.json")

    with open(out_dir / "m5_counting_validation.json", "w", encoding="utf-8") as f:
        json.dump(counting_results, f, indent=2)
    logger.info("Saved %s", out_dir / "m5_counting_validation.json")


if __name__ == "__main__":
    main()
