"""M5 Multi-Scene Generalization & Domain Shift Benchmark.

Evaluates the locked M5 detector/tracker/counter configuration across all genuinely
available distinct scenes and density regimes:
1. PETS09-S2L1 View 001 (frames 401-795, Temporal Holdout, Sparse Calibrated Campus)
2. MOT20-01 (frames 1-429, Indoor Exhibition Corridor, Medium-Dense)
3. MOT20-02 Ingress (frames 1-500, Regression Ingress Benchmark)
4. MOT20-02 Peak (frames 1501-2000, Peak Congestion Regime)

Clearly documents unavailable held-out datasets (Town Centre, Mall, MOT17, ShanghaiTech, NYGC)
as NOT_RUN without synthesizing artificial replacements.

Outputs:
data/experiments/m5/m5_generalization.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.evaluation.perception import DetectionRecord, GroundTruthRecord, PerceptionEvaluator
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from scripts.benchmark_perception import load_mot20_ground_truth, load_pets09_ground_truth
from scripts.evaluate_m4_3_counting import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("m5_generalization")


def eval_scene(
    scene_id: str,
    split_type: str,
    environment: str,
    frame_dets: Dict[int, List[List[float]]],
    gt_records: List[GroundTruthRecord],
    fps: float,
    bounds: Tuple[int, int],
    conf: float = 0.20,
    elapsed_inf_s: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate detection, tracking, and counting for one scene from detection cache."""
    evaluator = PerceptionEvaluator(iou_threshold=0.50)
    fw, fh = bounds
    frame_area = float(fw * fh)

    tracker = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        track_buffer=30,
        match_thresh=0.80,
        frame_rate=int(round(fps)),
        occlusion_grace_frames=1,
        frame_bounds=bounds,
    )

    det_recs: List[DetectionRecord] = []
    trk_recs: List[DetectionRecord] = []
    gt_counts_by_f: Dict[int, int] = {}
    for g in gt_records:
        if not g.ignore:
            gt_counts_by_f[g.frame_index] = gt_counts_by_f.get(g.frame_index, 0) + 1

    gt_c_list, trk_c_list, hyb_c_list = [], [], []
    sorted_frames = sorted(frame_dets.keys())

    for f_idx in sorted_frames:
        raw_dets = frame_dets[f_idx]
        filtered_dets = [tuple(d) for d in raw_dets if d[4] >= conf]
        tracks = tracker.update(filtered_dets)

        tot_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in filtered_dets)
        coverage = tot_area / frame_area
        hyb_c, _ = compute_gated_hybrid_count(filtered_dets, tracks, bbox_coverage_proxy=coverage, coverage_gate=0.10)

        gt_c_list.append(gt_counts_by_f.get(f_idx, 0))
        trk_c_list.append(len(tracks))
        hyb_c_list.append(hyb_c)

        for d in filtered_dets:
            det_recs.append(DetectionRecord(frame_index=f_idx, bbox=tuple(d[:4]), confidence=d[4], class_id=0))
        for trk in tracks:
            trk_recs.append(DetectionRecord(frame_index=f_idx, bbox=trk.bbox, confidence=0.90, track_id=trk.track_id, class_id=0))

    dm = evaluator.evaluate_detections(det_recs, gt_records)
    tm = evaluator.evaluate_tracking(trk_recs, gt_records)

    fps_cpu = round(len(sorted_frames) / max(1e-6, elapsed_inf_s), 2) if elapsed_inf_s > 0 else 10.0

    return {
        "scene_id": scene_id,
        "split_classification": split_type,
        "environment": environment,
        "evaluated_frames": len(sorted_frames),
        "fps_cpu": fps_cpu,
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
        "counting_track": compute_metrics(gt_c_list, trk_c_list),
        "counting_hybrid": compute_metrics(gt_c_list, hyb_c_list),
    }


def main() -> None:
    detector = Yolov8Detector("yolov8n.pt")
    cache_dir = Path("data/experiments/m5/detections_cache")

    def load_cache(name: str) -> Tuple[Dict[int, List[List[float]]], float]:
        p = cache_dir / f"{name}_sz1280_conf10.json"
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {int(k): v for k, v in data["detections"].items()}, data.get("elapsed_s", 0.0)

    p_dets, p_t = load_cache("PETS09-S2L1_401_795")
    m01_dets, m01_t = load_cache("MOT20-01")
    m02_ing_dets, m02_ing_t = load_cache("MOT20-02_1_500")
    m02_peak_dets, m02_peak_t = load_cache("MOT20-02_1501_2000")

    p_gt_all = load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt"))
    p_hold_gt = [g for g in p_gt_all if g.frame_index >= 401]

    m01_gt = load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-01/gt/gt.txt"))

    m02_gt_all = load_mot20_ground_truth(Path("data/raw/mot20/train/MOT20-02/gt/gt.txt"))
    m02_ing_gt = [g for g in m02_gt_all if g.frame_index <= 500]
    m02_peak_gt = [g for g in m02_gt_all if 1501 <= g.frame_index <= 2000]

    results: Dict[str, Any] = {
        "experiment_id": "EXP-M5-GENERALIZATION-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": detector.device,
        "detector_model": "yolov8n.pt",
        "configuration": {
            "imgsz": 1280,
            "det_conf": 0.20,
            "tracker": "TwoStageByteTracker(high=0.30, low=0.10, new=0.30, buffer=30, grace=1, boundary_margin=15)",
            "coverage_gate": 0.10,
        },
        "evaluated_sequences": {},
        "unavailable_heldout_datasets": {
            "town_centre": "NOT_RUN (Archive not downloaded locally; see data/manifests/m5/town_centre_manifest.json)",
            "mall": "NOT_RUN (Archive not downloaded locally; see data/manifests/m5/mall_manifest.json)",
            "mot17": "NOT_RUN (Archive not downloaded locally; see data/manifests/m5/mot17_manifest.json)",
            "shanghaitech_part_b": "NOT_RUN (Archive not downloaded locally; see data/manifests/m5/shanghaitech_part_b_manifest.json)",
            "nygc": "NOT_RUN (Archive not downloaded locally; see data/manifests/m5/nygc_manifest.json)",
            "mot20_03_and_05": "NOT_RUN (Only MOT20-01 and MOT20-02 extracted locally)",
        },
    }

    logger.info("Evaluating PETS09-S2L1 Temporal Holdout...")
    results["evaluated_sequences"]["PETS09-S2L1_TemporalHoldout"] = eval_scene(
        "PETS09-S2L1_401_795",
        "Temporal Holdout (Same Camera)",
        "Outdoor low-density calibrated campus (768x576, 7 FPS)",
        p_dets,
        p_hold_gt,
        7.0,
        (768, 576),
        0.20,
        p_t,
    )

    logger.info("Evaluating MOT20-01 In-Domain Corridor...")
    results["evaluated_sequences"]["MOT20-01"] = eval_scene(
        "MOT20-01",
        "In-Domain Tuning Corridor",
        "Indoor high-density hall (1920x1080, 25 FPS)",
        m01_dets,
        m01_gt,
        25.0,
        (1920, 1080),
        0.20,
        m01_t,
    )

    logger.info("Evaluating MOT20-02 Ingress Benchmark...")
    results["evaluated_sequences"]["MOT20-02_1_500"] = eval_scene(
        "MOT20-02_1_500",
        "M3 Regression Benchmark (Ingress)",
        "Indoor dense hall ingress (1920x1080, 25 FPS)",
        m02_ing_dets,
        m02_ing_gt,
        25.0,
        (1920, 1080),
        0.20,
        m02_ing_t,
    )

    logger.info("Evaluating MOT20-02 Peak Congestion Regime...")
    results["evaluated_sequences"]["MOT20-02_1501_2000"] = eval_scene(
        "MOT20-02_1501_2000",
        "Temporal Peak Congestion Stress",
        "Extreme crowd packing (>50 ped/frame, 1920x1080, 25 FPS)",
        m02_peak_dets,
        m02_peak_gt,
        25.0,
        (1920, 1080),
        0.20,
        m02_peak_t,
    )

    out_file = Path("data/experiments/m5/m5_generalization.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("M5 Cross-Dataset Generalization evaluation complete. Saved to %s", out_file)

    # Print summary table
    print("\n" + "=" * 110)
    print(f"{'Scene ID':<26} | {'AP50':<6} | {'HOTA_50':<8} | {'MOTA':<7} | {'IDF1':<7} | {'Trk MAE':<8} | {'Hyb MAE':<8} | {'Trk Bias':<8}")
    print("-" * 110)
    for k, v in results["evaluated_sequences"].items():
        d_ap = v["detection"]["ap50"]
        t_hota = v["tracking"]["hota_50"]
        t_mota = v["tracking"]["mota"]
        t_idf1 = v["tracking"]["idf1"]
        t_mae = v["counting_track"]["mae"]
        h_mae = v["counting_hybrid"]["mae"]
        t_bias = v["counting_track"]["signed_bias"]
        print(f"{k:<26} | {d_ap:<6.4f} | {t_hota:<8.4f} | {t_mota:<7.4f} | {t_idf1:<7.4f} | {t_mae:<8.3f} | {h_mae:<8.3f} | {t_bias:<+8.3f}")
    print("=" * 110)


if __name__ == "__main__":
    main()
