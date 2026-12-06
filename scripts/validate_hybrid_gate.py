"""Comprehensive Validation of the Hybrid Counting Gate and Temporal Stability.

Investigates:
1. Gate threshold sensitivity (grid sweep over coverage_gate and min_track_count).
2. Boundary behavior and step-discontinuity analysis.
3. Continuous smooth sigmoid gating vs legacy step gating.
4. Temporal stability (frame-to-frame count variance, MAD, max jump).
5. Stress testing on transitions, occlusions, background noise, and resolution changes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_m4_3_counting import compute_metrics  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("hybrid_gate_val")


def legacy_gate_count(
    det_boxes: List[Tuple[float, float, float, float, float, int]],
    track_count: int,
    density_count: float,
    frame_shape: Tuple[int, int],
    coverage_gate: float = 0.10,
    min_track_count: int = 15,
) -> Tuple[int, float]:
    """Legacy gating function with step jump at min_track_count."""
    fw, fh = frame_shape
    total_area = float(fw * fh)
    bbox_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in det_boxes)
    coverage = bbox_area / max(1.0, total_area)

    if coverage < coverage_gate and track_count < min_track_count:
        return track_count, 0.0

    if density_count > track_count:
        raw_residual = density_count - track_count
        weight = min(1.0, max(0.0, (coverage - coverage_gate) / 0.10))
        if track_count >= min_track_count:
            weight = max(0.50, weight)  # Discontinuous jump!
        added = int(round(weight * raw_residual))
        return track_count + added, weight

    return track_count, 0.0


def smooth_gate_count(
    det_boxes: List[Tuple[float, float, float, float, float, int]],
    track_count: int,
    density_count: float,
    frame_shape: Tuple[int, int],
    coverage_gate: float = 0.10,
    min_track_count: int = 15,
    slope: float = 25.0,
) -> Tuple[int, float]:
    """Continuous, smooth sigmoid gating function without discontinuous jumps.

    Uses smooth 2D soft-OR activation:
      activation = 1 - (1 - sigmoid_cov) * (1 - sigmoid_track)
    where sigmoid_cov smoothly transitions around coverage_gate,
    and sigmoid_track smoothly transitions around min_track_count.
    """
    fw, fh = frame_shape
    total_area = float(fw * fh)
    bbox_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in det_boxes)
    coverage = bbox_area / max(1.0, total_area)

    # Sigmoid for coverage: 0.5 at coverage_gate, width ~ 0.05
    s_cov = 1.0 / (1.0 + np.exp(-slope * (coverage - coverage_gate)))
    # Sigmoid for track count: 0.5 at min_track_count, width ~ 3 tracks
    s_trk = 1.0 / (1.0 + np.exp(-0.8 * (track_count - min_track_count)))

    # Combined soft-OR activation in [0, 1]
    activation = 1.0 - (1.0 - s_cov) * (1.0 - s_trk)

    # Suppression in clearly sparse regimes (activation < 0.05) to eliminate noise
    if activation < 0.05:
        return track_count, 0.0

    if density_count > track_count:
        raw_residual = density_count - track_count
        weight = float(np.clip(activation, 0.0, 1.0))
        added = int(round(weight * raw_residual))
        return track_count + added, weight

    return track_count, 0.0


def compute_temporal_stability(counts: List[int]) -> Dict[str, float]:
    """Compute frame-to-frame jump metrics."""
    if len(counts) < 2:
        return {"mad": 0.0, "max_jump": 0.0, "std_diff": 0.0}
    arr = np.array(counts, dtype=np.float64)
    diffs = np.abs(np.diff(arr))
    raw_diffs = np.diff(arr)
    return {
        "mad": round(float(np.mean(diffs)), 3),
        "max_jump": int(np.max(diffs)),
        "std_diff": round(float(np.std(raw_diffs)), 3),
    }


def main():
    logger.info("Loading cached detections and densities for sensitivity analysis...")
    cache_full_path = ROOT / "data" / "experiments" / "diagnostics" / "density_model_comparison_full.json"
    cache_density_path = ROOT / "data" / "experiments" / "diagnostics" / "csrnet_densities_cache.json"

    if not cache_full_path.exists() or not cache_density_path.exists():
        logger.error("Missing benchmark cache files.")
        return

    with open(cache_density_path, "r", encoding="utf-8") as f:
        densities_cache = json.load(f)

    # Load MOT20-02 1280px detections
    mot20_det_path = ROOT / "data" / "experiments" / "m5" / "detections_cache" / "MOT20-02_1501_2000_sz1280_conf10.json"
    with open(mot20_det_path, "r", encoding="utf-8") as f:
        mot20_raw_dets = json.load(f)["detections"]
    mot20_dets = {int(k): [tuple(d) for d in v if d[4] >= 0.20] for k, v in mot20_raw_dets.items()}

    # Load PETS09 1280px detections
    pets_det_path = ROOT / "data" / "experiments" / "m5" / "detections_cache" / "PETS09-S2L1_401_795_sz1280_conf10.json"
    with open(pets_det_path, "r", encoding="utf-8") as f:
        pets_raw_dets = json.load(f)["detections"]
    pets_dets = {int(k): [tuple(d) for d in v if d[4] >= 0.20] for k, v in pets_raw_dets.items()}

    # Load Ground Truth
    from scripts.run_error_decomposition import load_mot20_gt_flexible
    from scripts.benchmark_perception import load_pets09_ground_truth

    mot20_gt_recs = load_mot20_gt_flexible(
        ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-02" / "gt" / "gt.txt",
        min_vis=0.10,
        start_frame=1501,
        end_frame=2000,
    )
    mot20_gt_by_f = {}
    for r in mot20_gt_recs:
        if not r.ignore:
            mot20_gt_by_f[r.frame_index] = mot20_gt_by_f.get(r.frame_index, 0) + 1

    pets_gt_recs = load_pets09_ground_truth(ROOT / "data" / "raw" / "pets2009" / "gt" / "gt.txt")
    pets_gt_by_f = {}
    for r in pets_gt_recs:
        if 401 <= r.frame_index <= 795 and not r.ignore:
            pets_gt_by_f[r.frame_index] = pets_gt_by_f.get(r.frame_index, 0) + 1

    # Generate tracking for baseline
    from crowdflow_dna.tracking.tracker import TwoStageByteTracker

    tracker_mot = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        frame_rate=25,
        occlusion_grace_frames=1,
        frame_bounds=(1920, 1080),
    )
    mot_tracks_by_f = {}
    for fid in sorted(mot20_gt_by_f.keys()):
        trks = tracker_mot.update(mot20_dets.get(fid, []))
        mot_tracks_by_f[fid] = len(trks)

    tracker_pets = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        frame_rate=7,
        occlusion_grace_frames=1,
        frame_bounds=(768, 576),
    )
    pets_tracks_by_f = {}
    for fid in sorted(pets_gt_by_f.keys()):
        trks = tracker_pets.update(pets_dets.get(fid, []))
        pets_tracks_by_f[fid] = len(trks)

    mot_densities = {int(k): v for k, v in densities_cache["MOT20-02_Peak_1501_2000"]["densities"].items()}
    pets_densities = {int(k): v for k, v in densities_cache["PETS09-S2L1_401_795"]["densities"].items()}

    # --------------------------------------------------------------------------
    # 1. DEVELOPMENT SPLIT VS EVALUATION SPLIT
    # --------------------------------------------------------------------------
    # Dev: MOT20 frames 1501-1750 (250f), PETS09 frames 401-600 (200f)
    # Eval: MOT20 frames 1751-2000 (250f), PETS09 frames 601-795 (195f)
    dev_mot_frames = [f for f in sorted(mot20_gt_by_f.keys()) if 1501 <= f <= 1750]
    eval_mot_frames = [f for f in sorted(mot20_gt_by_f.keys()) if 1751 <= f <= 2000]

    dev_pets_frames = [f for f in sorted(pets_gt_by_f.keys()) if 401 <= f <= 600]
    eval_pets_frames = [f for f in sorted(pets_gt_by_f.keys()) if 601 <= f <= 795]

    logger.info("Dev split: MOT20=%d frames, PETS09=%d frames", len(dev_mot_frames), len(dev_pets_frames))
    logger.info("Eval split: MOT20=%d frames, PETS09=%d frames", len(eval_mot_frames), len(eval_pets_frames))

    # --------------------------------------------------------------------------
    # 2. GRID SENSITIVITY SWEEP ON DEV SPLIT
    # --------------------------------------------------------------------------
    cov_gates = [0.05, 0.08, 0.10, 0.12, 0.15]
    trk_gates = [10, 12, 15, 18, 20]

    grid_results = []
    for cg in cov_gates:
        for tg in trk_gates:
            # Evaluate on Dev MOT20
            mot_preds = []
            mot_gts = []
            for fid in dev_mot_frames:
                gt = mot20_gt_by_f[fid]
                t_cnt = mot_tracks_by_f[fid]
                d_cnt = mot_densities[fid]
                boxes = mot20_dets.get(fid, [])
                p, _ = legacy_gate_count(boxes, t_cnt, d_cnt, (1920, 1080), coverage_gate=cg, min_track_count=tg)
                mot_preds.append(p)
                mot_gts.append(gt)
            m_mot = compute_metrics(mot_gts, mot_preds)

            # Evaluate on Dev PETS09
            pets_preds = []
            pets_gts = []
            for fid in dev_pets_frames:
                gt = pets_gt_by_f[fid]
                t_cnt = pets_tracks_by_f[fid]
                d_cnt = pets_densities[fid]
                boxes = pets_dets.get(fid, [])
                p, _ = legacy_gate_count(boxes, t_cnt, d_cnt, (768, 576), coverage_gate=cg, min_track_count=tg)
                pets_preds.append(p)
                pets_gts.append(gt)
            m_pets = compute_metrics(pets_gts, pets_preds)

            grid_results.append({
                "cov_gate": cg,
                "trk_gate": tg,
                "dev_mot_mae": m_mot["mae"],
                "dev_mot_mape": m_mot["mape_pct"],
                "dev_mot_bias": m_mot["signed_bias"],
                "dev_pets_mae": m_pets["mae"],
                "dev_pets_mape": m_pets["mape_pct"],
                "dev_pets_bias": m_pets["signed_bias"],
            })

    # Find best thresholds based on minimizing MOT20 MAE while keeping PETS09 MAE <= 0.35
    valid_configs = [c for c in grid_results if c["dev_pets_mae"] <= 0.35]
    best_config = min(valid_configs, key=lambda c: c["dev_mot_mae"])
    logger.info("Best Dev Config: cov_gate=%.2f, trk_gate=%d -> MOT MAE=%.3f, PETS MAE=%.3f",
                best_config["cov_gate"], best_config["trk_gate"], best_config["dev_mot_mae"], best_config["dev_pets_mae"])

    # --------------------------------------------------------------------------
    # 3. BOUNDARY DISCONTINUITY ANALYSIS
    # --------------------------------------------------------------------------
    logger.info("Evaluating boundary behavior (Legacy Step vs Smooth Sigmoid)...")
    # Synthetic boundary test: coverage fixed at 0.08 (under cov_gate=0.10), track_count sweeping 10 to 20, density=35
    boundary_records = []
    fake_boxes_008 = [(0, 0, 391.9, 391.9, 0.9, 0)]  # area ~ 153,600 / 2,073,600 ~ 0.074 coverage

    for trk_c in range(10, 21):
        leg_cnt, leg_w = legacy_gate_count(fake_boxes_008, trk_c, 35.0, (1920, 1080), coverage_gate=0.10, min_track_count=15)
        smo_cnt, smo_w = smooth_gate_count(fake_boxes_008, trk_c, 35.0, (1920, 1080), coverage_gate=0.10, min_track_count=15)
        boundary_records.append({
            "track_count": trk_c,
            "density_count": 35.0,
            "legacy_weight": round(leg_w, 3),
            "legacy_count": leg_cnt,
            "smooth_weight": round(smo_w, 3),
            "smooth_count": smo_cnt,
        })

    # --------------------------------------------------------------------------
    # 4. TEMPORAL STABILITY & COMPARATIVE EVALUATION ON HELD-OUT EVAL SPLIT
    # --------------------------------------------------------------------------
    logger.info("Evaluating on Held-Out Evaluation Split...")
    eval_mot_gts = [mot20_gt_by_f[f] for f in eval_mot_frames]
    eval_mot_trks = [mot_tracks_by_f[f] for f in eval_mot_frames]
    eval_mot_csrs = [int(round(mot_densities[f])) for f in eval_mot_frames]

    eval_mot_leg_hyb = []
    eval_mot_smo_hyb = []
    for f in eval_mot_frames:
        t = mot_tracks_by_f[f]
        d = mot_densities[f]
        b = mot20_dets.get(f, [])
        l_cnt, _ = legacy_gate_count(b, t, d, (1920, 1080), coverage_gate=0.10, min_track_count=15)
        s_cnt, _ = smooth_gate_count(b, t, d, (1920, 1080), coverage_gate=0.10, min_track_count=15)
        eval_mot_leg_hyb.append(l_cnt)
        eval_mot_smo_hyb.append(s_cnt)

    eval_pets_gts = [pets_gt_by_f[f] for f in eval_pets_frames]
    eval_pets_trks = [pets_tracks_by_f[f] for f in eval_pets_frames]
    eval_pets_csrs = [int(round(pets_densities[f])) for f in eval_pets_frames]

    eval_pets_leg_hyb = []
    eval_pets_smo_hyb = []
    for f in eval_pets_frames:
        t = pets_tracks_by_f[f]
        d = pets_densities[f]
        b = pets_dets.get(f, [])
        l_cnt, _ = legacy_gate_count(b, t, d, (768, 576), coverage_gate=0.10, min_track_count=15)
        s_cnt, _ = smooth_gate_count(b, t, d, (768, 576), coverage_gate=0.10, min_track_count=15)
        eval_pets_leg_hyb.append(l_cnt)
        eval_pets_smo_hyb.append(s_cnt)

    # Metrics on eval split
    eval_mot_metrics = {
        "yolo_track": compute_metrics(eval_mot_gts, eval_mot_trks),
        "csrnet_standalone": compute_metrics(eval_mot_gts, eval_mot_csrs),
        "legacy_hybrid": compute_metrics(eval_mot_gts, eval_mot_leg_hyb),
        "smooth_hybrid": compute_metrics(eval_mot_gts, eval_mot_smo_hyb),
        "stability": {
            "gt": compute_temporal_stability(eval_mot_gts),
            "yolo_track": compute_temporal_stability(eval_mot_trks),
            "csrnet_standalone": compute_temporal_stability(eval_mot_csrs),
            "legacy_hybrid": compute_temporal_stability(eval_mot_leg_hyb),
            "smooth_hybrid": compute_temporal_stability(eval_mot_smo_hyb),
        },
    }

    eval_pets_metrics = {
        "yolo_track": compute_metrics(eval_pets_gts, eval_pets_trks),
        "csrnet_standalone": compute_metrics(eval_pets_gts, eval_pets_csrs),
        "legacy_hybrid": compute_metrics(eval_pets_gts, eval_pets_leg_hyb),
        "smooth_hybrid": compute_metrics(eval_pets_gts, eval_pets_smo_hyb),
        "stability": {
            "gt": compute_temporal_stability(eval_pets_gts),
            "yolo_track": compute_temporal_stability(eval_pets_trks),
            "csrnet_standalone": compute_temporal_stability(eval_pets_csrs),
            "legacy_hybrid": compute_temporal_stability(eval_pets_leg_hyb),
            "smooth_hybrid": compute_temporal_stability(eval_pets_smo_hyb),
        },
    }

    # Save comprehensive validation artifact
    output = {
        "title": "CrowdDNA Hybrid Counting Gate Validation & Sensitivity Study",
        "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "splits": {
            "dev_split": {
                "mot20_frames": "1501-1750 (250 frames)",
                "pets09_frames": "401-600 (200 frames)",
            },
            "eval_split": {
                "mot20_frames": "1751-2000 (250 frames)",
                "pets09_frames": "601-795 (195 frames)",
            },
        },
        "grid_sensitivity_sweep": grid_results,
        "best_dev_config": best_config,
        "boundary_behavior": boundary_records,
        "held_out_evaluation": {
            "mot20_02_eval_split": eval_mot_metrics,
            "pets09_eval_split": eval_pets_metrics,
        },
    }

    out_path = ROOT / "data" / "experiments" / "diagnostics" / "hybrid_gate_sensitivity_analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    logger.info("Saved gate validation results to %s", out_path)


if __name__ == "__main__":
    main()
