"""Independent Evaluation of Density Estimation on Held-Out Sequence Slice: MOT20-02 Frames 1-500.

Evaluates:
- Pipeline A: YOLO 1280px + TwoStageByteTracker
- Pipeline C: Standalone CSRNet Density Estimator
- Pipeline D (Legacy): Gated Density-Assisted Hybrid Counter
- Pipeline D (Smooth): Continuous Sigmoid Gated Counter

Saves results to:
  data/experiments/diagnostics/density_generalization_mot20_02_1_500.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Dict

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.density.csrnet import CSRNetDensityEstimator  # noqa: E402
from crowdflow_dna.tracking.tracker import TwoStageByteTracker  # noqa: E402
from scripts.evaluate_m4_3_counting import compute_metrics  # noqa: E402
from scripts.run_error_decomposition import load_mot20_gt_flexible  # noqa: E402
from scripts.validate_hybrid_gate import (  # noqa: E402
    compute_temporal_stability,
    legacy_gate_count,
    smooth_gate_count,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("density_gen_eval")


def main():
    logger.info("Starting Independent Evaluation on MOT20-02 (Frames 1-500)...")
    gt_path = ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-02" / "gt" / "gt.txt"
    det_cache_path = ROOT / "data" / "experiments" / "m5" / "detections_cache" / "MOT20-02_1_500_sz1280_conf10.json"
    img_dir = ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-02" / "img1"
    weights_path = ROOT / "models" / "density" / "csrnet_shanghaitech.pth"

    # Load Ground Truth (min_vis=0.10 standard)
    gt_recs = load_mot20_gt_flexible(gt_path, min_vis=0.10, start_frame=1, end_frame=500)
    gt_by_f: Dict[int, int] = {}
    for r in gt_recs:
        if not r.ignore:
            gt_by_f[r.frame_index] = gt_by_f.get(r.frame_index, 0) + 1

    frames = sorted(list(gt_by_f.keys()))
    gt_counts = [gt_by_f[f] for f in frames]
    logger.info("Loaded GT for %d frames. Mean GT: %.2f (Min: %d, Max: %d)",
                len(frames), float(np.mean(gt_counts)), min(gt_counts), max(gt_counts))

    # Load 1280px detections
    with open(det_cache_path, "r", encoding="utf-8") as f:
        raw_dets = json.load(f)["detections"]
    dets_1280 = {int(k): [tuple(d) for d in v if d[4] >= 0.20] for k, v in raw_dets.items() if 1 <= int(k) <= 500}

    # Run Tracker
    tracker = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        frame_rate=25,
        occlusion_grace_frames=1,
        frame_bounds=(1920, 1080),
    )
    trk_counts = []
    for f in frames:
        fd = dets_1280.get(f, [])
        trks = tracker.update(fd)
        trk_counts.append(len(trks))

    # Initialize CSRNet
    estimator = CSRNetDensityEstimator(
        weights_path=weights_path,
        target_resolution=(640, 360),
    )
    if not estimator.is_ready:
        logger.error("CSRNet unready: %s", estimator.error_reason)
        return

    # Check cache for CSRNet densities on MOT20-02 1-500
    cache_path = ROOT / "data" / "experiments" / "diagnostics" / "csrnet_densities_mot20_02_1_500.json"
    csr_densities: Dict[int, float] = {}
    csr_elapsed = 0.0

    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            cached_data = json.load(f)
        csr_densities = {int(k): v for k, v in cached_data["densities"].items()}
        csr_elapsed = cached_data.get("elapsed_s", 0.0)
        logger.info("Loaded %d cached CSRNet density frames from %s", len(csr_densities), cache_path)
    else:
        logger.info("Running CSRNet inference on %d frames of MOT20-02 (1-500)...", len(frames))
        t0 = time.perf_counter()
        img_files = sorted(list(img_dir.glob("*.jpg")), key=lambda p: int(p.stem))[:500]
        for idx, p in enumerate(img_files):
            fid = int(p.stem)
            pil_im = Image.open(p).convert("RGB")
            res = estimator.estimate(pil_im)
            csr_densities[fid] = res.estimated_count
            if (idx + 1) % 50 == 0:
                logger.info("Processed %d / %d frames (current FPS: %.2f)",
                            idx + 1, len(img_files), (idx + 1) / max(1e-6, time.perf_counter() - t0))
        csr_elapsed = time.perf_counter() - t0
        logger.info("CSRNet inference finished in %.2fs (%.2f FPS)", csr_elapsed, len(img_files) / max(1e-6, csr_elapsed))

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({
                "scene": "MOT20-02_1_500",
                "frame_count": len(img_files),
                "elapsed_s": round(csr_elapsed, 2),
                "fps": round(len(img_files) / max(1e-6, csr_elapsed), 2),
                "densities": csr_densities,
            }, f, indent=2)

    csr_counts = [int(round(csr_densities.get(f, 0.0))) for f in frames]

    # Compute Hybrid Counts
    leg_hyb_counts = []
    smo_hyb_counts = []
    for i, f in enumerate(frames):
        t_c = trk_counts[i]
        d_c = csr_densities.get(f, 0.0)
        boxes = dets_1280.get(f, [])
        l_cnt, _ = legacy_gate_count(boxes, t_c, d_c, (1920, 1080), coverage_gate=0.10, min_track_count=15)
        s_cnt, _ = smooth_gate_count(boxes, t_c, d_c, (1920, 1080), coverage_gate=0.10, min_track_count=15)
        leg_hyb_counts.append(l_cnt)
        smo_hyb_counts.append(s_cnt)

    # Compile Metrics
    metrics_trk = compute_metrics(gt_counts, trk_counts)
    metrics_csr = compute_metrics(gt_counts, csr_counts)
    metrics_leg = compute_metrics(gt_counts, leg_hyb_counts)
    metrics_smo = compute_metrics(gt_counts, smo_hyb_counts)

    stability = {
        "gt": compute_temporal_stability(gt_counts),
        "yolo_track": compute_temporal_stability(trk_counts),
        "csrnet_standalone": compute_temporal_stability(csr_counts),
        "legacy_hybrid": compute_temporal_stability(leg_hyb_counts),
        "smooth_hybrid": compute_temporal_stability(smo_hyb_counts),
    }

    result = {
        "scene_id": "MOT20-02_1_500_held_out",
        "evaluation_nature": "Held-Out Temporal Slice (Medium Density Indoor Hall)",
        "frame_count": len(frames),
        "mean_gt_count": round(float(np.mean(gt_counts)), 2),
        "metrics": {
            "yolo_track": metrics_trk,
            "csrnet_standalone": metrics_csr,
            "legacy_hybrid": metrics_leg,
            "smooth_hybrid": metrics_smo,
        },
        "temporal_stability": stability,
        "runtime_csrnet": {
            "elapsed_seconds": round(csr_elapsed, 2),
            "fps_cpu": round(len(frames) / max(1e-6, csr_elapsed), 2),
            "target_resolution": [640, 360],
        },
    }

    out_file = ROOT / "data" / "experiments" / "diagnostics" / "density_generalization_mot20_02_1_500.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    logger.info("Saved held-out evaluation results to %s", out_file)
    logger.info("MOT20-02 (1-500) | MAE: YOLO=%.2f | CSRNet=%.2f | LegacyHybrid=%.2f | SmoothHybrid=%.2f",
                metrics_trk["mae"], metrics_csr["mae"], metrics_leg["mae"], metrics_smo["mae"])


if __name__ == "__main__":
    main()
