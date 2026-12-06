"""Comprehensive Benchmark: Standalone & Hybrid Density Estimation vs YOLO Baselines.

Compares across identical held-out sequences:
1. Pipeline A: YOLO 1280px Baseline (TwoStageByteTracker + Gated Hybrid Counter)
2. Pipeline B: YOLO 1920px Candidate Profile (TwoStageByteTracker)
3. Pipeline C: Standalone CSRNet Density Estimator (Direct density integral)
4. Pipeline D: Density-Assisted Hybrid Counter (Tracked IDs + Density Occlusion Gating)

Sequences:
- MOT20-02 Peak (frames 1501-2000, 500 frames) — severe occlusion stress test
- MOT20-01 (frames 1-429, 429 frames) — dense in-domain sequence
- PETS09-S2L1 (frames 401-795, 395 frames) — sparse control (hallucination check)

Outputs:
  data/experiments/diagnostics/density_model_comparison_full.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.density.csrnet import (  # noqa: E402
    CSRNET_SHANGHAITECH_SHA256,
    CSRNetDensityEstimator,
)
from crowdflow_dna.device import get_device_diagnostics  # noqa: E402
from crowdflow_dna.evaluation.perception import (  # noqa: E402
    DetectionRecord,
    PerceptionEvaluator,
)
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count  # noqa: E402
from crowdflow_dna.tracking.tracker import TwoStageByteTracker  # noqa: E402
from scripts.benchmark_perception import load_pets09_ground_truth  # noqa: E402
from scripts.evaluate_m4_3_counting import compute_metrics  # noqa: E402
from scripts.run_error_decomposition import load_mot20_gt_flexible  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("density_benchmark")


def compute_density_assisted_count(
    det_boxes: List[Tuple[float, float, float, float, float, int]],
    track_count: int,
    density_count: float,
    frame_shape: Tuple[int, int],
    coverage_gate: float = 0.10,
    min_track_count_to_gate: int = 15,
) -> Tuple[int, Dict[str, Any]]:
    """Compute density-assisted hybrid count.

    Rules:
    - If density count is missing or scene coverage is below coverage_gate AND track_count < min_track_count_to_gate:
      authority remains 100% discrete tracking (no false overcounting on sparse scenes).
    - If scene coverage is elevated (>= coverage_gate) or track_count >= min_track_count_to_gate,
      and density_count > track_count:
      the residual represents occluded headcount unobserved by bounding-box tracker.
      Smooth sigmoid-like weighting is applied.
    """
    fw, fh = frame_shape
    total_area = float(fw * fh)
    bbox_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in det_boxes)
    coverage = bbox_area / max(1.0, total_area)

    # Sparse regime guard
    if coverage < coverage_gate and track_count < min_track_count_to_gate:
        return track_count, {
            "method": "discrete_track_only",
            "coverage": round(coverage, 4),
            "density_raw": round(density_count, 2),
            "occluded_added": 0,
        }

    # Dense regime assistance
    if density_count > track_count:
        raw_residual = density_count - track_count
        # Weight scales linearly from 0.0 at coverage_gate to 1.0 at coverage_gate + 0.10
        weight = min(1.0, max(0.0, (coverage - coverage_gate) / 0.10))
        # If track count is high, enforce at least 0.5 weight even if coverage is slightly under
        if track_count >= min_track_count_to_gate:
            weight = max(0.50, weight)
        added = int(round(weight * raw_residual))
        hybrid_count = track_count + added
        return hybrid_count, {
            "method": "density_assisted_hybrid",
            "coverage": round(coverage, 4),
            "density_raw": round(density_count, 2),
            "weight": round(weight, 3),
            "occluded_added": added,
        }

    return track_count, {
        "method": "discrete_track_only",
        "coverage": round(coverage, 4),
        "density_raw": round(density_count, 2),
        "occluded_added": 0,
    }


def compute_stratified_metrics(gt_list: List[int], pred_list: List[int]) -> Dict[str, Any]:
    """Compute overall metrics and metrics stratified by crowd density."""
    overall = compute_metrics(gt_list, pred_list)
    gt_arr = np.array(gt_list, dtype=np.float64)
    pred_arr = np.array(pred_list, dtype=np.float64)

    # Strata definitions
    low_mask = gt_arr < 15
    med_mask = (gt_arr >= 15) & (gt_arr < 40)
    high_mask = gt_arr >= 40

    def mask_metrics(m: np.ndarray) -> Dict[str, Any]:
        if not np.any(m):
            return {"sample_count": 0, "mae": None, "rmse": None, "bias": None}
        err = pred_arr[m] - gt_arr[m]
        return {
            "sample_count": int(np.sum(m)),
            "mae": round(float(np.mean(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "bias": round(float(np.mean(err)), 3),
        }

    return {
        "overall": overall,
        "stratified": {
            "low_density_under_15": mask_metrics(low_mask),
            "medium_density_15_to_40": mask_metrics(med_mask),
            "high_density_40_plus": mask_metrics(high_mask),
        },
    }


def get_or_compute_csrnet_densities(
    scene_id: str,
    img_paths: List[Path],
    estimator: CSRNetDensityEstimator,
    cache_path: Path,
) -> Tuple[Dict[int, float], float]:
    """Retrieve cached CSRNet densities or run inference."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    all_cached: Dict[str, Any] = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            all_cached = json.load(f)
        if scene_id in all_cached:
            logger.info("Loaded cached CSRNet densities for %s (%d frames)", scene_id, len(all_cached[scene_id]["densities"]))
            return {int(k): v for k, v in all_cached[scene_id]["densities"].items()}, all_cached[scene_id].get("elapsed_s", 0.0)

    logger.info("Running CSRNet inference on %s (%d frames)...", scene_id, len(img_paths))
    t0 = time.perf_counter()
    densities: Dict[int, float] = {}

    for p in img_paths:
        fid = int("".join(filter(str.isdigit, p.stem.split("_")[-1])))
        pil_im = Image.open(p).convert("RGB")
        res = estimator.estimate(pil_im)
        densities[fid] = res.estimated_count

    elapsed = time.perf_counter() - t0
    logger.info("CSRNet inference for %s finished in %.2fs (%.2f FPS)", scene_id, elapsed, len(img_paths) / max(1e-6, elapsed))

    all_cached[scene_id] = {
        "scene_id": scene_id,
        "frame_count": len(img_paths),
        "elapsed_s": round(elapsed, 2),
        "fps": round(len(img_paths) / max(1e-6, elapsed), 2),
        "densities": densities,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(all_cached, f, indent=2)

    return densities, elapsed


def main() -> None:
    logger.info("Starting Comprehensive Density Model Benchmark...")
    diag = get_device_diagnostics()
    weights_path = ROOT / "models" / "density" / "csrnet_shanghaitech.pth"
    estimator = CSRNetDensityEstimator(
        weights_path=weights_path,
        target_resolution=(640, 360),
    )
    if not estimator.is_ready:
        logger.error("CSRNetDensityEstimator failed to initialize: %s", estimator.error_reason)
        return

    density_cache_path = ROOT / "data" / "experiments" / "diagnostics" / "csrnet_densities_cache.json"

    # Define test scenes
    scenes = [
        {
            "scene_id": "MOT20-02_Peak_1501_2000",
            "det_cache": ROOT / "data" / "experiments" / "m5" / "detections_cache" / "MOT20-02_1501_2000_sz1280_conf10.json",
            "det_cache_1920": ROOT / "data" / "experiments" / "diagnostics" / "MOT20-02_1501_2000_sz1920_conf20.json",
            "img_dir": ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-02" / "img1",
            "gt_path": ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-02" / "gt" / "gt.txt",
            "is_mot": True,
            "start": 1501,
            "end": 2000,
            "fps": 25.0,
            "bounds": (1920, 1080),
        },
        {
            "scene_id": "MOT20-01_1_429",
            "det_cache": ROOT / "data" / "experiments" / "m5" / "detections_cache" / "MOT20-01_sz1280_conf10.json",
            "det_cache_1920": ROOT / "data" / "experiments" / "diagnostics" / "MOT20-01_1_429_sz1920_conf20.json",
            "img_dir": ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-01" / "img1",
            "gt_path": ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-01" / "gt" / "gt.txt",
            "is_mot": True,
            "start": 1,
            "end": 429,
            "fps": 25.0,
            "bounds": (1920, 1080),
        },
        {
            "scene_id": "PETS09-S2L1_401_795",
            "det_cache": ROOT / "data" / "experiments" / "m5" / "detections_cache" / "PETS09-S2L1_401_795_sz1280_conf10.json",
            "det_cache_1920": ROOT / "data" / "experiments" / "diagnostics" / "PETS09-S2L1_401_795_sz1920_conf20.json",
            "img_dir": ROOT / "data" / "raw" / "pets2009" / "S2_L1_View_001",
            "gt_path": ROOT / "data" / "raw" / "pets2009" / "gt" / "gt.txt",
            "is_mot": False,
            "start": 401,
            "end": 795,
            "fps": 7.0,
            "bounds": (768, 576),
        },
    ]

    benchmark_output: Dict[str, Any] = {
        "experiment_id": "EXP-DENSITY-ESTIMATION-COMPARISON-001",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "device_diagnostics": diag,
        "models_evaluated": {
            "csrnet": {
                "architecture": "VGG-16 dilated CNN (16.26M params)",
                "weights_source": "rootstrap-org/crowd-counting (ShanghaiTech)",
                "weights_path": str(weights_path.relative_to(ROOT)),
                "weights_sha256": CSRNET_SHANGHAITECH_SHA256,
                "target_resolution": [640, 360],
            },
            "yolo_1280": {
                "architecture": "YOLOv8n (3.2M params) @ 1280px + TwoStageByteTracker",
                "conf_thresh": 0.20,
            },
            "yolo_1920": {
                "architecture": "YOLOv8n (3.2M params) @ 1920px + TwoStageByteTracker",
                "conf_thresh": 0.20,
            },
        },
        "scenes": {},
    }

    evaluator = PerceptionEvaluator(iou_threshold=0.50)

    for sc in scenes:
        sc_id = sc["scene_id"]
        logger.info("=== Processing Scene: %s ===", sc_id)

        # Load Ground Truth
        if sc["is_mot"]:
            gt_recs = load_mot20_gt_flexible(sc["gt_path"], min_vis=0.10, start_frame=sc["start"], end_frame=sc["end"])
        else:
            all_pets_gt = load_pets09_ground_truth(sc["gt_path"])
            gt_recs = [g for g in all_pets_gt if sc["start"] <= g.frame_index <= sc["end"]]

        gt_by_f: Dict[int, int] = {}
        for g in gt_recs:
            if not g.ignore:
                gt_by_f[g.frame_index] = gt_by_f.get(g.frame_index, 0) + 1

        # Load 1280px detections
        with open(sc["det_cache"], "r", encoding="utf-8") as f:
            raw_1280 = json.load(f)["detections"]
        dets_1280 = {int(k): [tuple(d) for d in v if d[4] >= 0.20] for k, v in raw_1280.items() if sc["start"] <= int(k) <= sc["end"]}

        # Load 1920px detections
        with open(sc["det_cache_1920"], "r", encoding="utf-8") as f:
            raw_1920 = json.load(f)["detections"]
        dets_1920 = {int(k): [tuple(d) for d in v if d[4] >= 0.20] for k, v in raw_1920.items() if sc["start"] <= int(k) <= sc["end"]}

        # Load / Compute CSRNet densities
        if sc["is_mot"]:
            img_files = sorted(list(sc["img_dir"].glob("*.jpg")), key=lambda p: int(p.stem))[sc["start"] - 1 : sc["end"]]
        else:
            img_files = sorted(list(sc["img_dir"].glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))[sc["start"] - 1 : sc["end"]]

        csr_densities, csr_elapsed = get_or_compute_csrnet_densities(sc_id, img_files, estimator, density_cache_path)

        frames = sorted(list(gt_by_f.keys()))
        gt_counts = [gt_by_f.get(fid, 0) for fid in frames]

        # -------------------------------------------------------------
        # Pipeline A: YOLO 1280px Tracking & Legacy Gated Hybrid
        # -------------------------------------------------------------
        tracker_a = TwoStageByteTracker(
            track_high_thresh=0.30,
            track_low_thresh=0.10,
            new_track_thresh=0.30,
            track_buffer=30,
            match_thresh=0.80,
            frame_rate=int(round(sc["fps"])),
            occlusion_grace_frames=1,
            frame_bounds=sc["bounds"],
        )
        trk_counts_a = []
        hyb_legacy_counts = []
        trk_recs_a = []
        for fid in frames:
            fd = dets_1280.get(fid, [])
            trks = tracker_a.update(fd)
            trk_counts_a.append(len(trks))
            # Legacy hybrid count
            cov = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in fd) / float(sc["bounds"][0] * sc["bounds"][1])
            hc, _ = compute_gated_hybrid_count(fd, trks, bbox_coverage_proxy=cov, coverage_gate=0.10)
            hyb_legacy_counts.append(hc)
            for t in trks:
                trk_recs_a.append(DetectionRecord(frame_index=fid, bbox=t.bbox, confidence=0.90, track_id=t.track_id, class_id=0))

        tm_a = evaluator.evaluate_tracking(trk_recs_a, gt_recs)

        # -------------------------------------------------------------
        # Pipeline B: YOLO 1920px Tracking
        # -------------------------------------------------------------
        tracker_b = TwoStageByteTracker(
            track_high_thresh=0.30,
            track_low_thresh=0.10,
            new_track_thresh=0.30,
            track_buffer=30,
            match_thresh=0.80,
            frame_rate=int(round(sc["fps"])),
            occlusion_grace_frames=1,
            frame_bounds=sc["bounds"],
        )
        trk_counts_b = []
        trk_recs_b = []
        for fid in frames:
            fd = dets_1920.get(fid, [])
            trks = tracker_b.update(fd)
            trk_counts_b.append(len(trks))
            for t in trks:
                trk_recs_b.append(DetectionRecord(frame_index=fid, bbox=t.bbox, confidence=0.90, track_id=t.track_id, class_id=0))

        tm_b = evaluator.evaluate_tracking(trk_recs_b, gt_recs)

        # -------------------------------------------------------------
        # Pipeline C: Standalone CSRNet Density Count
        # -------------------------------------------------------------
        csr_counts = [int(round(csr_densities.get(fid, 0.0))) for fid in frames]

        # -------------------------------------------------------------
        # Pipeline D: Density-Assisted Hybrid Counter (1280px + CSRNet)
        # -------------------------------------------------------------
        hyb_density_counts = []
        for i, fid in enumerate(frames):
            fd = dets_1280.get(fid, [])
            t_cnt = trk_counts_a[i]
            d_cnt = csr_densities.get(fid, 0.0)
            h_cnt, _ = compute_density_assisted_count(
                det_boxes=fd,
                track_count=t_cnt,
                density_count=d_cnt,
                frame_shape=sc["bounds"],
                coverage_gate=0.10,
            )
            hyb_density_counts.append(h_cnt)

        # Compile comparison metrics
        metrics_pipe_a_trk = compute_stratified_metrics(gt_counts, trk_counts_a)
        metrics_pipe_a_hyb = compute_stratified_metrics(gt_counts, hyb_legacy_counts)
        metrics_pipe_b_trk = compute_stratified_metrics(gt_counts, trk_counts_b)
        metrics_pipe_c_csr = compute_stratified_metrics(gt_counts, csr_counts)
        metrics_pipe_d_hyb = compute_stratified_metrics(gt_counts, hyb_density_counts)

        scene_summary = {
            "scene_id": sc_id,
            "frame_count": len(frames),
            "mean_gt_count": round(float(np.mean(gt_counts)), 2),
            "pipeline_A_yolo1280_track": {
                "mota": tm_a.mota,
                "hota_50": tm_a.hota,
                "idf1": tm_a.idf1,
                "id_switches": tm_a.id_switches,
                "counting": metrics_pipe_a_trk,
            },
            "pipeline_A_legacy_gated_hybrid": {
                "counting": metrics_pipe_a_hyb,
            },
            "pipeline_B_yolo1920_track": {
                "mota": tm_b.mota,
                "hota_50": tm_b.hota,
                "idf1": tm_b.idf1,
                "id_switches": tm_b.id_switches,
                "counting": metrics_pipe_b_trk,
            },
            "pipeline_C_standalone_csrnet": {
                "counting": metrics_pipe_c_csr,
                "fps_cpu": round(len(frames) / max(1e-6, csr_elapsed), 2),
            },
            "pipeline_D_density_assisted_hybrid": {
                "mota": tm_a.mota,  # tracks unchanged; count enhanced
                "hota_50": tm_a.hota,
                "idf1": tm_a.idf1,
                "id_switches": tm_a.id_switches,
                "counting": metrics_pipe_d_hyb,
            },
        }

        benchmark_output["scenes"][sc_id] = scene_summary

        logger.info(
            "%s | MAE: YOLO1280=%.2f | YOLO1920=%.2f | CSRNet=%.2f | DensityHybrid=%.2f (Bias: %+0.2f)",
            sc_id,
            metrics_pipe_a_trk["overall"]["mae"],
            metrics_pipe_b_trk["overall"]["mae"],
            metrics_pipe_c_csr["overall"]["mae"],
            metrics_pipe_d_hyb["overall"]["mae"],
            metrics_pipe_d_hyb["overall"]["signed_bias"],
        )

    out_file = ROOT / "data" / "experiments" / "diagnostics" / "density_model_comparison_full.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_output, f, indent=2)
    logger.info("Saved complete comparative benchmark results to %s", out_file)


if __name__ == "__main__":
    main()
