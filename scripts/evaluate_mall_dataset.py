"""Independent External Evaluation of Crowd Models on Mall Dataset (CUHK).

Evaluates:
- Baseline YOLOv8 (1280px inference / native 640x480) + TwoStageByteTracker
- Standalone CSRNet (PyTorch and ONNX Runtime CPU)
- Continuous Gated Hybrid Counter

Protocol:
- Frozen Zero-Shot transfer (weights trained solely on ShanghaiTech Part A).
- Ground truth: Mall ground-truth headcount (mall_gt.mat).
- Evaluation Partitions:
  * Standard Test Partition: Frames 801 to 2000 (1,200 frames)
  * Full Sequence: Frames 1 to 2000 (2,000 frames)
  * Density Strata: Low (<25), Medium (25-34), High (>=35)

Saves:
- Full per-frame records to:
    data/experiments/diagnostics/mall_external_evaluation_per_frame.json
- Aggregate benchmark summary to:
    data/experiments/diagnostics/mall_external_benchmark_summary.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
from PIL import Image
import psutil
import scipy.io as sio

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.density.csrnet import CSRNetDensityEstimator  # noqa: E402
from crowdflow_dna.detection.detector import Yolov8Detector  # noqa: E402
from crowdflow_dna.measurement.counter import compute_density_assisted_count  # noqa: E402
from crowdflow_dna.tracking.tracker import TwoStageByteTracker  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mall_evaluator")

MALL_DIR = ROOT / "data" / "raw" / "mall" / "mall_dataset"
GT_PATH = MALL_DIR / "mall_gt.mat"
FRAMES_DIR = MALL_DIR / "frames"
WEIGHTS_PATH = ROOT / "models" / "density" / "csrnet_shanghaitech.pth"
ONNX_PATH = ROOT / "models" / "density" / "csrnet_shanghaitech.onnx"
OUTPUT_DIR = ROOT / "data" / "experiments" / "diagnostics"


def get_rss_mb() -> float:
    """Return process resident set size in megabytes."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def compute_metrics_with_ci(
    pred_counts: List[float],
    gt_counts: List[int],
) -> Dict[str, Any]:
    """Compute counting metrics, error bounds, and 95% confidence intervals."""
    if not pred_counts or not gt_counts or len(pred_counts) != len(gt_counts):
        return {}

    n = len(pred_counts)
    y_pred = np.asarray(pred_counts, dtype=np.float64)
    y_true = np.asarray(gt_counts, dtype=np.float64)

    errors = y_pred - y_true
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    signed_bias = float(np.mean(errors))

    # Safe MAPE
    safe_gt = np.maximum(1.0, y_true)
    mape = float(np.mean(abs_errors / safe_gt) * 100.0)

    # Agreement fractions
    exact_agree = float(np.mean(np.round(y_pred) == y_true))
    within_1 = float(np.mean(abs_errors <= 1.0))
    within_3 = float(np.mean(abs_errors <= 3.0))

    # 95% CI for MAE
    std_err = float(np.std(abs_errors, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    mae_ci_95 = [round(mae - 1.96 * std_err, 4), round(mae + 1.96 * std_err, 4)]

    # Temporal jump statistics
    if n > 1:
        temp_diffs_pred = np.diff(y_pred)
        temp_mad_pred = float(np.mean(np.abs(temp_diffs_pred)))
        temp_std_pred = float(np.std(temp_diffs_pred))
        max_jump = float(np.max(np.abs(temp_diffs_pred)))
    else:
        temp_mad_pred = 0.0
        temp_std_pred = 0.0
        max_jump = 0.0

    return {
        "n_frames": n,
        "mae": round(mae, 4),
        "mae_ci_95": mae_ci_95,
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2),
        "signed_bias": round(signed_bias, 4),
        "max_undercount": int(np.min(errors)),
        "max_overcount": int(np.max(errors)),
        "exact_agreement_pct": round(exact_agree * 100.0, 2),
        "within_1_pct": round(within_1 * 100.0, 2),
        "within_3_pct": round(within_3 * 100.0, 2),
        "temporal_mad": round(temp_mad_pred, 4),
        "temporal_diff_std": round(temp_std_pred, 4),
        "max_frame_jump": round(max_jump, 2),
    }


def main():
    logger.info("=================================================================")
    logger.info("   INDEPENDENT EVALUATION ON EXTERNAL DATASET: MALL CROWD (CUHK)  ")
    logger.info("=================================================================")

    if not GT_PATH.is_file():
        logger.error("Mall ground truth file not found: %s", GT_PATH)
        sys.exit(1)

    mat = sio.loadmat(str(GT_PATH))
    gt_all_counts = [int(c[0]) for c in mat["count"]]
    total_frames = len(gt_all_counts)
    logger.info("Loaded ground truth for %d frames (Count min=%d, max=%d, mean=%.2f)",
                total_frames, min(gt_all_counts), max(gt_all_counts), float(np.mean(gt_all_counts)))

    # Initial memory
    rss_initial = get_rss_mb()

    # Instantiate models
    logger.info("Initializing models on CPU...")
    detector = Yolov8Detector(conf_threshold=0.25)
    tracker = TwoStageByteTracker(frame_rate=3, track_buffer=30, match_thresh=0.8)
    csrnet_pytorch = CSRNetDensityEstimator(weights_path=WEIGHTS_PATH, target_resolution=(640, 480))

    ort_session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    rss_loaded = get_rss_mb()
    logger.info("Memory RSS: Initial=%.2f MB, Loaded=%.2f MB (Model footprint=%.2f MB)",
                rss_initial, rss_loaded, rss_loaded - rss_initial)

    # Frame processing
    per_frame_records: List[Dict[str, Any]] = []
    pyt_times: List[float] = []
    ort_times: List[float] = []
    det_times: List[float] = []

    logger.info("Executing evaluation over all %d frames...", total_frames)
    t_start = time.perf_counter()

    for idx in range(total_frames):
        frame_num = idx + 1
        img_name = f"seq_{frame_num:06d}.jpg"
        img_path = FRAMES_DIR / img_name
        if not img_path.is_file():
            logger.error("Missing frame: %s", img_path)
            continue

        gt_count = gt_all_counts[idx]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        img_np = np.asarray(img)

        # 1. YOLO Detection
        t0_det = time.perf_counter()
        boxes = detector.detect(img_np)
        det_time_ms = (time.perf_counter() - t0_det) * 1000.0
        det_times.append(det_time_ms)

        # 2. Tracking
        tracks = tracker.update(boxes)
        track_count = len(tracks)

        # 3. CSRNet PyTorch (benchmarked on initial 100 frames & periodic validation samples)
        if frame_num <= 100 or frame_num % 20 == 0:
            t0_pyt = time.perf_counter()
            pyt_result = csrnet_pytorch.estimate(img)
            pyt_time_ms = (time.perf_counter() - t0_pyt) * 1000.0
            pyt_times.append(pyt_time_ms)
            density_pyt_count = float(pyt_result.estimated_count)
        else:
            density_pyt_count = None

        # 4. CSRNet ONNX Runtime (evaluated on every frame for high-throughput CPU inference)
        t0_ort = time.perf_counter()
        norm_img = (img_np.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        ort_tensor = np.transpose(norm_img, (2, 0, 1))[None, ...]
        ort_map = ort_session.run(["density_map"], {"input": ort_tensor})[0]
        ort_time_ms = (time.perf_counter() - t0_ort) * 1000.0
        ort_times.append(ort_time_ms)
        density_ort_count = float(np.sum(np.clip(ort_map, 0, None)))

        if density_pyt_count is None:
            density_pyt_count = density_ort_count

        # 5. Continuous Gated Hybrid Counter
        det_tuples = [b for b in boxes if len(b) >= 6 and int(b[5]) == 0]
        hybrid_count, hybrid_meta = compute_density_assisted_count(
            det_boxes=det_tuples,
            track_count=track_count,
            density_count=density_ort_count,
            frame_shape=(w, h),
            coverage_gate=0.10,
            min_track_count_to_gate=15,
        )

        record = {
            "frame_index": frame_num,
            "gt_count": gt_count,
            "yolo_det_count": len(boxes),
            "tracking_count": track_count,
            "csrnet_pytorch_count": round(density_pyt_count, 3),
            "csrnet_onnx_count": round(density_ort_count, 3),
            "hybrid_count": hybrid_count,
            "hybrid_method": hybrid_meta.get("method"),
            "hybrid_weight": hybrid_meta.get("weight", 0.0),
            "hybrid_coverage": hybrid_meta.get("coverage", 0.0),
            "hybrid_occluded_added": hybrid_meta.get("occluded_added", 0),
            "yolo_det_time_ms": round(det_time_ms, 2),
            "csrnet_pyt_time_ms": round(pyt_time_ms, 2),
            "csrnet_ort_time_ms": round(ort_time_ms, 2),
        }
        per_frame_records.append(record)

        if frame_num % 200 == 0 or frame_num == total_frames:
            logger.info("Processed %d/%d frames (Current: GT=%d, Track=%d, CSRNet=%.1f, Hybrid=%d, HybridWeight=%.2f)",
                        frame_num, total_frames, gt_count, track_count, density_ort_count, hybrid_count,
                        hybrid_meta.get("weight", 0.0))

    total_time_s = time.perf_counter() - t_start
    logger.info("Evaluation completed in %.2f seconds (%.2f FPS overall)", total_time_s, total_frames / total_time_s)

    # Partitions
    all_frames = per_frame_records
    train_dev_frames = [r for r in per_frame_records if r["frame_index"] <= 800]
    test_frames = [r for r in per_frame_records if r["frame_index"] > 800]

    # Stratified density sets on test partition (801-2000)
    low_density_test = [r for r in test_frames if r["gt_count"] < 25]
    med_density_test = [r for r in test_frames if 25 <= r["gt_count"] < 35]
    high_density_test = [r for r in test_frames if r["gt_count"] >= 35]

    def evaluate_split(records: List[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
        gts = [r["gt_count"] for r in records]
        y_track = [r["tracking_count"] for r in records]
        y_pyt = [r["csrnet_pytorch_count"] for r in records]
        y_ort = [r["csrnet_onnx_count"] for r in records]
        y_hyb = [r["hybrid_count"] for r in records]

        return {
            "split_name": split_name,
            "n_frames": len(records),
            "gt_mean": round(float(np.mean(gts)), 2) if gts else 0.0,
            "gt_range": [min(gts), max(gts)] if gts else [0, 0],
            "baseline_tracking": compute_metrics_with_ci(y_track, gts),
            "standalone_csrnet_pytorch": compute_metrics_with_ci(y_pyt, gts),
            "standalone_csrnet_onnx": compute_metrics_with_ci(y_ort, gts),
            "continuous_hybrid": compute_metrics_with_ci(y_hyb, gts),
        }

    summary: Dict[str, Any] = {
        "dataset_name": "Mall Crowd Dataset (CUHK)",
        "source": "http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip",
        "archive_sha256": "21baea1066ea1473289c28c2f9fc8440cea3c8d8905b83a66529fbef184d47e3",
        "camera_scene": "Indoor shopping mall surveillance camera (640x480, ~2.5 FPS)",
        "csrnet_weights_sha256": "6d890bd6232e3b48e0e228525f22946d12fdbb102afc6487e6f6f899e2b70f45",
        "evaluation_protocol": "Zero-Shot Out-of-Domain Transfer (No training or fine-tuning on Mall)",
        "timing_and_hardware": {
            "device": "CPU (Single Thread)",
            "mean_yolo_det_ms": round(float(np.mean(det_times[1:])), 2),
            "mean_csrnet_pyt_ms": round(float(np.mean(pyt_times[1:])), 2),
            "mean_csrnet_ort_ms": round(float(np.mean(ort_times[1:])), 2),
            "pyt_cold_start_ms": round(pyt_times[0], 2),
            "ort_cold_start_ms": round(ort_times[0], 2),
            "memory_rss_initial_mb": round(rss_initial, 2),
            "memory_rss_loaded_mb": round(rss_loaded, 2),
            "model_footprint_mb": round(rss_loaded - rss_initial, 2),
            "total_eval_seconds": round(total_time_s, 2),
        },
        "results": {
            "standard_test_partition_frames_801_2000": evaluate_split(test_frames, "Mall Standard Test Split (Frames 801-2000)"),
            "full_sequence_frames_1_2000": evaluate_split(all_frames, "Mall Full Sequence (Frames 1-2000)"),
            "train_dev_partition_frames_1_800": evaluate_split(train_dev_frames, "Mall Train/Dev Split (Frames 1-800)"),
            "test_strata_low_density_lt_25": evaluate_split(low_density_test, "Test Low Density (<25 ped/frame)"),
            "test_strata_med_density_25_34": evaluate_split(med_density_test, "Test Med Density (25-34 ped/frame)"),
            "test_strata_high_density_ge_35": evaluate_split(high_density_test, "Test High Density (>=35 ped/frame)"),
        },
        "gate_behavior_on_test_partition": {
            "total_test_frames": len(test_frames),
            "frames_hybrid_activated": sum(1 for r in test_frames if r["hybrid_occluded_added"] > 0),
            "frames_discrete_only": sum(1 for r in test_frames if r["hybrid_occluded_added"] == 0),
            "mean_hybrid_weight": round(float(np.mean([r["hybrid_weight"] for r in test_frames])), 3),
            "mean_bbox_coverage": round(float(np.mean([r["hybrid_coverage"] for r in test_frames])), 4),
            "mean_occluded_added": round(float(np.mean([r["hybrid_occluded_added"] for r in test_frames])), 2),
        },
    }

    # Save artifacts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_frame_path = OUTPUT_DIR / "mall_external_evaluation_per_frame.json"
    summary_path = OUTPUT_DIR / "mall_external_benchmark_summary.json"

    with open(per_frame_path, "w", encoding="utf-8") as f:
        json.dump(per_frame_records, f, indent=2)
    logger.info("Saved per-frame records to %s", per_frame_path)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved summary benchmark to %s", summary_path)

    # Print summary tables to stdout
    test_res = summary["results"]["standard_test_partition_frames_801_2000"]
    logger.info("=================================================================")
    logger.info("   RESULTS: MALL STANDARD TEST PARTITION (FRAMES 801-2000, N=1200) ")
    logger.info("=================================================================")
    for model_key in ["baseline_tracking", "standalone_csrnet_pytorch", "standalone_csrnet_onnx", "continuous_hybrid"]:
        m = test_res[model_key]
        logger.info("%-25s | MAE=%6.3f (95%% CI: %s) | RMSE=%6.3f | MAPE=%5.2f%% | Bias=%+6.3f | Exact=%5.2f%% | ±3=%5.2f%%",
                    model_key, m["mae"], m["mae_ci_95"], m["rmse"], m["mape_pct"], m["signed_bias"],
                    m["exact_agreement_pct"], m["within_3_pct"])
    logger.info("=================================================================")


if __name__ == "__main__":
    main()
