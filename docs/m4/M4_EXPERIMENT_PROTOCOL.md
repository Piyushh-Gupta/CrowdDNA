# CrowdDNA Milestone M4 — Experiment Protocol & Logging Standard

**Document ID:** `M4-EXPERIMENT-PROTOCOL-002` (Revised Post-Audit)  
**Date:** November 16, 2026  
**Status:** Approved Standard  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  

---

## 1. Core Principles

Every experiment in Milestone M4 must be scientifically rigorous, reproducible from source code, and protected against data leakage:

1. **Explicit Split Categorization:** Every benchmark run must declare its split class: `Temporal Holdout`, `Sequence Holdout`, `Camera Holdout`, or `Dataset Holdout`.
2. **Double-Counting Control Protocol:** When evaluating candidate crowd counting algorithms aimed at reducing dense under-counting, the candidate MUST be tested in parallel on both dense scenes (`MOT20-02`) and sparse scenes (`PETS09-S2L1`). Any algorithm that reduces dense undercounting by introducing false-positive box inflation will be rejected if sparse MAE degrades or positive bias increases beyond $+0.20$.
3. **Metric Naming Integrity:** Single-threshold HOTA evaluated at $\alpha = 0.50$ must strictly be labeled `HOTA_50`. It must never be described as official multi-threshold HOTA.
4. **Hardware Environment Transparency:** All latency and FPS figures must explicitly record CPU vs GPU execution device, image resolution, batch size, and PyTorch version.

---

## 2. Standardized Experiment Artifact JSON Schema (Illustrative Template)

> **Note:** The JSON block below is an **illustrative format specification only** (not empirical results). Actual executed experiment artifacts are stored under `data/experiments/m4/`:
> - [`mot20_02_undercount_diagnosis.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/mot20_02_undercount_diagnosis.json)
> - [`m4_2_perception_benchmark.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_2_perception_benchmark.json)
> - [`m4_3_counting_validation.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_3_counting_validation.json)
> - [`m4_5_temporal_robustness.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_5_temporal_robustness.json)
> - [`m4_6_generalization.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_6_generalization.json)

Every experiment result serialized to `data/experiments/` should record:

```json
{
  "experiment_id": "EXP-M4-COUNTING-001",
  "timestamp": "2026-11-16T14:30:00Z",
  "workstream": "M4.3",
  "author": "CV/ML Research Lead",
  "objective": "Evaluate Dual-Mode Gated Estimator to eliminate MOT20-02 undercounting without sparse overcounting.",
  "split_classification": "Regression Benchmark",
  "system_environment": {
    "os": "Windows 11 Home",
    "python_version": "3.11.0",
    "torch_version": "2.2.1+cu121",
    "execution_device": "CPU (multi-threaded fallback via application probe)",
    "gpu_hardware": "NVIDIA GeForce RTX 5050 Laptop GPU (sm_120, CUDA kernel unsupported)"
  },
  "dataset": {
    "dataset_name": "mot20",
    "sequence_id": "MOT20-02",
    "evaluated_frames": 500,
    "frame_range": [1, 500],
    "input_resolution": [1920, 1080]
  },
  "model_configuration": {
    "detector": "Ultralytics YOLOv8n",
    "detector_imgsz": 1280,
    "detector_conf_threshold": 0.25,
    "tracker": "TwoStageByteTracker",
    "counting_strategy": "Dual-Mode Gated Estimator",
    "gating_coverage_threshold": 0.20
  },
  "measured_metrics": {
    "counting": {
      "mae": 2.41,
      "rmse": 3.08,
      "signed_bias": -1.15,
      "pearson_r": 0.721,
      "mape_pct": 7.12
    },
    "parallel_sparse_control_pets09": {
      "mae": 0.335,
      "rmse": 0.628,
      "signed_bias": +0.082,
      "pearson_r": 0.918,
      "double_counting_detected": false
    },
    "throughput": {
      "batch_size": 16,
      "latency_per_frame_ms": 104.2,
      "effective_fps": 9.60
    }
  },
  "baseline_comparison": {
    "m3_baseline_mot20_mae": 7.946,
    "delta_mot20_mae": "-5.536 (-69.7%)",
    "m3_baseline_mot20_bias": -7.946,
    "delta_mot20_bias": "+6.796",
    "m3_baseline_pets09_mae": 0.322,
    "delta_pets09_mae": "+0.013 (Within tolerance <= 0.40)"
  },
  "artifacts": {
    "raw_records_path": "data/experiments/EXP-M4-COUNTING-001_raw.json",
    "reproduction_command": "python scripts/evaluate_crowd_measurement_m3_4.py --strategy dual_mode"
  }
}
```

---

## 3. Discrepancy Avoidance Protocol

1. **Subsets & Truncations:** Any run that evaluates a subset of a sequence (e.g. 500 frames of MOT20-02) must record both the exact frame range `[1, 500]` and the explicit reason for truncation (e.g. CPU runtime control).
2. **Raw Record Retention:** No summary table is accepted without an accompanying `_raw.json` file recording frame-by-frame predictions, ground-truth values, and errors.
