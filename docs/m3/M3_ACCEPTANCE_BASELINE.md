# CrowdDNA Milestone M3 — Acceptance Baseline Specification

**Document ID:** `M3-ACCEPTANCE-BASELINE-001`  
**Date:** November 15, 2026  
**Status:** Frozen Acceptance Baseline  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  

---

## 1. Executive Purpose

This document establishes the official quantitative and engineering baseline for CrowdDNA at the conclusion of Milestone M3. 

Every value in this document is empirically measured, reproducible from checked-in code and raw JSON evaluation outputs, and verified by independent acceptance testing. All future improvements in Milestone M4 must be benchmarked directly against this baseline.

---

## 2. Counting Accuracy Baselines

Evaluated via [evaluate_crowd_measurement_m3_4.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/scripts/evaluate_crowd_measurement_m3_4.py). Raw per-frame predictions for all 1,295 frames are preserved in [crowd_measurement_m3_4.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/data/experiments/crowd_measurement_m3_4.json).

### 2.1 Sparse Scenario — PETS09-S2L1 (795 frames, 768x576 @ 7 FPS)
- **Mean Ground-Truth Count:** 5.85 pedestrians / frame (range: 0 to 10)
- **Detection-Based Counting:**
  - Mean Predicted Count: 6.64 pedestrians / frame
  - Mean Absolute Error (MAE): **0.887**
  - Root Mean Squared Error (RMSE): **1.297**
  - Signed Count Bias: **+0.794**
  - Mean Absolute Percentage Error (MAPE): **15.46%**
  - Pearson Correlation Coefficient ($r$): **0.8404**
- **Active Track-Based Counting:**
  - Mean Predicted Count: 5.92 pedestrians / frame
  - Mean Absolute Error (MAE): **0.322**
  - Root Mean Squared Error (RMSE): **0.616**
  - Signed Count Bias: **+0.073**
  - Mean Absolute Percentage Error (MAPE): **5.74%**
  - Pearson Correlation Coefficient ($r$): **0.9205**
- **Primary Finding:** On sparse scenes, temporal tracking filtering reduces false positive count noise, reducing MAE by 63.7% and boosting correlation from 0.8404 to 0.9205.

### 2.2 Dense Scenario — MOT20-02 Ingress (500 frames, 1920x1080 @ 25 FPS)
- **Mean Ground-Truth Count:** 33.92 pedestrians / frame (range: 24 to 45)
- **Detection-Based Counting:**
  - Mean Predicted Count: 31.31 pedestrians / frame
  - Mean Absolute Error (MAE): **3.162**
  - Root Mean Squared Error (RMSE): **3.919**
  - Signed Count Bias: **-2.610**
  - Mean Absolute Percentage Error (MAPE): **9.17%**
  - Pearson Correlation Coefficient ($r$): **0.5115**
- **Active Track-Based Counting:**
  - Mean Predicted Count: 25.97 pedestrians / frame
  - Mean Absolute Error (MAE): **7.946**
  - Root Mean Squared Error (RMSE): **8.617**
  - Signed Count Bias: **-7.946**
  - Mean Absolute Percentage Error (MAPE): **23.09%**
  - Pearson Correlation Coefficient ($r$): **0.3045**
- **Primary Finding & Mathematical Proof:** Under extreme density and occlusion, tracker association fails to maintain confirmed tracks ($N_{init}=3$). On 100% of the 500 frames, the tracker underestimated ground truth ($y_{pred} \le y_{true}$). Therefore, $\text{MAE} = -\text{Bias} = |-7.946| = 7.946$. In dense regimes, detection-based counting is more accurate than track-based counting (MAE 3.162 vs 7.946).

---

## 3. Perception & Tracking Baselines

Evaluated via [crowdflow_dna/evaluation/perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/perception.py) against official MOT challenge ground truth. Source: [benchmark_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/benchmark_results.json).

### 3.1 Pedestrian Detection (IoU threshold = 0.50)

| Metric | PETS09-S2L1 (795 frames) | MOT20-01 (429 frames) | MOT20-02 (500 frames) |
| :--- | :---: | :---: | :---: |
| **Ground-Truth Boxes** | 4,650 | 16,492 | 16,959 |
| **Predicted Boxes** | 4,528 | 4,553 | 6,063 |
| **True Positives (TP)** | 4,225 | 4,443 | 5,604 |
| **False Positives (FP)** | 303 | 33 | 201 |
| **False Negatives (FN)** | 425 | 12,049 | 11,355 |
| **Precision** | **0.9331** | **0.9926** | **0.9654** |
| **Recall** | **0.9086** | **0.2694** | **0.3304** |
| **F1 Score** | **0.9207** | **0.4238** | **0.4924** |
| **AP@0.50 (101-point)** | **0.8790** | **0.2670** | **0.3310** |

**Small-Object Limitation:** Detection precision remains consistently high ($>0.93$) across all scenes. However, recall drops from $90.9\%$ in PETS09 to $26.9\%$ and $33.0\%$ in MOT20 due to distant, low-resolution pedestrians ($<30\text{ px}$ height) missed by standard single-scale 640px/1280px detection.

### 3.2 Multi-Object Tracking

| Metric | PETS09-S2L1 | MOT20-01 | MOT20-02 |
| :--- | :---: | :---: | :---: |
| **CLEAR-MOT MOTA** | 0.7935 | 0.2432 | 0.2847 |
| **CLEAR-MOT MOTP** | 0.7603 | 0.7912 | 0.7881 |
| **IDF1 (Identity F1)** | 0.3271 | 0.2317 | 0.2536 |
| **ID Switches (IDSW)** | 232 | 418 | 455 |
| **Fragmentations (Frag)** | 116 | 406 | 455 |
| **Mostly Tracked (MT $\ge 80\%$)** | 16 (84.2%) | 8 (10.8%) | 10 (14.1%) |
| **Partially Tracked (PT)** | 3 (15.8%) | 19 (25.7%) | 24 (33.8%) |
| **Mostly Lost (ML $< 20\%$)** | 0 (0.0%) | 47 (63.5%) | 37 (52.1%) |
| **Track Purity** | 0.8544 | 0.9340 | 0.8614 |
| **DetA (Detection Accuracy)** | 0.8530 | 0.2713 | 0.3270 |
| **AssA (Association Accuracy)** | 0.2149 | 0.2955 | 0.2560 |
| **HOTA_50 ($\alpha=0.50$)** | **0.4282** | **0.2831** | **0.2893** |

> [!NOTE]
> **Definition Distinction:** `HOTA_50` is single-threshold Higher Order Tracking Accuracy evaluated strictly at spatial localization threshold $\alpha = 0.50$ ($\sqrt{\text{DetA}_{50} \cdot \text{AssA}_{50}}$). The official TrackEval standard integrates across 19 thresholds $\alpha \in [0.05, 0.95]$.

---

## 4. Hardware Profile & Runtime Throughput Baselines

Evaluated on: Windows 11 Home, Python 3.11.0, PyTorch 2.2.1+cu121, NVIDIA GeForce RTX 5050 Laptop GPU (`sm_120`).

Because PyTorch 2.2.1 lacks precompiled CUDA kernels for Compute Capability 12.0 (`sm_120`), execution cleanly and reliably falls back to host multi-threaded CPU processing.

| Workload / Configuration | Input Resolution | Hardware Device | Latency / Frame | Effective Throughput | Real-Time Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ultralytics YOLOv8n (Default)** | 640px (768x576) | Host CPU | **50.14 ms** | **19.94 FPS** | **Real-Time** ($>7\text{ FPS}$) |
| **Ultralytics YOLOv8n (Batched $B=16$)**| 1280px (1920x1080) | Host CPU | **92–120 ms** | **8.3–10.9 FPS** | Near Real-Time |
| **Ultralytics YOLOv8n (Unbatched $B=1$)** | 1280px (1920x1080) | Host CPU | **185–240 ms** | **4.2–5.4 FPS** | Offline / Delayed |
| **TwoStageByteTracker Association** | — | Host CPU | **0.19–0.48 ms** | **>2,000 FPS** | Real-Time |

---

## 5. Software Quality, Test Coverage & Linting Baselines

- **Backend Pytest Suite:**
  - Collected Items: 807 tests
  - Passed: **798 tests**
  - Failed: **0 tests**
  - Skipped: **9 tests** (All in [test_phase9_integration.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_phase9_integration.py) due to optional deployment model fixture requiring `CROWDDNA_MODEL_PATH`)
  - Execution Time: 27.96 seconds
- **Frontend Vitest Suite:**
  - Passed: **54 tests** across 3 suites (`dashboard.test.tsx`, `m3_calibration.test.tsx`, `m3_indicators.test.tsx`)
  - Failed: **0 tests**
  - Production Vite Build: Succeeded in **134 ms**
- **Static Analysis & Formatting:**
  - `ruff check .`: **0 errors, 0 warnings**

---

## 6. Official Baseline Source Files

All baseline values above are derived directly from the following immutable files:
- [benchmark_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/benchmark_results.json)
- [crowd_measurement_m3_4.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/data/experiments/crowd_measurement_m3_4.json)
- [M3_FINAL_INDEPENDENT_ACCEPTANCE_AUDIT.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FINAL_INDEPENDENT_ACCEPTANCE_AUDIT.md)
- [M3_CLOSURE_AND_FREEZE.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_CLOSURE_AND_FREEZE.md)
