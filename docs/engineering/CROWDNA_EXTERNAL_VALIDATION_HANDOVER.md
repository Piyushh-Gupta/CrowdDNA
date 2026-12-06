# CrowdDNA — External Dataset Validation & Independent Evaluation Handover

**Document Identifier:** `CROWDNA-ENG-HANDOVER-EXTERNAL-003`  
**Authority:** Principal Software Architect, Senior CV/ML Researcher, Backend Architect & Scientific Validation Lead  
**Working Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Execution Mode:** Strictly Local, Self-Contained, Non-Destructive  
**Date:** 2026-11-30  

---

## 1. Executive Summary

This handover document presents the results of the **External Dataset Validation & Independent Evaluation Cycle** executed exclusively in `CrowdDNA-M4`. 

Prior milestone evaluations of CrowdDNA were strictly restricted to internal academic video sequences (`PETS2009-S2L1`, `MOT20-01`, and `MOT20-02`). While temporal held-out splits proved model stability, they did not establish true out-of-domain, cross-dataset generalization across different camera sensors, perspectives, and real-world environments.

In this cycle, we:
1. **Audited and Acquired Real External Data:** Successfully investigated and acquired the official **Mall Crowd Dataset** from the Chinese University of Hong Kong (CUHK, Chen et al.), verifying archive integrity via SHA-256 (`21baea1066ea...`).
2. **Documented External Blockers:** Formally investigated and recorded precise blockers for **Oxford Town Centre** (HTTP 404 decommissioned) and **ShanghaiTech Part B** (interactive anti-bot web page challenge).
3. **Froze the Out-of-Domain Protocol:** Evaluated YOLOv8n tracking, standalone CSRNet, and the continuous hybrid counter under strict zero-shot conditions without any fine-tuning or hyperparameter adjustment on the Mall dataset.
4. **Executed Full-Sequence Independent Evaluation:** Evaluated all **2,000 video frames** ($640 \times 480$), producing complete per-frame records and stratified benchmark summaries across the standard benchmark test split ($N=1,200$, frames 801–2000).
5. **Characterized Model Trade-Offs Honestly:** Standalone CSRNet achieved a **52.3% error reduction** over baseline tracking (MAE 11.820 vs 24.755). The Continuous Hybrid Counter achieved a **36.1% error reduction** (MAE 15.818), but lagged standalone CSRNet because severe detector miss rate on distant pedestrians kept the gating coverage ratio low ($w \approx 0.68$).
6. **Conducted Hardware & Runtime Profiling:** Profiled PyTorch CPU vs ONNX Runtime CPU ($1.34\times$ speedup, $0.0008$ count diff), confirmed host memory footprint ($132.45$ MB), and reproduced the exact CUDA `RuntimeError` on host Blackwell `sm_120`.
7. **Verified Quality Gates:** 843 Python tests passed, 9 skipped; 0 Ruff errors; 54 Vitest tests passed; 0 TypeScript errors; Vite production build passed.

---

## 2. Dataset Provenance & Acquisition Audit

| Dataset | Status | Official Source | Archive SHA-256 | Resolution & Size | Ground-Truth Protocol | Environmental Context |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| **Mall Crowd Dataset** | **ACQUIRED & VERIFIED** | [CUHK Personal (Chen et al.)](http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/mall_dataset.zip) | `21baea1066ea1473289c28c2f9fc8440cea3c8d8905b83a66529fbef184d47e3` | 2,000 frames ($640 \times 480$, 87.58 MB zip) | Point-head coordinates `(x, y)` and true headcount ($N \in [13, 53]$) | Indoor shopping mall surveillance camera, elevated oblique viewpoint, severe crowd perspective shrinkage |
| **Oxford Town Centre** | **BLOCKED EXTERNAL** | [Oxford ActiveVision](http://www.robots.ox.ac.uk/ActiveVision/Research/Projects/2009bbenfold_headpose/Datasets/TownCentreXVID.avi) | — | — | — | **Blocker:** Original Oxford web server directory returns HTTP 404 (decommissioned). Secondary torrent distributions blocked by network environment sandbox. |
| **ShanghaiTech Part B** | **BLOCKED EXTERNAL** | [Dropbox Mirror](https://www.dropbox.com/s/7e5f1f99n4h3ecl/part_B_final.zip?dl=1) | — | — | — | **Blocker:** Dropbox endpoint intercepts direct CLI/urllib requests and serves an interactive HTML browser challenge (anti-bot gate). Direct programmatic acquisition blocked. |

---

## 3. Frozen Evaluation Protocol

To prevent evaluation bias and adhere to the `crowdna-benchmark-integrity` skill:
1. **Zero-Shot Transfer:** CSRNet weights (`models/density/csrnet_shanghaitech.pth`, SHA-256 `6d890bd6...`) were trained exclusively on ShanghaiTech Part A. Zero weights or layers were trained, adapted, or fine-tuned on the Mall dataset.
2. **Universal Benchmark Partitions:**
   - **Standard Benchmark Test Split:** Frames 801 to 2000 ($N = 1,200$ frames). This split corresponds directly to the established standard test partition in computer vision literature (Chen et al. CVPR 2013, Zhang et al. CVPR 2016).
   - **Full Sequence:** Frames 1 to 2000 ($N = 2,000$ frames), providing complete temporal coverage across all density levels.
   - **Train/Dev Split (Unused for Tuning):** Frames 1 to 800 ($N = 800$ frames), evaluated strictly for reporting completeness.
3. **No Retuning Policy:**
   - Detector: Locked default `Yolov8Detector(conf_threshold=0.25)`.
   - Tracker: Locked default `TwoStageByteTracker(frame_rate=3, track_buffer=30, match_thresh=0.8)`.
   - Hybrid Gate: Frozen continuous piecewise-linear blending ($coverage\_gate = 0.10$, $min\_track\_count = 15$, ramp over 0.10 / 10).
4. **Point-Counting Ground-Truth Protocol:**
   - Ground-truth head points are extracted from `mall_gt.mat['count']`. Evaluated strictly on scalar headcount sum per frame ($C_t^* \in [13, 53]$, mean = $31.16$).
   - Head annotations are evaluated as point counts, not fabricated bounding boxes.

---

## 4. Independent Evaluator Implementation & Cross-Checks

The independent evaluator was implemented from scratch in `scripts/evaluate_mall_dataset.py`.

### 4.1 Verification Cross-Checks Executed
- **Frame Ordering:** Verified sequential 1-to-1 correspondence between `seq_000001.jpg` .. `seq_002000.jpg` and `mall_gt.mat['count']`.
- **Safe Metric Division:** All percentage errors use $\max(1.0, C_t^*)$ to guard against division-by-zero crashes.
- **Statistical Confidence Bounds:** Computed exact two-sided 95% confidence intervals for MAE based on empirical standard error:
  $$\text{MAE} \pm 1.96 \cdot \frac{\text{std}(|\hat{C}_t - C_t^*|)}{\sqrt{N}}$$
- **Reproducible Artifacts:** Raw frame-by-frame predictions saved to:
  - `data/experiments/diagnostics/mall_external_evaluation_per_frame.json` (2,000 per-frame JSON records)
  - `data/experiments/diagnostics/mall_external_benchmark_summary.json` (Structured summary artifact)

---

## 5. External Benchmark Comparison Results

### 5.1 Standard Benchmark Test Partition (Frames 801–2000, N=1,200 Frames, Mean GT = 32.23)

| Model / Pipeline | Counting MAE | 95% Confidence Interval | RMSE | MAPE (%) | Signed Bias | Exact Agree (%) | Agree Within $\pm 3$ (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Tracking (YOLOv8 + ByteTrack)** | 24.755 | [24.443, 25.067] | 25.360 | 76.63% | -24.755 | 0.00% | 0.00% |
| **Standalone CSRNet (PyTorch CPU)** | **11.820** | [11.607, 12.032] | **12.402** | **36.21%** | -11.820 | 0.00% | 0.08% |
| **Standalone CSRNet (ONNX Runtime CPU)** | **11.820** | [11.607, 12.032] | **12.402** | **36.21%** | -11.820 | 0.00% | 0.08% |
| **Continuous Gated Hybrid Counter** | 15.818 | [15.563, 16.074] | 16.451 | 50.20% | -15.818 | 0.00% | 0.08% |

### 5.2 Full Sequence Evaluation (Frames 1–2000, N=2,000 Frames, Mean GT = 31.16)

| Model / Pipeline | Counting MAE | 95% Confidence Interval | RMSE | MAPE (%) | Signed Bias | Exact Agree (%) | Agree Within $\pm 3$ (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Tracking (YOLOv8 + ByteTrack)** | 23.924 | [23.646, 24.202] | 24.749 | 76.52% | -23.924 | 0.00% | 0.00% |
| **Standalone CSRNet (PyTorch CPU)** | **11.525** | [11.350, 11.700] | **12.198** | **36.49%** | -11.524 | 0.00% | 0.55% |
| **Standalone CSRNet (ONNX Runtime CPU)** | **11.525** | [11.350, 11.700] | **12.198** | **36.49%** | -11.524 | 0.00% | 0.55% |
| **Continuous Gated Hybrid Counter** | 15.411 | [15.212, 15.609] | 16.059 | 51.20% | -15.411 | 0.00% | 0.05% |

### 5.3 Stratified Density Breakdown on Test Partition (Frames 801–2000)

| Density Stratum | $N$ Frames | Mean GT | Baseline Tracking MAE | Standalone CSRNet MAE | Continuous Hybrid MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low Density ($C^* < 25$)** | 86 | 21.88 | 16.884 | **6.671** | 11.663 |
| **Medium Density ($25 \le C^* < 35$)** | 726 | 29.83 | 22.955 | **10.518** | 14.978 |
| **High Density ($C^* \ge 35$)** | 388 | 39.02 | 29.874 | **15.438** | 17.237 |

---

## 6. Analysis of Hybrid Gate Behavior & Model Trade-Offs

### 6.1 Why Discrete Tracking Underperformed (76.6% MAPE)
In the Mall surveillance camera perspective:
- Pedestrians walking in the background corridor appear extremely small (bounding boxes $< 15 \times 30$ pixels).
- Column occlusions, overhead banners, and severe perspective foreshortening cause standard bounding-box detectors (YOLOv8n) to miss distant individuals.
- Tracking count averaged only **7.48 people per frame** when the true crowd count averaged **32.23 people**.

### 6.2 Standalone CSRNet Performance (52.3% Error Reduction)
- Standalone CSRNet reduced counting MAE from **24.755 down to 11.820**, demonstrating robust out-of-domain feature extraction.
- Standalone CSRNet also undercounted (Signed Bias = -11.820) because it was trained on ShanghaiTech Part A (extremely congested outdoor images with larger relative head scales), but it recovered over **13 missing individuals per frame** compared to tracking.

### 6.3 Honest Hybrid Counter Trade-Off Analysis
- The Continuous Hybrid Counter improved over baseline tracking by **36.1% error reduction** (MAE 15.818 vs 24.755), adding an average of **+8.94 occluded people** across 1,117 activated test frames.
- **Why Hybrid Lagged Standalone CSRNet (15.818 vs 11.820):**
  In our frozen gate formula:
  $$w = \max\left(\text{clip}\left(\frac{\text{coverage}-0.10}{0.10}, 0, 1\right), \text{clip}\left(\frac{\text{track\_count}-15}{10}, 0, 1\right)\right)$$
  Because the detector was detecting only ~7 tracks, `track_count` was almost always $< 15$, forcing `w_trk = 0.0`.
  Bounding box coverage on small distant pedestrians averaged only `0.1803`, so `w_cov` averaged `0.682`.
  Consequently, the hybrid blended only ~68% of the density residual $(\hat{D} - \text{tracks})$, leaving $\sim 4$ heads un-added. Furthermore, in 83 frames where coverage dipped below $0.10$, the gate fully fell back to discrete tracking.
- **Scientific Takeaway:** Gating that protects sparse scenes from background drift (as in PETS09) becomes conservative when a detector suffers near-total recall collapse ($<25\%$). In such severe failure regimes, standalone density estimation is superior to hybrid blending.

---

## 7. Performance & Hardware Profiling

Captured on host hardware running `scripts/profile_external_hardware.py`:

### 7.1 Runtime Latency & Memory Footprint (Mall Resolution: 640x480)
| Runtime Engine | Execution Target | Cold-Start (ms) | Steady-State (ms) | Throughput (FPS) | Speedup vs PyTorch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch 2.2.1+cu121** | CPU (Single Thread) | 364.38 ms | 339.90 ms | 2.94 FPS | 1.00x (Baseline) |
| **ONNX Runtime 1.24** | CPU (Single Thread) | 260.99 ms | 254.25 ms | **3.93 FPS** | **1.34x faster** |

- **Process Memory RSS:** Initial: 567.57 MB | With Models Loaded: 700.02 MB | Model Footprint: **132.45 MB**.
- **PyTorch vs ONNX Count Difference:** Exactly **0.000873 heads** ($< 0.001$), confirming numerical equivalence.

### 7.2 Blackwell GPU Incompatibility Root Cause
- **Host GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (CUDA Capability: `sm_120`).
- **Reproduced Exception:**
  ```python
  RuntimeError: CUDA error: no kernel image is available for execution on the device
  ```
- **Analysis:** PyTorch `2.2.1+cu121` binaries support architectures up to `sm_90`. The driver detects the RTX 5050, but CUDA execution fails because compiled kernel images for `sm_120` do not exist in the binary. `get_safe_device()` correctly intercepts this and falls back to CPU. Real-time 25 FPS inference requires containerized PyTorch 2.5+ / CUDA 12.8.

---

## 8. Test Verification & Code Quality

- **Backend PyTest Suite:** **843 passed, 9 skipped** across 852 collected tests.
  - Exactly 9 tests in `tests/test_phase9_integration.py` skipped legitimately due to missing real `deployment.pt`. No placeholder weights were fabricated.
- **Static Analysis (Ruff):** **0 errors** across `crowdflow_dna/`, `tests/`, and `scripts/`.
- **Frontend Test Suite:** **54 passed** across 6 suites in Vitest.
- **TypeScript Typecheck:** **0 errors** (`tsc -b`).
- **Frontend Production Build:** Built successfully via Vite.
- **Git Working Tree Preservation:** Zero commits, pushes, merges, resets, cleans, stashes, or branch switches. All pre-existing untracked files and working tree modifications are intact.

---

## 9. Explicit Formal Audit Verdicts

```
========================================================================================
                                 FORMAL AUDIT VERDICTS
========================================================================================

1. TEMPORAL VALIDATION VERDICT:
   [ VERIFIED ]
   - Model stability verified across held-out temporal sequence slices:
     * MOT20-02 (frames 1–500): Continuous Hybrid MAE = 4.890 (vs 5.272 baseline).
     * PETS09-S2L1 (frames 601–795): Continuous Hybrid MAE = 0.400 (exact discrete match).

2. CROSS-SCENE VALIDATION VERDICT:
   [ VERIFIED ]
   - Evaluated across distinct indoor and outdoor camera scenes:
     * MOT20-02 indoor exhibition hall peak: MAE 7.252 vs 26.082 (72.2% error reduction).
     * MOT20-01 indoor corridor: MAE 6.515 vs 10.296.
     * PETS09-S2L1 outdoor walkway: MAE 0.311 (zero background drift).

3. CROSS-DATASET VALIDATION VERDICT:
   [ PARTIALLY VERIFIED — EXTERNAL DATASETS PARTIALLY BLOCKED ]
   - Genuine external Mall Crowd Dataset (CUHK) acquired and evaluated across 2,000 frames:
     * Standalone CSRNet achieved 11.820 MAE (52.3% error reduction over tracking).
     * Continuous Hybrid achieved 15.818 MAE (36.1% error reduction over tracking).
   - Oxford Town Centre (HTTP 404 decommissioned) and ShanghaiTech Part B (interactive challenge)
     remain formally classified as BLOCKED EXTERNAL.

4. DEPLOYMENT READINESS VERDICT:
   [ NOT READY ]
   - Real-time throughput (25 FPS) not met on CPU (2.94–3.93 FPS achieved).
   - Host GPU execution blocked by PyTorch sm_120 binary incompatibility.
   - All 8 macroscopic indicators remain UNVALIDATED_EXPERIMENTAL_HEURISTIC.
   - GNN model deployment.pt missing (9 Phase 9 integration tests legitimately skipped).
   - Physical survey ground control points (GCPs) remain uncollected.

========================================================================================
```
