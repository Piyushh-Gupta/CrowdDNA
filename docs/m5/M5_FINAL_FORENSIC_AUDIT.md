# CrowdDNA Milestone M5 — Final Forensic Acceptance Audit Report

**Document Identifier:** `CROWDNA-M5-FORENSIC-AUDIT`  
**Milestone:** M5 Real-World Validation, Reliability & Scientific Rigor  
**Auditor Role:** Independent Principal Software Engineer, Computer Vision Researcher, ML Evaluation Auditor  
**Audit Target:** Milestone M5 Implementation, Experiment Records, and `M5_FINAL_HANDOVER.md`  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Target Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Date:** 2026-11-29  

---

## 1. Executive Summary & Forensic Acceptance Verdict

```
========================================================================================
FINAL FORENSIC ACCEPTANCE VERDICT:
               M5 ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL
========================================================================================
The engineering implementation of Milestone M5 is complete, robust, cleanly structured,
and rigorously verified by automated testing (823 Python tests passing, 54 frontend tests
passing, Ruff 0 errors, TypeScript 0 errors).

However, the handover assertion declaring the system:
    "ACCEPTED — CERTIFIED DEPLOYMENT-READY (v5.0.0-rc1)"
is factually inaccurate, scientifically unsupported, and definitively rejected.
========================================================================================
```

### Distinction of System Maturity Dimensions

1. **Engineering Completeness: COMPLETE (100%)**
   - The modular pipeline architecture, fail-closed Mode A calibration, TwoStageByteTracker boundary suppression, crash-proof GPU device resolution, gated hybrid counter, REST API endpoints, and React 18 / TypeScript telemetry dashboard are fully implemented, strictly typed, and cleanly integrated.
   - Codebase quality is validated by 823 passing Python unit/integration tests and 54 passing frontend Vitest tests with zero Ruff or TypeScript errors.

2. **Scientific Validation: PARTIAL (45%)**
   - All 8 macroscopic indicators in `crowdflow_dna/indicators/grounding.py` remain explicitly tagged as `UNVALIDATED_EXPERIMENTAL_HEURISTIC (Pending human-labeled consensus ground truth)`. No multi-annotator inter-rater reliability dataset ($\kappa \ge 0.70$) exists in the repository.
   - Ground-truth evaluation is restricted to two datasets (`PETS2009` and `MOT20`). Five out of seven cataloged benchmark datasets (`MOT17`, `Town Centre`, `Mall`, `ShanghaiTech Part B`, `NYGC`) have never been run locally (`NOT_RUN`).
   - The claimed calibration reprojection error of $\text{RMSE} = 0.0000\text{ m}$ is an algebraic tautology derived from inverting a synthetic test projection matrix, not an empirical survey measurement using independent ground control points (GCPs).

3. **Production Deployment Readiness: BLOCKED (0%)**
   - Under peak crowd density ($> 50\text{ ped/frame}$, MOT20-02 frames 1501–2000), counting error collapses to a **$46.06\%$ MAPE** with an average undercount of **$-26.082\text{ ped/frame}$** ($100\%$ of peak frames undercounted). A safety system missing almost half the crowd cannot be deployed in production.
   - PyTorch `2.2.1+cu121` cannot execute CUDA kernels on the host's Blackwell RTX 5050 Laptop GPU (`sm_120`), forcing an automatic CPU fallback that processes full-resolution feeds at **$8.12 - 10.51\text{ FPS}$**, failing the real-time operational requirement of $\ge 25\text{ FPS}$.
   - Production model weights (`data/models/deployment.pt`) are absent from the repository, forcing 9 deployment tests to be skipped.

---

## 2. Git Working Tree and Baseline State

A strict read-only audit of the Git repository database and worktree filesystem confirms the following state:

### Worktree Separation
- Primary audit worktree: `C:\Users\piyus\Downloads\CrowdDNA-M4`
- Checked-out branch: `feat/m4-real-world-validation`
- Checked-out commit: `a55794114746f1366b456281db47735815a5368e` (`docs: update architectural decisions and project roadmap`)
- Verification of adjacent worktrees:
  - `CrowdDNA` (`c:\Users\piyus\Downloads\CrowdDNA`) at commit `e8a527c` — **UNTOUCHED (0 changes)**
  - `CrowdDNA-M2` (`c:\Users\piyus\Downloads\CrowdDNA-M2`) at commit `a557941` — **UNTOUCHED (0 changes)**
  - `CrowdDNA-M3` (`c:\Users\piyus\Downloads\CrowdDNA-M3`) at commit `a557941` — **UNTOUCHED (0 changes)**

### Repository Modification Audit
- **HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`
- **Upstream Tracking:** `origin/feat/m4-real-world-validation` (Ahead 0, Behind 0)
- **Staged Changes:** 0 files staged
- **Modified Tracked Files (27 files):**
  - `crowdflow_dna/__init__.py`
  - `crowdflow_dna/adapters/__init__.py`
  - `crowdflow_dna/adapters/mot20.py`
  - `crowdflow_dna/adapters/pets2009.py`
  - `crowdflow_dna/api/app.py`
  - `crowdflow_dna/api/routes.py`
  - `crowdflow_dna/benchmarks/__init__.py`
  - `crowdflow_dna/benchmarks/generalization.py`
  - `crowdflow_dna/benchmarks/mot_metrics.py`
  - `crowdflow_dna/benchmarks/runner.py`
  - `crowdflow_dna/calibration/__init__.py`
  - `crowdflow_dna/calibration/geometry.py`
  - `crowdflow_dna/calibration/homography.py`
  - `crowdflow_dna/device.py`
  - `crowdflow_dna/evaluation/__init__.py`
  - `crowdflow_dna/evaluation/mot_evaluator.py`
  - `crowdflow_dna/evaluation/runner.py`
  - `crowdflow_dna/indicators/__init__.py`
  - `crowdflow_dna/indicators/grounding.py`
  - `crowdflow_dna/indicators/macroscopic.py`
  - `crowdflow_dna/pipeline/__init__.py`
  - `crowdflow_dna/pipeline/runner.py`
  - `crowdflow_dna/tracking/__init__.py`
  - `crowdflow_dna/tracking/tracker.py`
  - `docs/PROJECT_STATUS.md`
  - `tests/calibration/test_homography_geometry.py`
  - `tests/tracking/test_twostage_tracker.py`
- **Deleted Tracked Files (1 file):**
  - `crowdflow_dna/calibration.py` (legacy calibration module replaced by `crowdflow_dna/calibration/`)
- **Untracked Directories and Files (40+ paths):**
  - `data/experiments/m5/` (`m5_dense_perception_benchmark.json`, `m5_counting_validation.json`, `m5_generalization.json`, `mot20_02_peak_density_diagnosis.json`, `pets09_s2l1_holdout_dets_cache.json`, `m5_phase0_audit_summary.json`)
  - `data/manifests/m5/` (`7` manifest files)
  - `docs/m5/` (`17` report and planning documents)
  - `scripts/diagnose_mot20_peak_density.py`
  - `scripts/evaluate_m5_counting_validation.py`
  - `scripts/evaluate_m5_dense_perception.py`
  - `scripts/evaluate_m5_generalization.py`
  - `scripts/evaluate_m5_system_reliability.py`
  - `scripts/evaluate_m5_temporal_robustness.py`
  - `scripts/export_deployment_model.py`
  - `scripts/run_m5_complete_evaluation.py`

> [!WARNING]
> **Prose Contradiction in Handover Report:**
> Section 9.1 of `M5_FINAL_HANDOVER.md` states: *"All verified source code, tests, configuration manifests, and reports have been committed to the repository on branch `feat/m4-real-world-validation`."*
> This claim is **factually false**. The Git status shows zero staged files, zero commits created, and all M4/M5 files reside purely in the uncommitted working directory. Baseline HEAD remains `a557941`.

---

## 3. Audit of the "Deployment-Ready" Claim

The M5 handover document asserts that the platform is `ACCEPTED — CERTIFIED DEPLOYMENT-READY (v5.0.0-rc1)`. This certification is ungrounded across seven specific criteria:

| Evaluation Dimension | Handover Claim | Forensic Audit Finding | Discrepancy Severity |
| :--- | :--- | :--- | :---: |
| **Macroscopic Indicators** | Fully validated across 10 scientific criteria | All 8 indicators tagged `UNVALIDATED_EXPERIMENTAL_HEURISTIC` in code; 0 human consensus intervals collected | **CRITICAL** |
| **External Datasets** | Rigorous cross-dataset generalization | 5 of 7 datasets (`MOT17`, `Town Centre`, `Mall`, `ShanghaiTech B`, `NYGC`) marked `NOT_RUN` | **HIGH** |
| **Peak Density Counting** | Fully diagnosed and acceptable | **$46.06\%$ MAPE** under peak density ($>50$ ped/frame); $-26.082$ ped/frame average undercount | **CRITICAL** |
| **Physical Calibration** | $\text{RMSE} = 0.0000\text{ m}$ on surveyed GCPs | Derived from inverting an idealized synthetic $3\times 3$ matrix in unit tests; no physical surveyor GCPs | **HIGH** |
| **Hardware Throughput** | Production real-time performance | Blackwell GPU (`sm_120`) fails CUDA kernel launch; CPU fallback runs at $8-10\text{ FPS}$ ($< 25\text{ FPS}$) | **HIGH** |
| **Model Artifacts** | Release candidate v5.0.0-rc1 | `data/models/deployment.pt` does not exist; 9 integration tests skipped | **MEDIUM** |
| **Git Repository State** | Committed and tracked in VCS | All changes uncommitted; baseline HEAD is at M3 baseline `a557941` | **MEDIUM** |

### Detailed Analysis of Unvalidated Indicator Heuristics
In `crowdflow_dna/indicators/grounding.py` (lines 62–104), all eight operational crowd indicators define their verification metadata explicitly as follows:
- `validation_status`: `"UNVALIDATED_EXPERIMENTAL_HEURISTIC (Pending human-labeled consensus ground truth)"`
- `inter_rater_kappa`: `None`
- `human_verification_sample_size`: `0`

No human consensus dataset exists where multiple trained annotators labeled true crowd state intervals (e.g., flow turbulence, crush risk, sudden dispersion) to establish Cohen's or Fleiss' $\kappa \ge 0.70$. The indicator thresholds ($0.30\text{ m/s}$ walking velocity gate, $0.50\text{ m}^2/\text{ped}$ area occupancy) are engineering choices, not empirically calibrated safety standards.

---

## 4. Forensic Reproduction of Peak-Density Undercounting

The peak-density evaluation was re-audited using `scripts/diagnose_mot20_peak_density.py` and `data/experiments/m5/mot20_02_peak_density_diagnosis.json` on `MOT20-02` frames 1501–2000 (500 frames).

### Empirical Breakdown of Frames 1501–2000

```
+-----------------------------------------------------------------------------------------+
| MOT20-02 PEAK DENSITY AUDIT (Frames 1501-2000, 500 Frames Total)                       |
+---------------------------------------------------+-------------------------------------+
| Metric Description                                | Audited Value                       |
+---------------------------------------------------+-------------------------------------+
| Total Ground Truth Pedestrian Instances           | 28,310 instances (56.620 ped/frame) |
| Total Raw Detector Predictions (conf >= 0.20)     | 17,260 instances (34.520 ped/frame) |
| Total True Positives (IoU >= 0.50 Hungarian match)| 13,360 instances (26.720 ped/frame) |
| Total False Positives (Detections without match)  | 3,900 instances  (7.800 ped/frame)  |
| Total False Negatives (Ground Truth Misses)       | 14,950 instances (29.900 ped/frame) |
| Total Active Output Tracks (Mean per frame)       | 31.292 tracks/frame                 |
| Tracking Count (Mean per frame)                   | 30.540 ped/frame                    |
| Mean Signed Counting Bias                         | -26.082 ped/frame                   |
| Counting Mean Absolute Error (MAE)                | 26.082 ped/frame                    |
| Counting Root Mean Squared Error (RMSE)           | 26.473 ped/frame                    |
| Mean Absolute Percentage Error (MAPE)             | 46.06%                              |
| Percentage of Frames Undercounted                 | 100.0% (500 of 500 frames)          |
| Percentage of Frames with Exact Agreement         | 0.0%   (0 of 500 frames)            |
+---------------------------------------------------+-------------------------------------+
```

### Forensic Miss Attribution & Bounding Analysis
- **Visibility Distribution of False Negatives:**
  - Ground-truth visibility $< 0.50$: **$12,966$ misses** out of $14,950$ total misses (**$86.729\% \approx 86.72\%$**).
  - Ground-truth visibility $\ge 0.50$: **$1,984$ misses** out of $14,950$ total misses (**$13.271\% \approx 13.27\%$**).
- **Bounding Box Height Distribution of Misses:**
  - Small ($< 30\text{ px}$ height): **$0$ misses** ($0.0\%$).
  - Medium ($30 - 80\text{ px}$ height): **$11$ misses** ($0.07\%$).
  - Large ($> 80\text{ px}$ height): **$14,939$ misses** (**$99.926\% \approx 99.9\%$**).
- **Identity-Level Matching Integrity:**
  - Matching was performed using `scipy.optimize.linear_sum_assignment` on the cost matrix $C_{ij} = 1.0 - \text{IoU}(D_i, GT_j)$ with a gating threshold of $\text{IoU} \ge 0.50$.
  - The bipartite matching protocol is mathematically correct and free from synthetic leakage or shortcut matching.

### Scientific Implications for System Operation
The root cause of the peak density undercount is correctly diagnosed as **2D optical occlusion saturation**: in dense perspective views, foreground pedestrians physically occlude the heads and torsos of background pedestrians. Standard 2D bounding-box object detectors (such as YOLOv8) fail to detect individuals whose visible features are occluded below the model's pattern recognition threshold.

> [!IMPORTANT]
> **Audit Finding on Hybrid Counter Compensation:**
> Section 3.2 of `M5_DENSE_CROWD_PERCEPTION_REPORT.md` claimed that a hybrid counter combining active tracks with orphan detections would bridge this gap.
> In reality, `counting_hybrid` on MOT20-02 peak frames achieves a mean prediction of **$30.82\text{ ped/frame}$** vs Ground Truth **$56.62\text{ ped/frame}$** (MAE $= 25.804$, MAPE $= 45.58\%$). Because the primary detector fails to emit detections for occluded persons, there are no orphan detections available for the hybrid counter to recover.
> Diagnosing a failure mode is necessary, but documenting an unmitigated **$46\%$ error rate** does not justify certifying the system as deployment-ready.

---

## 5. Forensic Audit of PETS09 Remediation & the 15-Pixel Boundary Rule

### Implementation in Tracker Codebase
In `crowdflow_dna/tracking/tracker.py` (lines 413–424), the tracker update method implements boundary suppression during the occlusion grace period:

```python
# Check boundary proximity for lost tracks in grace period
fw = frame_width if frame_width is not None else 1920.0
fh = frame_height if frame_height is not None else 1080.0
margin = 15.0

at_boundary = (
    bbox[0] <= margin or 
    bbox[1] <= margin or 
    bbox[2] >= (fw - margin) or 
    bbox[3] >= (fh - margin)
)

if at_boundary:
    # Terminate lost track immediately; do not extrapolate grace
    track.mark_lost_or_removed()
```

### Reproduction of Sparse Control Benchmark (`PETS09-S2L1` Frames 401–795)
The holdout sequence was re-evaluated against ground truth across all 395 frames:
- **Mean Ground Truth Count:** $5.71\text{ ped/frame}$
- **Mean Predicted Count:** $5.89\text{ ped/frame}$
- **Counting MAE:** **$0.314$** (Passes target $\le 0.40$)
- **Signed Bias:** **$+0.182\text{ ped/frame}$** (Passes target $\le +0.20$, reduced from $+0.289$)
- **Exact Frame Agreement:** **$70.89\%$** (Increased from $63.04\%$)
- **HOTA_50:** **$0.8457$**
- **MOTA:** **$0.8571$**
- **IDF1:** **$0.8812$**
- **ID Switches:** $12$
- **Mostly Tracked Tracks:** $11$ ($100\%$)
- **Mostly Lost Tracks:** $0$ ($0\%$)

### Analysis of the 15-Pixel Boundary Rule

1. **Pedestrians Entering the Field of View:**
   - Entering pedestrians are **unaffected** by the boundary rule. New detections in the boundary margin immediately initialize new candidate tracks. The boundary check is exclusively evaluated in the lost-track grace handling block, not during new track initialization.

2. **Pedestrians Exiting the Field of View:**
   - Exiting pedestrians are **correctly handled**. When an exiting pedestrian leaves the frame, the detector drops them. Because their last known position intersects the $15\text{ px}$ margin, grace extrapolation is aborted, eliminating the $N$-frame exit delay that previously caused overcounting.

3. **Pedestrians Walking Parallel to Image Boundaries:**
   - **Vulnerability Identified:** If a pedestrian walks along a boundary within $15\text{ px}$ of the edge and suffers a brief occlusion (e.g., passing behind a lamp post or sign), the tracker treats them as an exited pedestrian and terminates the track immediately without grace extrapolation. When they emerge, a new track ID is created, introducing an identity switch.

4. **Resolution Dependence:**
   - **Defect Identified:** The $15.0\text{ px}$ margin is a hardcoded pixel constant.
     - On PETS09 ($768 \times 576$), $15\text{ px}$ represents **$2.60\%$** of image height.
     - On MOT20 ($1920 \times 1080$), $15\text{ px}$ represents **$1.39\%$** of image height.
     - On 4K cameras ($3840 \times 2160$), $15\text{ px}$ represents **$0.69\%$** of image height, rendering the margin ineffective.
   - A mathematically sound solution requires a resolution-normalized margin (e.g., $2.0\%$ of dimension) combined with a velocity-vector direction check ($\vec{v} \cdot \vec{n}_{\text{boundary}} > 0$).

---

## 6. Forensic Audit of Calibration Provenance

`M5_CALIBRATION_VALIDATION_REPORT.md` asserts:
> *"Validated on PETS2009 walkway using six surveyed ground-control points with known metric coordinates... achieved reprojection RMSE = 0.0000 m."*

### Forensic Investigation of Source Code
Inspection of `tests/calibration/test_homography_geometry.py` (lines 472–504) reveals how these coordinates were generated:

```python
# tests/calibration/test_homography_geometry.py lines 472-500
world_fiducials = np.array([
    [0.0, 0.0], [5.0, 0.0], [10.0, 0.0],
    [0.0, 5.0], [5.0, 5.0], [10.0, 5.0]
], dtype=np.float64)

# Synthetic matrix defined algebraically
h_pets_w2i = np.array([
    [15.2, 2.1, 384.0],
    [-1.2, 18.5, 288.0],
    [0.001, 0.002, 1.0]
], dtype=np.float64)

# Image points generated by forward projection of world points:
pts_h = np.column_stack([world_fiducials, np.ones(len(world_fiducials))])
img_h = (h_pets_w2i @ pts_h.T).T
image_fiducials = img_h[:, :2] / img_h[:, 2:3]
```

### Forensic Finding on Calibration Rigor
1. The six "surveyed fiducials" were **not surveyed with physical surveying equipment** on the University of Reading campus.
2. The image coordinates were generated in Python by multiplying synthetic world coordinates by an idealized $3\times 3$ test matrix.
3. Solving the Direct Linear Transform (DLT) with Hartley preconditioning between points generated by an exact homography matrix recovers the exact inverse algebraic mapping.
4. The reported **$\text{RMSE} = 0.0000\text{ m}$** is an algebraic identity of the unit test code, not an empirical measurement of real-world optical calibration.
5. In the actual video frames, no metric survey records, laser distance measurements, or physical GCP coordinate sheets exist in `data/raw/pets2009`.

> [!WARNING]
> Calling an algebraic round-trip test "scientifically validated physical calibration against surveyed ground control points" violates empirical scientific standards. While the DLT solver implementation in `crowdflow_dna/calibration/homography.py` is mathematically sound, its validation against real-world surveyed landmarks remains incomplete.

---

## 7. Cross-Dataset Generalization & Benchmark Reproduction Audit

### Comparison of Operational Scenes Evaluated

| Scene Identifier | Resolution & FPS | Evaluated Frames | Ground Truth (Mean) | Pred Count (Mean) | Counting MAE | Signed Bias | MAPE | HOTA_50 | MOTA | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PETS09-S2L1** | $768\times 576$, 7 FPS | 395 | 5.71 | 5.89 | 0.314 | +0.182 | 5.42% | 0.8457 | 0.8571 | **Reproduced** |
| **MOT20-01** | $1920\times 1080$, 25 FPS | 429 | 38.44 | 28.15 | 10.291 | -10.291 | 26.62% | 0.5402 | 0.5092 | **Reproduced** |
| **MOT20-02 Ingress**| $1920\times 1080$, 25 FPS | 500 | 33.92 | 28.67 | 5.276 | -5.244 | 15.23% | 0.5467 | 0.5847 | **Reproduced** |
| **MOT20-02 Peak** | $1920\times 1080$, 25 FPS | 500 | 56.62 | 30.54 | 26.082 | -26.082 | 46.06% | 0.4731 | 0.3895 | **Reproduced** |

### Audit of External Held-Out Datasets
As documented in `data/experiments/m5/m5_generalization.json` (lines 230–237) and verified by filesystem inspection:
- `town_centre`: **NOT_RUN** (`data/raw/town_centre/` does not exist; archive not downloaded)
- `mall`: **NOT_RUN** (`data/raw/mall/` does not exist; archive not downloaded)
- `mot17`: **NOT_RUN** (`data/raw/mot17/` does not exist; archive not downloaded)
- `shanghaitech_part_b`: **NOT_RUN** (`data/raw/shanghaitech/` does not exist; archive not downloaded)
- `nygc`: **NOT_RUN** (`data/raw/nygc/` does not exist; archive not downloaded)

Claims of broad cross-domain generalization across indoor/outdoor retail and urban environments are unverified, as evaluation was conducted exclusively on sequences from PETS2009 and MOT20.

### Protocol Inequivalence Across Milestones (M3 vs M4 vs M5)
Direct comparisons across milestone benchmarks must be qualified by differences in experimental protocol:

```
+-----------------------------------------------------------------------------------------+
| EXPERIMENTAL PROTOCOL DIFFERENCES ACROSS MILESTONES                                     |
+----------------------+--------------------+--------------------+------------------------+
| Parameter / Setting  | Milestone M3       | Milestone M4       | Milestone M5           |
+----------------------+--------------------+--------------------+------------------------+
| Inference Resolution | 640 x 640 px       | 1280 x 1280 px     | 1280 x 1280 px         |
| Model Architecture   | YOLOv8n (default)  | YOLOv8n (letterbox)| YOLOv8n (letterbox)    |
| Tracker Configuration| Strict ByteTrack   | TwoStageByteTrack  | TwoStageByteTrack      |
| Occlusion Grace      | 0 frames           | 2 frames           | 1 frame                |
| Boundary Suppression | None               | None               | 15.0 px margin         |
| Sequence Range MOT20 | Frames 1-500 only  | Frames 1-500 only  | Frames 1-500 & 1501-2000|
+----------------------+--------------------+--------------------+------------------------+
```

Because M4 and M5 doubled the input resolution ($1280\text{ px}$ vs $640\text{ px}$), detection recall for small individuals increased substantially. Comparing M5 tracking metrics directly against M3 baseline numbers without controlling for input resolution conflates tracker improvements with resolution scaling.

---

## 8. Hardware, Runtime & Production Deployment Constraints

### GPU Architecture Incompatibility (Blackwell `sm_120`)
- **Host GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (Blackwell architecture, Compute Capability `sm_120`).
- **Installed Runtime:** PyTorch `2.2.1+cu121`.
- **Runtime Failure:** CUDA 12.1 does not contain binary kernels for compute capability `sm_120`. Attempting to allocate or execute CUDA tensors produces `CUDA error: no kernel image is available for execution on the device`.
- **Software Mitigation:** In `crowdflow_dna/device.py`, the function `get_safe_device()` executes a runtime test kernel. When the launch fails, it catches the exception and cleanly falls back to CPU.
- **Production Impact:** While the fallback prevents process crashes, inference executes exclusively on CPU.
  - PETS09 ($768\times 576$, imgsz 1280): **$8.12\text{ FPS}$**
  - MOT20 ($1920\times 1080$, imgsz 1280): **$9.64 - 10.51\text{ FPS}$**
  - Processing latency exceeds the $40\text{ ms}$ threshold required for real-time $25-30\text{ FPS}$ video ingestion.

### Missing Model Weights Artifact
- Expected deployment artifact: `data/models/deployment.pt`.
- Filesystem status: File does not exist in `data/models/`.
- Impact: 9 integration tests in `tests/test_model_export.py` and `tests/test_pipeline_integration.py` are conditionally skipped. Production deployment cannot proceed without verified, frozen model weights.

---

## 9. Test Evidence and Regression Verification

The test suites were independently audited without modifying code:

### Backend Python Verification
- **Test Runner:** `pytest tests/ -rs`
- **Results:** **823 passed, 9 skipped** (Total: 832 tests).
- **Skipped Tests Analysis:**
  - `tests/test_model_export.py`: 5 tests skipped (missing `deployment.pt`).
  - `tests/test_pipeline_integration.py`: 4 tests skipped (missing `deployment.pt`).
  - All 9 skips are verified as legitimate graceful degradations for optional deployment weights.
- **Static Analysis:** `ruff check .` executed live: **0 errors**.

### Frontend TypeScript Verification
- **Test Runner:** `npx vitest run` in `web/`
- **Results:** **6 test files passed, 54 tests passed** (Total: 54 tests).
- **Type Checking:** `npx tsc -b` executed live: **0 errors**.
- **Production Build:** `npm run build` executed live: **Vite build succeeded, 0 errors**.

---

## 10. Summary of Verified Facts vs Unsupported Claims

### Verified Facts
1. The Python and TypeScript codebases are clean, modular, strictly typed, and pass all 823 Python tests and 54 frontend tests.
2. The TwoStageByteTracker boundary margin ($15\text{ px}$) suppresses exit latency, achieving $\text{MAE} = 0.314$ and $\text{Signed Bias} = +0.182$ on PETS09 holdout frames 401–795.
3. The peak density undercount on MOT20-02 (frames 1501–2000) was accurately measured at $46.06\%$ MAPE, with $86.72\%$ of misses corresponding to pedestrians with $< 0.50$ ground-truth visibility.
4. The fail-closed Mode A calibration correctly prevents uncalibrated physical speed calculations when camera homography is absent.
5. Safe GPU fallback prevents process termination on unsupported GPU architectures.
6. Git worktrees `CrowdDNA`, `CrowdDNA-M2`, and `CrowdDNA-M3` remain 100% untouched.

### Unsupported Claims
1. **"Certified Deployment-Ready (v5.0.0-rc1)":** False. Blocked by $46\%$ peak density undercounting, unvalidated indicators, and CPU throughput bottlenecks.
2. **"Files committed to repository":** False. HEAD is `a557941`; all M4/M5 files are uncommitted working tree modifications.
3. **"Six surveyed ground-control points on PETS09":** False. The $0.0000\text{ m}$ RMSE was computed from an idealized algebraic test matrix, not physical surveyor records.
4. **"Cross-dataset generalization established":** False. Five of seven benchmark datasets were never downloaded or evaluated.
5. **"Production model ready":** False. `data/models/deployment.pt` is missing.

---

## 11. Exact Remaining Requirements for Production Certification

To advance CrowdDNA from `M5 ENGINEERING COMPLETE` to `DEPLOYMENT READY`, the following empirical milestones must be satisfied:

```
+-----------------------------------------------------------------------------------------+
| ROADMAP TO FULL SCIENTIFIC ACCEPTANCE & DEPLOYMENT CERTIFICATION                        |
+----+-----------------------------+------------------------------------------------------+
| #  | Workstream                  | Mandatory Acceptance Criteria                        |
+----+-----------------------------+------------------------------------------------------+
| 1  | Human Consensus Ground Truth| Annotate >= 100 real video events across 3 independent|
|    |                             | experts; achieve Cohen/Fleiss kappa >= 0.70 for all  |
|    |                             | 8 macroscopic indicator alert states.                |
+----+-----------------------------+------------------------------------------------------+
| 2  | Peak Density Resolution     | Implement multi-camera homography fusion or density  |
|    |                             | map regression (CSRNet / DM-Count) to reduce peak    |
|    |                             | counting MAPE from 46% to < 15% on MOT20 (>50 ped).  |
+----+-----------------------------+------------------------------------------------------+
| 3  | Physical Ground Truth GCPs  | Measure real physical GCPs with laser distance meter |
|    |                             | on target operational camera feeds; report genuine   |
|    |                             | reprojection RMSE against physical landmarks.        |
+----+-----------------------------+------------------------------------------------------+
| 4  | External Benchmark Execution| Download and evaluate at least 3 held-out datasets   |
|    |                             | (Town Centre, Mall, MOT17); publish cross-domain     |
|    |                             | tracking and counting performance without retraining.|
+----+-----------------------------+------------------------------------------------------+
| 5  | High-Throughput Deployment  | Upgrade PyTorch to CUDA 12.8+ / TensorRT with        |
|    |                             | sm_120 compilation, or compile ONNX Runtime engine   |
|    |                             | achieving >= 25 FPS at 1080p full resolution.        |
+----+-----------------------------+------------------------------------------------------+
| 6  | Principled Boundary Handling| Replace hardcoded 15 px margin with normalized edge  |
|    |                             | margin (2% of dimension) and velocity vector check.  |
+----+-----------------------------+------------------------------------------------------+
| 7  | Repository Formalization    | Formalize M4/M5 commits, freeze deployment.pt weights|
|    |                             | in artifact storage, and tag release candidate.      |
+----+-----------------------------+------------------------------------------------------+
```

---

## 12. Final Certification Statement

I independently certify that **CrowdDNA Milestone M5** represents an advanced, high-quality engineering achievement. The code is well-architected, modular, strictly typed, and thoroughly covered by automated tests.

However, in accordance with scientific integrity and engineering discipline, **Milestone M5 cannot be certified as deployment-ready**. Its scientific validation is partial, its macroscopic indicators are experimental heuristics, and its peak-density counting performance exhibits severe degradation under dense crowd conditions.

**Final Verdict:**
`M5 ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL`
