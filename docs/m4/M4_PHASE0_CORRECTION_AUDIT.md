# CrowdDNA Milestone M4 — Phase 0 Correction Audit Report

**Document ID:** `M4-PHASE0-AUDIT-001`  
**Date:** November 16, 2026  
**Auditor:** Senior Computer Vision Engineer & Independent Technical Auditor  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Audit Status:** COMPLETE — ACTIONABLE CORRECTIONS RECORDED  

---

## Executive Summary

Before implementing dataset adapters or retraining perception components for Milestone M4, this independent correction audit evaluated repository integrity, dataset split methodologies, licensing and accessibility, actual runtime GPU execution, MOT20-02 counting failure modes, and dataset scope consistency.

### Section Verdicts

| Audit Section | Subject Area | Finding Summary | Verdict |
| :--- | :--- | :--- | :---: |
| **Section 1** | Repository & Worktree Integrity | M3 frozen and untouched; common `.git` shared; `calibration.py` deletion discrepancy noted | **PASS** |
| **Section 2** | Dataset Split Methodology | Frame-based partitions reclassified as temporal holdouts; MOT20-02 reclassified as regression benchmark | **PASS (CORRECTED)** |
| **Section 3** | Dataset Provenance & Licensing | BBox vs Head-Point modalities separated; perspective maps distinguished from 3D metric calibration | **PASS (DOCUMENTED)** |
| **Section 4** | GPU Execution & Application Fallback | RTX 5050 `sm_120` raises fatal CUDA error; application-level fallback in `detector.py` verified; `runtime.py` crash risk identified | **PASS (DIAGNOSED)** |
| **Section 5** | MOT20-02 Undercounting Diagnosis | Dissected into detector misses (-2.61/fr) and tracker occlusion drops (-5.34/fr); hybrid experiment defined | **PASS (DIAGNOSED)** |
| **Section 6** | Dataset Scope Reconciliation | MOT17 formally integrated with clear role, license, and sequence definitions | **PASS (RECONCILED)** |

---

## 1. M4 Workspace & Repository Database Integrity

### 1.1 Worktree Architecture & Shared Git Database
`C:\Users\piyus\Downloads\CrowdDNA-M4` is a **Git worktree**, not an independent repository.
- Common Git repository database: `C:\Users\piyus\Downloads\CrowdDNA\.git`
- Worktree gitdir pointer: `C:\Users\piyus\Downloads\CrowdDNA-M4\.git` $\rightarrow$ `C:/Users/piyus/Downloads/CrowdDNA/.git/worktrees/CrowdDNA-M4`
- Active branch: `feat/m4-real-world-validation`
- Checked-out baseline commit: `a55794114746f1366b456281db47735815a5368e`

### 1.2 M3 Worktree Preservation Verification
- The frozen M3 workspace at `C:\Users\piyus\Downloads\CrowdDNA-M3` was audited.
- Active branch: `feat/m3-real-world-intelligence` at commit `a55794114746f1366b456281db47735815a5368e`.
- Working-tree state: **100% untouched and preserved**. No files were deleted, modified, committed, stashed, or reset.

### 1.3 Worktree File Copying Discrepancy (`calibration.py`)
- **Observation:** When copying files from `CrowdDNA-M3` to `CrowdDNA-M4` using robocopy, files that had been tracked in baseline commit `a557941...` but deleted in M3 were checked out by Git into M4 and not purged by robocopy.
- **Specific Finding:** `crowdflow_dna/calibration.py` exists in `CrowdDNA-M4` alongside `crowdflow_dna/calibration/` (the modular package directory). In `CrowdDNA-M3`, `calibration.py` was marked ` D crowdflow_dna/calibration.py`.
- **Impact:** In Python, a module file `calibration.py` alongside a package directory `calibration/` causes import shadowing ambiguity if not removed.
- **Action Required for M4:** Under strict rules, we do not modify production files during this audit turn. When M4.1 development commences, `crowdflow_dna/calibration.py` must be explicitly removed in M4 to match the M3 modular package structure.

---

## 2. Corrected Dataset Split Methodology

### 2.1 Critical Methodological Correction
In earlier planning documents, frame-based splits within the same continuous surveillance clip were inadvertently conflated with generalization benchmarks. This audit enforces a rigorous 4-tier partition hierarchy:

1. **Temporal Holdout:** Splitting adjacent frames within the same continuous recording session from the same stationary camera.
   - *Characteristic:* High temporal autocorrelation, shared background, identical lighting, and identical pedestrians walking through.
   - *Scientific Boundary:* Can validate temporal tracking filter stability and short-term drift, but **CANNOT** claim generalization or cross-camera adaptation.
2. **Sequence Holdout:** Evaluating a distinct recording session or scenario from the same physical facility or sensor rig.
   - *Characteristic:* Different crowd density, different scenario script, but shared camera calibration and environment geometry.
3. **Camera Holdout:** Evaluating a completely different viewpoint or camera angle within a multi-camera network of the same event.
   - *Characteristic:* Tests viewpoint and perspective invariance while holding overall crowd demographics and event conditions constant.
4. **Dataset Holdout:** Completely unseen physical city, camera hardware, focal length, lighting, and collection methodology.
   - *Characteristic:* The only valid empirical test of true zero-shot cross-domain generalization.

### 2.2 Reclassification of Benchmark Sequences

| Sequence / Subset | Previous Erroneous Claim | Corrected Scientific Classification | Methodological Justification |
| :--- | :--- | :--- | :--- |
| **PETS09-S2L1 (Frames 1–400 vs 401–795)** | "Generalization Split" | **Temporal Holdout** | Single continuous 795-frame video from Camera 1. Frames 401–795 share background, lighting, and pedestrians with frames 1–400. |
| **Mall Dataset (Frames 1–1k vs 1k–1.5k vs 1.5k–2k)** | "Generalization Benchmark" | **Temporal Holdout** | Single continuous 2,000-frame video recorded at $<2\text{ FPS}$ from one stationary CCTV camera in one shopping mall. |
| **MOT20-02 (Frames 1–500, Ingress)** | "Blind Test Benchmark" | **M3 Regression Benchmark** | Extensively inspected, tuned against, and audited in M3. Cannot serve as blind evaluation; serves strictly as regression baseline. |
| **PETS09-S2L2 / S2L3** | Unassigned | **Sequence / Density Holdout** | Different pedestrian crowd scenarios (higher density, multi-directional flow) captured on the same campus concourse. |
| **PETS09 Views 002–008** | Unassigned | **Camera Holdout** | Synchronized multi-camera viewpoints overlooking the same event from distinct angles. |
| **MOT20-03 & MOT20-05** | Generalization | **Environment & Illumination Holdout** | MOT20-03 is an outdoor street scene; MOT20-05 is an outdoor night scene with artificial illumination and reflections. |
| **Oxford Town Centre** | Generalization | **Dataset Holdout (Calibrated)** | Completely independent city, camera, optical focal length, and pedestrian demographic. Genuine out-of-domain benchmark. |
| **ShanghaiTech Part B** | Generalization | **Dataset Holdout (Static Counting)** | Independent urban surveillance images from Shanghai. Unseen background and density distributions. |

---

## 3. Dataset Provenance, Licensing & Calibration Verification

### 3.1 Provenance and Accessibility Audit

| Dataset | Canonical Custodian | Actual License | Local File Accessibility | Annotation Modality | Calibration Type & Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PETS 2009** | Univ. of Reading | Academic Research Agreement | Present in `data/raw/pets2009/` (795 JPEGs, XMLs) | Full-body 2D BBoxes, head points, 3D world coords | **Metric 3D Camera Matrix $[K\|R\|t]$**. Planar $Z_w=0$ flat-ground assumption. |
| **MOT20** | MOT Challenge | CC BY-NC-SA 3.0 | Present in `data/raw/mot20/train/` (MOT20-01, MOT20-02) | Full-body 2D BBoxes, track IDs, visibility | **None.** Purely 2D image-space bounding boxes. |
| **MOT17** | MOT Challenge | CC BY-NC-SA 3.0 | Downloadable via official mirrors | Full-body 2D BBoxes, track IDs, visibility | **None.** Purely 2D image-space bounding boxes. |
| **Town Centre** | Univ. of Oxford | Academic Research Use | Publicly archived (`TownCentreX.avi`, ~1.9 GB) | 2D Body/Head BBoxes, trajectories | **Metric 3D Camera Matrix $[K\|R\|t]$**. Independently surveyed metric ground plane. |
| **Mall** | CityU HK / QMUL | Non-commercial Academic | Publicly archived (`mall_dataset.mat`, ~240 MB) | Head center dots $(u, v)$ only. **NO BBOXES**. | **Perspective Map Only**. Pixel height vs $y$-coord. **NO 3D metric matrix**. |
| **ShanghaiTech (B)** | ShanghaiTech Univ. | Academic Research Use | Publicly archived (~1 GB archive) | Head center dots $(u, v)$ only. **NO BBOXES**. | **None.** Static single-image crowd points. |

### 3.2 Modality Separation Requirement
- **Bounding-Box Evaluators** (`PerceptionEvaluator` with IoU $\ge 0.50$) can strictly execute on `PETS09`, `MOT20`, `MOT17`, and `Town Centre`.
- **Point-Annotated Datasets** (`Mall`, `ShanghaiTech`) do not contain bounding box width and height. They **cannot** be evaluated via IoU Hungarian matching.
- **Rule:** Point datasets must be evaluated using scalar count metrics (MAE, RMSE, Bias) and perspective-radius Hungarian point association, never bounding-box IoU.

### 3.3 Archive Hash Governance
- SHA-256 hashes must never be fabricated. In `crowdflow_dna/dataset/registry.py`, any dataset whose raw zip archive has not been locally downloaded and hashed must be explicitly labeled `"UNVERIFIED_PENDING_DOWNLOAD_HASH"`.

---

## 4. Hardware & GPU Execution Audit

### 4.1 Host Environment Diagnostics
Direct execution on the host machine confirmed:
- **Operating System:** Windows 11 Home (x86_64)
- **Python Version:** 3.11.0 (MSC v.1933 64-bit)
- **PyTorch Version:** 2.2.1+cu121
- **CUDA Visible:** `True`
- **GPU Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU
- **Compute Capability:** `(12, 0)` / `sm_120` (Blackwell architecture)
- **PyTorch Arch List:** `['sm_50', 'sm_60', 'sm_61', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']`

### 4.2 The PyTorch Driver Reality
When PyTorch attempts to execute a CUDA kernel on `sm_120` under `PyTorch 2.2.1+cu121`:
```powershell
python -c "import torch; torch.ones(2, 2, device='cuda')"
# Result: UserWarning: NVIDIA GeForce RTX 5050 Laptop GPU with CUDA capability sm_120 is not compatible with current PyTorch installation.
# RuntimeError: CUDA error: no kernel image is available for execution on the device
```
- **Crucial Finding:** PyTorch does **NOT** automatically fall back to CPU at the runtime/driver level. It raises a fatal, unhandled `RuntimeError`.

### 4.3 Application-Level Fallback Audit
- In `crowdflow_dna/detection/detector.py` (lines 81–99), an explicit application-level check proactively inspects `torch.cuda.get_arch_list()`. Because `'sm_120'` is absent, it logs a warning and sets `device = "cpu"`. This is why detection works reliably without crashing.
- In `crowdflow_dna/device.py`, a probe tensor operation catches `RuntimeError` and returns `torch.device("cpu")`.
- **Latent Crash Site Identified:** In `crowdflow_dna/inference/runtime.py` (line 71), `TorchScriptBackend` executes:
  ```python
  self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  ```
  Because `torch.cuda.is_available()` returns `True`, `TorchScriptBackend` sets `self.device = "cuda"`. Any attempt to run TorchScript model inference on this machine will crash with `RuntimeError: CUDA error: no kernel image is available for execution on the device`.
- **Remediation Requirement:** `TorchScriptBackend` must be updated to use `crowdflow_dna.device.get_safe_device()` during M4.

---

## 5. MOT20-02 Undercounting Diagnosis & Hybrid Counter Proposal

### 5.1 Empirical Error Decomposition
Analysis of all 500 frames of MOT20-02 Ingress preserved in `data/experiments/crowd_measurement_m3_4.json`:
- **Ground Truth Mean:** 33.92 pedestrians / frame (range: 27 to 41)
- **Detector Count Mean:** 31.31 pedestrians / frame
  - Detector Bias: **-2.61 pedestrians / frame**
  - Detector MAE: **3.16**
  - Detector $\ge$ GT on 129 frames; Detector $<$ GT on 371 frames
- **Active Track Count Mean:** 25.97 pedestrians / frame
  - Tracker Bias: **-7.95 pedestrians / frame**
  - Tracker MAE: **7.95**
  - Tracker $<$ GT on **500 out of 500 frames (100.0%)**
- **Track vs Detector Delta:** Active track count is strictly lower than detection count on 498 out of 500 frames (mean difference: -5.34 pedestrians).

### 5.2 Root Cause Separation
1. **Detector Misses (-2.61 ped/fr):** Small and distant pedestrians in the upper third of the camera view have bounding box heights $< 30\text{ px}$. At 640px/1280px full-frame resize, their features fall below the detection threshold.
2. **Tracker Occlusion Drops (-5.34 ped/fr):** `TwoStageByteTracker._update()` interfaces with Ultralytics `BYTETracker`, which **only outputs tracks in state `TrackState.Tracked` with `is_activated == True`**. When pedestrians in dense packs undergo momentary mutual occlusion, ByteTrack moves them to `lost_stracks` and completely omits them from the active frame output. In a pack of 35 people, 5 to 8 people are momentarily occluded at any given instant.
3. **Identity Switches (455 / 500 frames):** Identity switches do not cause undercounting; they cause trajectory fragmentation.
4. **Duplicate Tracks:** 0 duplicates observed (overcounting was 0% across all 500 frames).

### 5.3 Candidate Counting Approaches (Post-Diagnosis)
- **Candidate 1: Occlusion-Buffered Track Extrapolation:** Maintain active tracklet output for up to $K=5$ frames after occlusion using linear Kalman velocity projection if projected position remains within ROI and velocity $> 0$.
- **Candidate 2: Dual-Mode Gated Estimator:** In sparse regimes ($\sigma_r < 0.20$), use confirmed active tracks (eliminating false positives); in dense regimes ($\sigma_r \ge 0.20$), switch to calibrated detector-level counting.
- **Candidate 3: Hybrid Kalman Count Filter:** Model crowd count as a continuous state variable $N_t$, treating detector count and active track count as two independent noisy sensor measurements with density-dependent observation covariance matrices $R_{det}(\sigma)$ and $R_{track}(\sigma)$.

### 5.4 Controlled Experiment to Prevent Double-Counting
To verify that a hybrid approach does not introduce double-counting:
1. Run Candidate on MOT20-02: Target MAE $\le 3.00$ and Bias within $[-1.5, +1.0]$.
2. Run Candidate on PETS09-S2L1: Verify MAE remains $\le 0.40$ and positive bias does not increase beyond $+0.20$.
3. Any candidate that reduces dense undercounting by artificially inflating counts will immediately fail on sparse PETS09 frames ($N \le 5$).

---

## 6. Dataset Scope Reconciliation (MOT17)

### 6.1 Status Resolution
MOT17 was mentioned in adapter planning but omitted from the detailed register. MOT17 is now formally integrated into Milestone M4 with the following justified scope:
- **Role:** Medium-density camera elevation benchmark.
- **Selected Sequences:**
  - `MOT17-04` (Elevated square at night, 1,050 frames, 30 FPS, max 47 ped/frame): Used as a sequence holdout for elevated nighttime tracking.
  - `MOT17-09` (Ground-level crossing, 525 frames, 30 FPS, max 26 ped/frame): Used as a low-angle daytime transit tracking test.
- **License:** CC BY-NC-SA 3.0 (same custodian and legal terms as MOT20).
- **Modality:** 2D bounding boxes and track IDs. Completely compatible with `FrameAnnotationDTO`.

---

## 7. Audit Section Verdicts & Gate Summary

1. **Repository & Worktree Integrity:** **PASS** (Worktree boundaries verified; M3 untouched; file collision documented).
2. **Dataset Split Methodology:** **PASS (CORRECTED)** (Frame partitions reclassified as temporal holdouts; MOT20-02 classified as regression benchmark).
3. **Dataset Provenance & Licensing:** **PASS (DOCUMENTED)** (Modality boundaries established; point datasets separated from BBox datasets).
4. **GPU Execution Claims:** **PASS (DIAGNOSED)** (Runtime crash mechanism confirmed; application fallbacks and latent crash sites mapped).
5. **MOT20-02 Undercounting Diagnosis:** **PASS (DIAGNOSED)** (Separated into -2.61 detector misses and -5.34 tracker occlusion drops; 3 candidate architectures proposed).
6. **Dataset Scope Reconciliation:** **PASS (RECONCILED)** (MOT17 formally integrated).

**Overall Audit Verdict: PASS WITH METHODOLOGICAL CORRECTIONS**

All critical methodological ambiguities have been resolved and documented. M4.1 implementation may proceed under these corrected specifications.
