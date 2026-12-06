# CrowdDNA M3.1 — Pre-Pilot Feasibility Audit & Scientific Reality Check

**Document ID:** `M3-DOC-017`  
**Classification:** Scientific Feasibility Audit & Pre-Pilot Verification  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Starting HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_ACCEPTANCE_CORRECTIONS.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ACCEPTANCE_CORRECTIONS.md)
- [`M3_1_MINIMUM_VIABLE_PILOT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_MINIMUM_VIABLE_PILOT.md)
- [`M3_EXTERNAL_DEPENDENCIES.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_EXTERNAL_DEPENDENCIES.md)
- [`M3_DATASET_SUITABILITY_MATRIX.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_DATASET_SUITABILITY_MATRIX.md)

---

## 1. Executive Summary

This independent feasibility audit evaluates whether the proposed Milestone M3.1 annotation and calibration pilot is genuinely executable with currently available repository resources.

**Key Audit Findings:**
1. **Zero Raw Media in Workspace:** The repository contains zero video files, zero raw image frames, and zero external ground-truth archives (`data/` does not exist).
2. **Adapter Availability $\neq$ Data Accessibility:** While parser adapters exist in code for MOT20, PETS 2009, and NYGC, all test fixtures are synthetic strings created in temporary directories. No actual video frames are locally accessible.
3. **Detection Labels $\neq$ Crowd Risk Ground Truth:** Public datasets contain only 2D bounding boxes and tracking IDs. None contain annotations for crowd congestion, density breakdown, turbulence, or dangerous compression.
4. **The 1,000-Window / 60-Sequence Pilot is Premature:** Attempting a 1,000-window, 3-rater pilot (3,000 manual evaluations) before validating data access, rater consistency, and camera availability introduces high risk of wasted effort and ungrounded annotations.
5. **Class 6 (Dangerous Compression) Cannot Be Annotated from Surveillance Video Alone:** Visual density alone does not demonstrate compressive asphyxia or physical crushing. Class 6 requires external corroboration (e.g., official disaster incident reports).
6. **Physical Calibration is Unmeasured:** The reported $41.8\ \mu\text{m}$ residual is a double-precision floating-point algebraic inversion check ($H \cdot H^{-1} = I$), not an optical field measurement. Real camera calibration requires surveyed ground control points (GCPs).

---

## 2. Dataset Feasibility Audit

### 2.1 Multi-Dataset Suitability & Accessibility Classification

The table below audits all eight candidate datasets identified in earlier research against real repository evidence:

| Dataset | Local Accessibility | Adapter in Code | Fixture Status | Congestion Ground Truth | Temporal Video Tracking | Camera Calibration Reference | License Terms | Classification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **MOT20** | Not downloaded | [`mot20.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/mot20.py) | In-memory synthetic string | **NONE** (bboxes only) | Yes (25 fps video) | No metric calibration | CC BY-NC-SA 3.0 (Non-commercial) | **EXTERNAL DOWNLOAD REQUIRED / LABELS INSUFFICIENT** |
| **PETS 2009** | Not downloaded | [`pets2009.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/pets2009.py) | In-memory synthetic XML | **NONE** (bboxes & counts) | Yes (7 fps / 25 fps) | Yes (published homography matrix) | Academic Research (Univ. of Reading) | **EXTERNAL DOWNLOAD REQUIRED / LABELS INSUFFICIENT** |
| **NYGC (Grand Central)** | Not downloaded | [`nygc.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/nygc.py) | In-memory synthetic string | **NONE** (trajectories only) | Yes (25 fps video) | No metric calibration | Academic Research (CUHK MMLab) | **EXTERNAL DOWNLOAD REQUIRED / LABELS INSUFFICIENT** |
| **Mall Dataset** | Not downloaded | **None** | None | **NONE** (head points only) | Sparse (frames only) | None | QMUL Research Use | **ADAPTER MISSING / EXTERNAL DOWNLOAD REQUIRED** |
| **ShanghaiTech** | Not downloaded | **None** | None | **NONE** (head points only) | No (static image patches) | None | Academic Research | **UNSUITABLE FOR TEMPORAL DYNAMICS** |
| **UCF-QNRF** | Not downloaded | **None** | None | **NONE** (head points only) | No (static Flickr images) | None | Academic Research | **UNSUITABLE FOR TEMPORAL DYNAMICS** |
| **UMN** | Not downloaded | **None** | None | Panic run only (synthetic actors) | Low res ($320 \times 240$) | None | Research Use | **UNSUITABLE (STAGED ESCAPE ACTORS)** |
| **WorldExpo '10** | Not downloaded | **None** | None | **NONE** (head points only) | Sparse frames | Perspective maps only | Academic Research | **ADAPTER MISSING / NOT VERIFIED** |

### 2.2 Critical Reality Check: Detection Labels $\neq$ Crowd Risk Ground Truth
- Every public pedestrian dataset was created for **detection, tracking, or headcount estimation**.
- In MOT20, an annotation entry `1, 1, 100, 200, 50, 100, 1, 1, 0.95` specifies only that pedestrian ID 1 is located at bounding box $(100, 200, 50, 100)$ with confidence $0.95$.
- It contains **zero information regarding flow velocity breakdown, queue formation, turbulence, or crowd distress**.
- Therefore, **no existing public dataset provides out-of-the-box ground truth for crowd risk intelligence.** Any training on real video requires novel human annotation.

---

## 3. Annotation Pilot Feasibility & Scientific Vulnerabilities

The proposed 60-sequence, 1,000-window, 3-rater pilot protocol was audited against operational and scientific requirements:

### 3.1 Annotation Burden vs. Pilot Value
- $1,000\text{ windows} \times 3\text{ raters} = 3,000\text{ individual ratings}$.
- At an average review speed of 1.5 minutes per window (inspecting $\pm 3\text{ seconds}$ surrounding context, evaluating density, velocity, and turbulence cues), this represents **75 person-hours of manual labeling**, excluding rater training and adjudication.
- Committing to a 1,000-window campaign before confirming inter-rater agreement on a 50-window qualification set risks generating thousands of noisy, discordant labels.

### 3.2 Sequence Independence & Temporal Autocorrelation
- The 1,000 windows were proposed to be drawn from 60 continuous video sequences ($\approx 16\text{ windows per sequence}$).
- Adjacent 10-frame windows (1.0 second each) from the same sequence exhibit massive temporal autocorrelation.
- Labeling adjacent seconds from the same continuous clip does not provide 16 independent crowd state observations; it provides 1 correlated event sampled 16 times.

### 3.3 The Class 6 (Dangerous Compression) Boundary
- The 7-class taxonomy includes Class 6 (*Dangerous Compression*).
- **Scientific Reality:** Visual crowd density in a camera feed cannot prove compressive asphyxia or crushing forces ($> 1,000\text{ N}$). People can stand closely packed at a concert or subway platform without experiencing physical distress.
- Class 6 cannot be reliably scored by visual observation alone.
- **Mandate:** Class 6 must be excluded from general surveillance annotation and reserved strictly for officially documented historical stampede incidents where independent coroner or police investigation reports corroborate physical crushing.

---

## 4. Calibration Pilot Feasibility: Algebraic Sanity vs. Physical Truth

### 4.1 The $41.8\ \mu\text{m}$ Residual Disclosed
- Previous documentation claimed the camera calibration algorithm achieved $41.8\ \mu\text{m}$ ($0.0000418\text{ m}$) accuracy on PETS 2009.
- **Forensic Finding:** This residual was computed by multiplying the published PETS homography matrix $H$ by its numerical inverse $H^{-1}$ and measuring floating-point drift:
  $$\|H \cdot H^{-1} - I\|_F \approx 4.18 \times 10^{-5}$$
- This is a test of IEEE 754 floating-point arithmetic precision. It is **NOT** a measurement of physical camera accuracy.

### 4.2 Requirements for Genuine Physical Field Validation
To scientifically validate camera calibration in the real world, the following external physical resources are mandatory:
1. **Physical Facility Access:** A fixed CCTV camera installed overlooking a planar floor or walkway.
2. **Surveyed Ground Control Points (GCPs):** Minimum 4 (preferably 6–8) distinct physical landmarks measured with a calibrated laser distance meter or surveyor's tape.
3. **Independent Validation Points:** Minimum 2 ground points withheld from DLT computation to compute true out-of-sample physical reprojection error:
   $$e_{\text{phys}} = \sqrt{\frac{1}{M} \sum_{m=1}^M \|(X_m, Y_m)_{\text{surveyed}} - H^{-1} (x_m, y_m, 1)^T\|^2}$$
4. **Optical Distortion Profiling:** Lens barrel distortion must be corrected via intrinsic matrix $K$ and distortion coefficients $(k_1, k_2)$ before planar DLT can achieve $< 0.15\text{ m}$ accuracy across the full field of view.

None of these physical measurements have yet been performed in the CrowdDNA repository.

---

## 5. Evaluation Methodology Audit: Autocorrelation & Splitting

### 5.1 Verification of Implemented Evaluation Code
Inspection of [`crowdflow_dna/evaluation/leakage.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/leakage.py) and [`statistical_tests.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/statistical_tests.py) confirms:
- Camera-disjoint splitting: Implemented and enforced via `CameraLeakageError`.
- Temporal buffer isolation: Implemented via `TemporalInterval` checking.
- Scaler isolation: Implemented via `ScalerLeakageError`.
- Expected Calibration Error (ECE): Implemented with uniform and quantile binning.
- Subsampled McNemar Test: Implemented with stride subsampling to reduce autocorrelation bias.

### 5.2 Statistical Limitations in Crowd Dynamics
1. **Temporal Autocorrelation Decay:** In real crowds, macro congestion states persist for 15 to 60 seconds (or longer). A 30-second buffer between train and test sequences from the same recording session may be insufficient if traffic queues persist continuously.
2. **Bootstrap Block Size:** The default bootstrap `block_size = 10` (10 frames = 1.0 second at 10 fps) is too short to capture the true autocorrelation structure of crowd congestion, leading to artificially narrow empirical confidence intervals.

---

## 6. Audit Conclusion & Strategic Classification

CrowdDNA M3 has completed an outstanding engineering implementation of the algorithms, data structures, and automated tests. However, **the project has reached the boundary where software engineering cannot substitute for physical data acquisition.**

The system cannot proceed directly to M3.2 model retraining until the prerequisite raw datasets, physical measurements, and certified human annotations are obtained.
