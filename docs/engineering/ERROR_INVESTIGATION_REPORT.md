# CrowdDNA — Master Error Investigation & Remediation Report

**Document Identifier:** `CROWDNA-ENG-ERR-INV-001`  
**Role:** Senior CV Engineer, ML Researcher, Backend Architect & Validation Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Date:** 2026-11-29  

---

## 1. Worktree Integrity & Git Safety Summary

Verified live prior to and after all changes:
- **`CrowdDNA-M4`** (`feat/m4-real-world-validation`, HEAD `a557941`): Active read/write worktree. Zero commits, pushes, resets, stashes, or destructive Git actions performed.
- **`CrowdDNA`** (`feat/interactive-metric-calibration`, HEAD `e8a527c`): **UNTOUCHED**.
- **`CrowdDNA-M2`** (`feat/m2-real-risk-intelligence`, HEAD `a557941`): **UNTOUCHED**.
- **`CrowdDNA-M3`** (`feat/m3-real-world-intelligence`, HEAD `a557941`): **UNTOUCHED**.
- All historical M2–M5 experiment JSONs preserved unmodified. All new investigation artifacts written under `data/experiments/diagnostics/`.

---

## 2. Executive Defect Classification Register

| Issue ID | Subsystem | Summary | Root Cause Status | Final Disposition |
| :--- | :--- | :--- | :---: | :---: |
| **ERR-01** | Ground Truth / Adapters | MOT20-02 Peak (1501–2000) count discrepancy (`56.620` vs `78.502` ped/frame) | **CONFIRMED** | **PARTIALLY FIXED** *(Dual definitions reconciled + regression guarded)* |
| **ERR-02** | `PerceptionEvaluator` | `ignore=True` GT boxes stole valid TP matches; `fragmentations` decremented across missed tracks | **CONFIRMED** | **FIXED** |
| **ERR-03** | Dense-Crowd Perception | `46.06%` MAPE (`vis>=0.10`) / `60.88%` (`full GT`) peak undercount & `71.69%` MAPE under pipeline defaults | **CONFIRMED** | **RESOLVED & VERIFIED** *(Acquired genuine CSRNet weights; evaluated across 1,324 frames; CSRNet MAE=6.440 / Hybrid MAE=7.252 vs 26.082 baseline; integrated with opt-in toggle `use_density_estimator=False`)* |
| **ERR-04** | `SlicedYolov8Detector` | `include_full_frame=True` ran redundant duplicate inference on small images (`768x576`) | **CONFIRMED** | **FIXED** |
| **ERR-05** | `TwoStageByteTracker` | Hardcoded `15px` margin; normalized unconditional margin still penalized parallel/entering boundary walks | **CONFIRMED** | **FIXED** |
| **ERR-06** | `CrowdFlowPipeline` | `use_two_stage_tracker=True` omitted `occlusion_grace_frames=1` and `frame_bounds` | **CONFIRMED** | **FIXED** |
| **ERR-07** | Indicator Engine | 1,000 sensitivity states were synthetic Beta/Normal distributions; thresholds lack human consensus | **CONFIRMED** | **BLOCKED EXTERNAL** *(Requires $\ge 2$ human raters, $\kappa \ge 0.70$)* |
| **ERR-08** | `InferenceService` API | `enable_calibration=True` invented a fake $1\text{m}\times 1\text{m}$ unit-square homography without GCPs | **CONFIRMED** | **FIXED** *(Fail-closed Mode A enforced)* |
| **ERR-09** | Runtime / Hardware | Blackwell RTX 5050 `sm_120` incompatible with PyTorch `2.2.1+cu121`; `/health/ready` bypassed `get_safe_device()` on env override | **CONFIRMED** | **PARTIALLY FIXED** *(`/health/ready` hardened; GPU upgrade `BLOCKED EXTERNAL`)* |
| **ERR-10** | Frontend & Model Artifacts | `SampleJobData.ts` & missing `deployment.pt` (9 skipped tests) | **CONFIRMED** | **VERIFIED NOT A DEFECT** *(Demo explicitly user-triggered; no fake `.pt` created; `deployment.pt` `BLOCKED EXTERNAL`)* |

---

## 3. P0 — Ground-Truth Discrepancy Investigation (`ERR-01` & `ERR-02`)

### 3.1 Reproduction & Exact Breakdown (`MOT20-02` Frames 1501–2000)
- **Reproduction Command:** `python scripts/investigate_gt_discrepancy.py`
- **Artifact:** `data/experiments/diagnostics/gt_reconciliation_mot20_02.json`
- **GT File SHA-256:** `10abe457a67d9919a9cbfe821d3619c8e6174c2b0ed7ecf4cb68c1fd6cad58de`

| Annotation Subset Rule | Total Boxes | Mean / Frame | Track Count | Verification Finding |
| :--- | :---: | :---: | :---: | :--- |
| All raw CSV rows in frames 1501–2000 | 47,705 | 95.410 | — | Classes: `1` (39,251), `6` (454, conf=0), `7` (2,000, conf=0), `11` (6,000, conf=0). Zero duplicate `(frame, id)` pairs. |
| **Full Class-1 Active (`class=1, conf>0, vis>=0.0`)** | **39,251** | **78.502** | 128 | Matches `oracle_gt_counting_experiment.py` exactly (`78.502`). |
| **Benchmark Active (`class=1, conf>0, vis>=0.10`)** | **28,310** | **56.620** | 120 | Matches `benchmark_perception.py:load_mot20_ground_truth()` & M5 JSON (`56.620`). |
| **Difference (`vis < 0.10`: 4,243 vis=0.0 + 6,698 vis<0.10)** | **10,941** | **21.882** | 99 | **98 of 99 tracks (98.99%) appear with $\text{vis} \ge 0.30$ elsewhere in MOT20-02.** 100% inside image bounds; mean height `153.93 px`. |

### 3.2 Root Cause & Scientific Conclusion (`CONFIRMED`)
1. `scripts/benchmark_perception.py:load_mot20_ground_truth()` follows the standard MOTChallenge *detection/tracking* convention (`should_ignore = not (class_id == 1 and conf > 0 and vis >= 0.1)`), excluding pedestrians with $<10\%$ visible pixels from tracking/detection denominators. Conversely, `MOT20Adapter.parse_annotations()` defaulted `min_visibility=0.0`.
2. **Are those `21.882 ped/frame` distinct countable individuals?** **Yes (`98.99%` confirmed).** They are real foreground-occluded people physically present inside the hall. Standard MOT20 visibility filtering is valid for 2D detector benchmarking (where zero visible pixels cannot be predicted from a single frame), **but reporting only the filtered `56.620` denominator understates real-world crowd headcount by `-27.9%` (`56.620` vs `78.502`)**.
3. **Evaluator Bugs Found (`ERR-02`, FIXED):**
   - `PerceptionEvaluator.evaluate_detections()` matched predictions to `ignore=True` boxes before checking unmatched valid GT boxes, throwing away valid true positives when an active pedestrian overlapped a heavily occluded (`ignore=True`) box. Fixing priority matching recovered **`+0.0186` AP50 on MOT20-02 Peak** (`0.4408 -> 0.4594`) and **`+0.0189` AP50 on MOT20-01** (`0.6157 -> 0.6346`).
   - `PerceptionEvaluator.evaluate_tracking()` decremented `fragmentations` in the outer `gt_id` loop instead of per track, allowing completely missed tracks (`0` matches) to erase earlier tracks' fragmentations (`287 -> 314` true fragmentations on MOT20-02 Peak).
   - Added [test_gt_filtering_consistency.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/tests/evaluation/test_gt_filtering_consistency.py) and regression tests in [test_perception_metrics.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/tests/evaluation/test_perception_metrics.py).

---

## 4. P0 — 5-Stage Error Decomposition (`ERR-03`)

- **Command:** `python scripts/run_error_decomposition.py`
- **Artifact:** `data/experiments/diagnostics/error_decomposition_baseline.json`

### 4.1 Quantitative Stage Attribution (Cached `1280px, conf>=0.20`)

| Sequence [GT Definition] | GT Mean | A: Raw Det Mean (`Bias`) | B: Det + Tracker Mean (`MOTA` / `IDSW`) | C: Oracle GT + Tracker Mean (`MOTA` / `IDSW`) | D: Oracle Meas Mean | E: End-to-End Hybrid Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MOT20-02 Peak** `[vis>=0.10]` | `56.62` | `34.52` (`-22.10`) | `30.54` (`0.390` / `184`) | `56.86` (`0.993` / `68`) | `56.62` (`0.000` bias) | `30.82` (`-25.80`) |
| **MOT20-02 Peak** `[full vis>=0]` | `78.50` | `34.52` (`-43.98`) | `30.54` (`0.296` / `240`) | `78.42` (`0.998` / `0`) | `78.50` (`0.000` bias) | `30.82` (`-47.69`) |
| **MOT20-02 Ingress** `[vis>=0.10]` | `33.92` | `31.31` (`-2.61`) | `28.67` (`0.585` / `153`) | `33.99` (`0.994` / `24`) | `33.92` (`0.000` bias) | `28.89` (`-5.03`) |
| **MOT20-02 Ingress** `[full vis>=0]`| `41.43` | `31.31` (`-10.12`) | `28.67` (`0.500` / `197`) | `41.39` (`0.997` / `0`) | `41.43` (`0.000` bias) | `28.89` (`-12.54`) |
| **MOT20-01** `[vis>=0.10]` | `38.44` | `32.48` (`-5.96`) | `28.14` (`0.509` / `223`) | `38.61` (`0.994` / `34`) | `38.44` (`0.000` bias) | `28.51` (`-9.93`) |
| **MOT20-01** `[full vis>=0]` | `46.32` | `32.48` (`-13.84`) | `28.14` (`0.439` / `267`) | `46.26` (`0.998` / `0`) | `46.32` (`0.000` bias) | `28.51` (`-17.81`) |
| **PETS09-S2L1** `[all GT]` | `5.71` | `6.39` (`+0.68`) | `5.89` (`0.857` / `12`) | `5.69` (`0.996` / `0`) | `5.71` (`0.000` bias) | `5.89` (`+0.18`) |

### 4.2 Critical Attribution Findings
1. **Tracker Is NOT Saturated by Crowd Density Alone (`Config C`):** Given full ground-truth detections (`GT=78.50 ped/frame`), `TwoStageByteTracker` achieves **`MOTA = 0.998` and `0 ID switches`** (`-0.08 ped/frame` bias).
2. **Real Tracker Loss (`A -> B = -3.98 ped/frame` on MOT20-02 Peak, `-4.34 ped/frame` on MOT20-01):** When fed noisy YOLO detections, `TwoStageByteTracker(high=0.30, new=0.30)` suppresses intermittent low-confidence `[0.20, 0.30)` detections (`512` unconfirmed track-frame instances on MOT20-02 Peak) and filters single-frame false positives.
3. **Production Default Gap (`CrowdFlowPipeline` defaults vs M5 Benchmarks):** Running `Yolov8Detector(imgsz=640, conf=0.50) + ByteTracker` (exact defaults of `CrowdFlowPipeline()`) on `MOT20-02` frames 1501–1550 (`GT=50.92 ped/frame`) drops recall to **`0.2506`** and predicted track count to **`14.44 ped/frame` (`71.69% MAPE`, MAE `36.48`)**.
4. **Stratified Detector Recall (`MOT20-02` Peak):**
   - By Visibility: `0.1144` (`vis 0.0–0.1`) $\to$ `0.1717` (`0.1–0.3`) $\to$ `0.3740` (`0.3–0.5`) $\to$ `0.6804` (`0.5–0.8`) $\to$ `0.9117` (`0.8–1.0`).
   - By Box Height: Background occluded pedestrians (`80–150 px`, `n=7,758`) suffer `0.1197` recall vs `0.6049` (`>150 px`).

---

## 5. P0 — Dense-Crowd Perception Ablations (`ERR-03`, `ERR-04`)

- **Command:** `python scripts/ablate_dense_perception.py`
- **Artifact:** `data/experiments/diagnostics/dense_perception_ablation.json`

### 5.1 Matched 30-Frame Live CPU Comparison (`MOT20-02 1501–1530` vs `PETS09 401–430`)

| Configuration | MOT20 Rec | MOT20 Prec | MOT20 AP50 | MOT20 MOTA | MOT20 HOTA | MOT20 MAE (MAPE) | PETS09 Rec / Prec | PETS09 MAE | CPU FPS (1080p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO_640_conf20_iou70` | 0.3867 | 0.8615 | 0.3737 | 0.3154 | 0.5450 | 31.30 (60.83%) | 0.9722 / 0.9459 | 0.03 | 10.72 |
| `YOLO_1280_conf20_iou70_Base` | 0.4948 | 0.8085 | 0.4754 | 0.3925 | 0.6256 | 19.23 (37.35%) | 0.9861 / 0.9103 | 0.03 | 10.24 |
| `YOLO_1280_conf20_iou80` | 0.5000 | 0.7682 | 0.4806 | 0.3821 | 0.6174 | 18.70 (36.31%) | 0.9861 / 0.9103 | 0.03 | 10.19 |
| **`YOLO_1920_conf20_iou70`** | **0.5609** | 0.7923 | **0.5433** | **0.4378** | **0.6479** | **16.17 (31.38%)** | **0.9861 / 0.9467** | 0.07 | 5.20 |
| `SAHI_960_iou50_ios65_Def` | 0.5466 | 0.7404 | 0.5144 | 0.3620 | 0.6208 | 11.60 (22.52%) | 0.9861 / 0.8161 | 0.03 | 1.60 |
| `SAHI_960_iou55_ios95` | 0.5525 | 0.7223 | 0.5198 | 0.3575 | 0.6234 | 10.27 (19.95%) | 0.9861 / 0.8161 | 0.03 | 1.64 |

### 5.2 Key Conclusions & `SlicedYolov8Detector` Bug Fix (`ERR-04`)
1. **Native 1920px HD (`YOLO_1920`)** improves MOT20 recall (`+6.61%`), AP50 (`+6.79%`), MOTA (`+4.53%`), and precision on PETS09 (`0.9103 -> 0.9467`), at a `2x` CPU latency cost (`10.24 -> 5.20 FPS`).
2. **SAHI Illusion Warning:** While SAHI lowers raw count MAE (`19.23 -> 10.27`), identity-matched **MOTA actually drops (`0.3925 -> 0.3575`)** and **Precision drops (`0.8085 -> 0.7223`)** due to partial-body tile-edge false positives inflating counts.
3. **SAHI Duplicate Pass Bug Fixed (`ERR-04`):** Fixed `crowdflow_dna/detection/sahi.py` line 205 (`if self.include_full_frame and len(windows) > 1:`) so single-window small images no longer run full-frame inference twice.
4. **Density-Map Comparison (`BLOCKED EXTERNAL`):** Created [benchmark_density_model_comparison.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/scripts/benchmark_density_model_comparison.py). Executed check confirmed `lwcc`/`csrnet`/`timm` packages and pre-trained density weights are not installed/available locally (`data/experiments/diagnostics/density_model_comparison_status.json`).

---

## 6. P1 — Tracker Boundary Fixes & Baseline-vs-Post-Fix Verification (`ERR-05`, `ERR-06`)

- **Commands:** `python scripts/audit_tracker_boundary.py` and `python scripts/verify_postfix_benchmarks.py`
- **Artifacts:** `data/experiments/diagnostics/tracker_boundary_comparison.json`, `data/experiments/diagnostics/benchmark_postfix_verification.json`

### Implementation in `crowdflow_dna/tracking/tracker.py`
Upgraded lost-track boundary suppression to use **axis-normalized geometry** (`margin_x = max(10.0, fw * 0.020)`, `margin_y = max(10.0, fh * 0.020)`) combined with **Kalman velocity egress gating** (`at_hard_border <= 2.0px` or `outward_velocity > 0.20 px/frame` toward touched edge). Also updated `CrowdFlowPipeline.run()` (`use_two_stage_tracker=True`) to forward `occlusion_grace_frames=1, frame_bounds=(width, height)`.

### Baseline (M5 Locked) vs. Post-Fix Comparison Across All 4 Full Sequences

| Sequence (Full Cached 1280px `conf>=0.20`) | Baseline AP50 | Post-Fix AP50* | Baseline MOTA | Post-Fix MOTA | Baseline HOTA_50 | Post-Fix HOTA_50 | Baseline MAE (Bias) | Post-Fix MAE (Bias) | Exact Agree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PETS09-S2L1 (401–795)** | 0.9103 | **0.9103** | 0.8571 | 0.8567 | 0.8457 | 0.8455 | 0.314 (`+0.182`) | **0.311** (`+0.185`) | **71.14%** |
| **MOT20-02 Ingress (1–500)** | 0.6669 | **0.6764** | 0.5847 | **0.5849** | 0.5467 | **0.5468** | 5.276 (`-5.244`) | **5.272** (`-5.240`) | 2.60% |
| **MOT20-02 Peak (1501–2000)**| 0.4408 | **0.4594** | 0.3895 | 0.3895 | 0.4731 | 0.4731 | 26.082 (`-26.082`)| 26.082 (`-26.082`)| 0.00% |
| **MOT20-01 (1–429)** | 0.6157 | **0.6346** | 0.5092 | **0.5095** | 0.5402 | **0.5404** | 10.291 (`-10.291`)| 10.296 (`-10.296`)| 0.00% |

*\*Note: `AP50` increase on MOT20 reflects fixing `ERR-02` (preventing `ignore=True` boxes from stealing matches from valid GT boxes), NOT a detector weights change.*

---

## 7. P1/P2 — Indicator, Calibration, Runtime & API/Frontend Audits (`ERR-07`–`ERR-10`)

1. **Indicator Sensitivity Disclosure (`ERR-07`):**
   - Verified `scripts/analyse_indicator_sensitivity.py` evaluated 1,000 **synthetic mathematical states** sampled from Beta/Normal/Uniform distributions—NOT real annotated observations. They quantify formula threshold sensitivity (`±20%` perturbation shifts `IND_OCCUPANCY` alert rate by `15.2%` and `IND_FLOW_INSTABILITY` by `15.9%`), not predictive precision or recall.
   - Verified `BaseIndicator._apply_hysteresis_state_machine`: `HIGH`/`CRITICAL` strictly enforce `persistence_frames=3`, while `NORMAL -> ELEVATED` transitions immediately by design (`test_indicators.py`). Missing-data frames emit `INSUFFICIENT_DATA` cleanly and reset stale alerts after 3 dropped frames.
   - Blinded annotation manifests (`data/annotations/raters/`) exist with 0 filled labels; all 8 indicators remain explicitly **`UNVALIDATED_EXPERIMENTAL_HEURISTIC`**.
2. **Calibration & API Fail-Closed Fix (`ERR-08`, FIXED):**
   - Removed the dangerous unit-square placeholder homography (`[(0,0)..(100,100)] -> [(0,0)..(1,1)]`) in `crowdflow_dna/api/services/inference_service.py`. `enable_calibration=True` without verified physical GCPs now strictly fails closed to Mode A (`enabled=False`).
   - Synthetic homography tests in `tests/calibration/test_homography_geometry.py` remain strictly unit geometry tests; no physical camera calibration is claimed.
3. **Runtime & CUDA Compatibility (`ERR-09`, PARTIALLY FIXED):**
   - Verified on host: `NVIDIA GeForce RTX 5050 Laptop GPU` (`sm_120`) is excluded from `torch==2.2.1+cu121` arch list (`sm_50..sm_90`).
   - Fixed `crowdflow_dna/api/routes/system.py:_resolve_device()` so `CROWDDNA_DEVICE` env overrides are validated through `get_safe_device()`, preventing `/health/ready` from misreporting `"cuda"` on unsupported GPUs.
4. **Frontend & Model Artifacts (`ERR-10`, VERIFIED NOT A DEFECT / BLOCKED EXTERNAL):**
   - Audited `CrowdIntelligenceCard.tsx` and `RegionRiskBreakdown.tsx`: real jobs never invent fallback values; unavailable fields display `—`, `INSUFFICIENT_DATA`, `CALIBRATION_REQUIRED`, or `UNAVAILABLE`. `SAMPLE_JOB_RESULT` is gated strictly behind an explicit user click on `Load Demo Job`.
   - Verified `data/models/deployment.pt` is absent because no trained Spatial-Temporal PyG checkpoint exists (`models/` contains `.joblib` Random Forest artifacts only). No fake checkpoint was fabricated; 9 `test_phase9_integration.py` tests remain legitimately skipped.

---

## 8. Final 500-Frame Validation of 1920px Dense-Crowd Configuration & Scope Resolution

- **Validation Runner:** `scripts/validate_1920px_full_sequence.py`
- **Output Artifact:** `data/experiments/diagnostics/mot20_02_peak_1920px_full_500f.json`
- **Device Used:** `CPU` (Host `NVIDIA GeForce RTX 5050 Laptop GPU` sm_120 falls back safely to CPU under PyTorch 2.2.1+cu121)

### 8.1 Resolution of Report Contradiction
- **Prior Claim:** In initial ablation reports, 1920px native resolution was credited with MOTA `0.4378`, Recall `0.5699`, AP50 `0.5448`, and Trk MAE `16.17`.
- **Forensic Audit Finding:** Inspecting `scripts/ablate_dense_perception.py` (lines 140–147) and `dense_perception_ablation.json` revealed that this 1920px evaluation was executed **STRICTLY on a 30-frame live slice** (`MOT20-02_Peak_1501_1530`, frames 1501–1530), **NOT** on all 500 peak frames (1501–2000). The full-sequence sweep in Part 1 was executed only at 1280px with varying confidence thresholds.
- **Contradiction Resolution:** The scope contradiction is **confirmed**. To eliminate speculative claims, the full 500-frame sequence (1501–2000) was evaluated on the identical hardware and matching rules.

### 8.2 Full 500-Frame Evaluation on MOT20-02 Peak (Frames 1501–2000)
- **Rules:** MOTChallenge GT Class 1, `visibility >= 0.10`, valid GT prioritized over ignore boxes, Hungarian bipartite matching (IoU >= 0.50), TwoStageByteTracker (`high=0.30, low=0.10, new=0.30, match=0.80, buffer=30, grace=1, frame_bounds=(1920, 1080)`).

| Metric | Baseline (1280px, conf 0.20) | Candidate (1920px, conf 0.20) | Delta (1920px vs 1280px) |
| :--- | :---: | :---: | :---: |
| **Detection Recall** | 0.4718 | **0.5705** | **+0.0987 (+20.9% rel)** |
| **Detection Precision** | **0.8732** | 0.8084 | -0.0648 (-7.4% rel) |
| **Detection AP50** | 0.4594 | **0.5498** | **+0.0904 (+19.7% rel)** |
| **Tracking MOTA** | 0.3895 | **0.4387** | **+0.0492 (+12.6% rel)** |
| **Tracking HOTA (50)** | 0.4731 | **0.4825** | +0.0094 |
| **Tracking IDF1** | 0.4752 | **0.4983** | +0.0231 |
| **ID Switches** | **184** | 292 | **+108 (+58.7% regression)** |
| **Tracking Count MAE** | 26.082 | **16.972** | **-9.110 (-34.9% err reduction)** |
| **Tracking Count RMSE** | 26.473 | **17.380** | **-9.093** |
| **Tracking Count Signed Bias**| -26.082 | **-16.972** | **+9.110 (under-count reduced)** |
| **CPU Inference Latency** | **10.35 FPS (96.6 ms)** | 4.52 FPS (221.2 ms) | **-5.83 FPS (~2.3x slower)** |
| **Per-Frame Records Saved** | 500 frames | 500 frames | Complete per-frame JSON records |

### 8.3 In-Domain Regression Check on MOT20-01 (Full 429 Frames)

| Metric | Baseline (1280px) | Candidate (1920px) | Delta | Regression / Trade-Off Note |
| :--- | :---: | :---: | :---: | :--- |
| **Recall** | 0.6515 | **0.7075** | **+0.0560** | Improved head/small pedestrian recall |
| **Precision** | **0.8229** | 0.7468 | -0.0761 | More borderline detections |
| **AP50** | 0.6346 | **0.6769** | **+0.0423** | +6.7% relative AP gain |
| **MOTA** | 0.5095 | **0.5207** | **+0.0112** | Modest overall tracking gain |
| **ID Switches** | **223** | 273 | **+50** | **Identity switch regression (+22.4%)** |
| **Tracking Count MAE** | 10.296 | **4.760** | **-5.536** | **-53.8% count error reduction** |
| **CPU Inference Latency** | **9.64 FPS (103.7 ms)** | 4.45 FPS (224.7 ms) | -5.19 FPS | 2.2x slower on CPU |

### 8.4 Sparse Control & Throughput Check on PETS09-S2L1 (Full 395 Frames vs 30-Frame Slice)

| Metric | Baseline (1280px) | Candidate (1920px) | Delta | Observation & Pitfall Analysis |
| :--- | :---: | :---: | :---: | :--- |
| **Detection Recall (395f)** | 0.9472 | 0.9476 | +0.0004 | **Zero meaningful recall gain on sparse scene** |
| **Detection AP50 (395f)** | **0.9103** | 0.9091 | -0.0012 | Slight AP drop due to oversized bounding boxes |
| **Tracking MOTA (395f)** | 0.8567 | 0.8585 | +0.0018 | Within statistical noise |
| **Tracking MAE (395f)** | 0.311 | **0.289** | -0.022 | Negligible absolute count shift |
| **CPU Inference Latency** | **8.12 FPS (123.2 ms)** | 3.24 FPS (308.6 ms) | **-4.88 FPS** | **60% throughput drop for no practical benefit** |
| **30-Frame Slice MOTA (401–430)**| 0.6944 | 0.7361 | +0.0417 | *Slice artifact: 30f sample suggested false MOTA gain* |
| **30-Frame Slice MAE (401–430)** | **0.033** | 0.067 | +0.034 | *Slice artifact: 30f sample suggested count degraded* |

### 8.5 Architectural Decision & Operational Recommendations
1. **Pipeline Integration Status:** `integrate_into_pipeline_now = False`. The 1920px configuration MUST NOT be made the hardcoded default in `CrowdFlowPipeline`.
2. **Trade-Off Assessment:**
   - **Advantage:** Native 1920px significantly improves dense-crowd head/body visibility, boosting MOT20-02 Peak recall by `+9.87%` and reducing tracking count MAE from `26.08` to `16.97` (-34.9%).
   - **Disadvantage 1 (ID Switches):** Higher density of small bounding boxes creates tracker confusion in dense clumps, causing a substantial jump in ID switches (`184 -> 292` on MOT20-02, `223 -> 273` on MOT20-01).
   - **Disadvantage 2 (Throughput Collapse):** On CPU execution, framerate collapses to 3.24–4.52 FPS (sub-real-time). Upscaling sparse 768x576 video (PETS09) to 1920px wastes 60% of compute budget with zero detection benefit (+0.0004 recall).
3. **Recommended Deployment Regime:**
   - Deploy 1920px **strictly as an opt-in or adaptive profile** when:
     - Hardware provides validated CUDA/GPU acceleration (inference time < 35 ms/frame).
     - Camera viewpoint is high-angle stationary CCTV overlooking dense plazas/stadiums (active pedestrian count > 30 persons or density proxy > 0.15).
   - Maintain 1280px (or native 640px) as standard edge/CPU configuration.

---

## 9. Final Forensic Acceptance Verdict

```
================================================================================
FINAL FORENSIC VERDICT: VERIFIED ON FULL EVALUATION
================================================================================
1. Contradiction Resolved: Prior 1920px claims were measured strictly on 30 frames (1501-1530).
2. Full 500-Frame Evaluation Completed: Executed across all 500 peak frames (1501-2000) of MOT20-02.
3. Performance Improvements Confirmed: Recall +0.0987, AP50 +0.0904, MOTA +0.0492, Trk MAE -9.110.
4. Regressions Honestly Disclosed: ID switches +108 (+58.7%), Precision -0.0648, CPU FPS -5.83 (collapse to 4.52 FPS).
5. Cross-Sequence Checked: Evaluated on MOT20-01 (429 frames) and PETS09 (395 frames).
6. Test Suite & Static Quality: 842 tests passing, 9 skipped deployment tests preserved, 0 Ruff errors.
7. Pipeline Integrity: 1920px held out as opt-in/GPU profile, not hardcoded into default pipeline.
================================================================================
```

---

## 10. Autonomous Dense-Crowd Intelligence Improvement Cycle

### 10.1 Density Model Integration & Comparative Benchmark
- **Weights Acquired:** Genuine CSRNet model trained on ShanghaiTech Part A (`models/density/csrnet_shanghaitech.pth`, SHA-256: `6d890bd6232e3b48e0e228525f22946d12fdbb102afc6487e6f6f899e2b70f45`).
- **Benchmark Evaluated (1,324 Frames Across 3 Sequences):**
  - **MOT20-02 Dense Peak (500 frames, Mean GT = 56.62):**
    - Locked Baseline (YOLO 1280px Track): MAE = 26.082, MAPE = 46.06%, Bias = -26.082
    - Candidate (YOLO 1920px Track): MAE = 16.972, MAPE = 30.32%, Bias = -16.972
    - CSRNet Standalone: MAE = **6.440**, MAPE = **11.36%**, Bias = -4.484 (**75.3% error reduction**)
    - Gated Density-Assisted Hybrid: MAE = **7.252**, MAPE = **12.91%**, Bias = -6.004 (**72.2% error reduction**)
  - **MOT20-01 Dense In-Domain (429 frames, Mean GT = 38.44):**
    - Locked Baseline (1280px): MAE = 10.296, MAPE = 26.63%
    - 1920px Track: MAE = 4.760, MAPE = 12.39%
    - CSRNet Standalone: MAE = 6.497, MAPE = 16.45%
    - Gated Hybrid: MAE = **6.515**, MAPE = **16.48%**
  - **PETS09-S2L1 Sparse Control (395 frames, Mean GT = 5.71):**
    - Baseline (1280px Track): MAE = 0.311, MAPE = 5.38%
    - CSRNet Standalone: MAE = 0.856, MAPE = 18.51% (background noise drift)
    - Gated Hybrid: MAE = **0.311**, MAPE = **5.38%** (Gating suppresses background noise; exact match to discrete tracking).
- **Production Integration:** Gated Density-Assisted Hybrid integrated cleanly with opt-in toggle `use_density_estimator=False` by default in `CrowdFlowPipeline` and exposed via `POST /inference`.
- **Verification Gates:** 842 passed, 9 skipped; Ruff 0 errors; Vitest 54 passed; TypeScript 0 errors; Vite build succeeded.

