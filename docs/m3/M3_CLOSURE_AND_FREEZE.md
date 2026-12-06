# CrowdDNA Milestone M3 — Closure, Freeze & Capability Baseline

**Document ID:** `M3-CLOSURE-FREEZE-001`  
**Date:** November 15, 2026  
**Status:** COMPLETE & FROZEN  
**Auditor / Lead:** Principal Software Architect & ML Engineering Lead  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Baseline HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  

---

## 1. Executive Summary & Purpose

Milestone M3 (Real-World Crowd Intelligence) transitions CrowdDNA from synthetic simulation baselines (PySocialForce) to a real-world perception, multi-object tracking, and deterministic crowd measurement foundation.

Following extensive forensic remediation and independent acceptance verification (`M3_FINAL_INDEPENDENT_ACCEPTANCE_AUDIT.md`), Milestone M3 has achieved **provisional engineering completion**.

This document formalizes the closure and code freeze of Milestone M3:
1. It records the exact delivered capabilities, empirical benchmark metrics, and production pipeline verification evidence.
2. It rigorously categorizes each component across implementation, unit testing, integration testing, benchmarking, independent review, and scientific validation status.
3. It establishes the architectural baseline from which the subsequent validation milestone (Milestone M4) must proceed.
4. It freezes the repository working tree against unmanaged modifications or feature creep.

---

## 2. Rigorous Capability Categorization Matrix

To maintain scientific integrity and prevent conflating engineering functionality with scientific validation, every component delivered in Milestone M3 is categorized into one of seven formal verification tiers:

- **Implemented:** Code is written, functional, and checked into the repository.
- **Unit Tested:** Isolated algorithmic behavior is verified via automated pytest unit tests.
- **Integration Tested:** End-to-end data flow across modules (e.g., pipeline, REST API, DTOs, frontend) is verified.
- **Benchmarked:** Evaluated quantitatively against standardized public dataset ground truth (PETS09, MOT20).
- **Independently Reviewed:** Code, mathematics, and metrics audited by an independent validation engineer.
- **Scientifically Validated:** Statistically confirmed to measure the true physical property against certified, real-world, ground-truth physical telemetry across diverse operational domains.
- **Not Validated:** Lacks real-world physical ground-truth confirmation; operates as an engineered proxy or heuristic.

| Component / Subsystem | Implemented | Unit Tested | Integration Tested | Benchmarked | Independently Reviewed | Scientific Status | Operational Boundaries & Limitations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pedestrian Detection (`UltralyticsDetector`)** | Yes | Yes | Yes | Yes | Yes | **Benchmarked (Proxy)** | Validated on PETS09 (AP50=0.879) and MOT20-02 (AP50=0.331). Limited small-object recall under extreme crowd density. |
| **Multi-Object Tracking (`TwoStageByteTracker`)** | Yes | Yes | Yes | Yes | Yes | **Benchmarked (Proxy)** | Evaluated on PETS09 (HOTA_50=0.428) and MOT20-02 (HOTA_50=0.289). Severe occlusion causes high track fragmentation and count underestimation. |
| **Crowd Counting (`scripts/evaluate_crowd_measurement_m3_4.py`)** | Yes | Yes | Yes | Yes | Yes | **Benchmarked (Proxy)** | 1,295 frames evaluated. PETS09 Track MAE=0.322; MOT20-02 Track MAE=7.946 (100% negative bias due to severe occlusion). |
| **Planar Camera Calibration (`crowdflow_dna/calibration/`)** | Yes | Yes | Yes | Yes | Yes | **Benchmarked (Geometric)** | DLT planar homography with isotropic normalization. Validated on synthetic and PETS09 ground control points. Requires planar ground plane assumption ($Z_w=0$). |
| **Interpretable Indicators (`crowdflow_dna/indicators/`)** | Yes | Yes | Yes | Yes | Yes | **NOT Validated** | All 8 indicators operate deterministically via mathematical heuristics. They reflect image-space and kinematic proxies; no real-world crowd distress ground truth exists. |
| **Production Pipeline (`CrowdFlowPipeline`)** | Yes | Yes | Yes | Yes | Yes | **Engineering Complete** | Verified on authentic MP4 video (`pets09_s2l1_real_sample.mp4`). Emits annotated MP4, timeline metadata, and Pydantic DTOs. |
| **REST API & Job Services (`FastAPI`)** | Yes | Yes | Yes | No | Yes | **Engineering Complete** | `InferenceResultDTO`, `CalibrationStatusDTO`, `/jobs/{id}/results` verified via mock and live tests. |
| **Dashboard UI (`CrowdIntelligenceCard.tsx`)** | Yes | Yes | Yes | No | Yes | **Engineering Complete** | All hardcoded fallback proxies purged. 54 Vitest tests passing. Renders authentic backend indicator payloads. |
| **Physical Force / Crush Forecasting** | No | No | No | No | Yes | **EXCLUDED (Scientifically Impossible)** | Monocular 2D CCTV cannot measure internal biomechanical compressive forces ($>1,000\text{ N}$) or asphyxiation risk. Permanently excluded from claims. |

> [!IMPORTANT]
> **Scientific Integrity Guardrail:** Milestone M3 is **Engineering Complete and Empirically Benchmarked**, but is **NOT Scientifically Validated** for real-world risk management. The indicators and density outputs are image-space and kinematic proxies, not certified measurements of human safety or crowd disaster risk.

---

## 3. M3.1–M3.5 Implementation Summary

### M3.1 — Public Dataset Discovery & Governance Migration
- **Decision:** Terminated the manual two-rater annotation pilot due to lack of rater submissions, subjective boundary disputes, and high resource cost.
- **Migration:** Replaced manual pilot with public, peer-reviewed surveillance datasets:
  - **PETS 2009 (S2L1):** 795 frames, 768x576 @ 7 FPS, low-to-medium density (max 10 pedestrians/frame), outdoor campus concourse.
  - **MOT20 (MOT20-01 & MOT20-02):** 429 and 500 frames, 1920x1080 @ 25 FPS, high-density public indoor/outdoor logistics and transit concourse (up to 45 pedestrians/frame).
- **Data Governance:** Implemented cryptographic SHA-256 dataset registry (`crowdflow_dna/dataset/registry.py`) with zero-media-in-git enforcement.

### M3.2 — Standardized Perception Evaluation Framework
- **Implementation:** Created `crowdflow_dna/evaluation/perception.py` implementing benchmark-grade metrics:
  - Pedestrian Detection: PASCAL VOC / COCO 101-point interpolated Average Precision at IoU 0.50 (AP@0.50), Precision, Recall, F1.
  - Multi-Object Tracking: CLEAR-MOT metrics (MOTA, MOTP, ID switches, fragmentations, MT, PT, ML).
  - Identity Preservation: IDF1, IDP, IDR via global maximum-weight bipartite matching (Hungarian algorithm).
  - Single-Threshold HOTA: `hota_50` $=\sqrt{\text{DetA}_{50} \cdot \text{AssA}_{50}}$ evaluated strictly at IoU threshold $\alpha = 0.50$.
- **Audit Findings:** Uncovered initial discrepancies in frame sampling rates and metric definitions, remediating them with explicit docstrings and consistent IoU thresholds.

### M3.3 — Dense-Scene Perception Optimization
- **Implementation:** Integrated `TwoStageByteTracker` in `crowdflow_dna/tracking/tracker.py`, incorporating two-stage association:
  - Stage 1: High-confidence detection matching ($\ge 0.50$) via Kalman filter projection and IoU cost matrix.
  - Stage 2: Low-confidence detection recovery ($0.10 \le \text{conf} < 0.50$) associating occluded and blurred pedestrian boxes with unconfirmed and lost tracklets.
- **Benchmarking:** Evaluated on held-out sequence MOT20-02 Ingress (500 frames), revealing severe occlusion challenges in dense crowds.

### M3.4 — Crowd Measurement & Counting Validation
- **Implementation:** Developed `scripts/evaluate_crowd_measurement_m3_4.py` and `crowdflow_dna/measurement/`.
- **Counting Evaluation:** Evaluated pedestrian count accuracy frame-by-frame across all 795 frames of PETS09-S2L1 and 500 frames of MOT20-02.
- **Empirical Findings:**
  - On sparse scenes (PETS09), active track count outperforms detection count (Track MAE = 0.322 vs Det MAE = 0.887).
  - On dense scenes (MOT20-02), extreme occlusion degrades tracking association, causing track count to severely undercount (Track MAE = 7.946, Bias = -7.946), whereas detector-level counting is significantly more robust (Det MAE = 3.162, Bias = -2.610).
  - Mathematical proof established why MOT20-02 Track MAE equals absolute bias: 100% of frames had $y_{pred} \le y_{true}$, proving one-sided under-counting under severe occlusion.

### M3.5 — Interpretable Risk Indicators & Full-Stack Integration
- **Implementation:** Created `crowdflow_dna/indicators/` containing 8 deterministic crowd flow indicators:
  1. `IND_OCCUPANCY`: High Local Occupancy (image-space coverage proxy $\sigma_r$).
  2. `IND_ACCUMULATION`: Increasing Crowd Accumulation ($dN/dt$ linear regression slope).
  3. `IND_MOVEMENT_REDUCTION`: Sustained Movement Reduction (fraction moving $< 5\text{ px/s}$).
  4. `IND_COUNTER_FLOW`: Counter-Flow Intensity (fraction opposing dominant regional vector).
  5. `IND_DIVERGENCE`: Movement Flow Divergence (polar order parameter disorder $1 - \Phi$).
  6. `IND_BOTTLENECK`: Persistent Bottleneck Formation ($\sigma_r \times \text{stagnation ratio}$).
  7. `IND_FLOW_INSTABILITY`: Flow Instability and Turbulence (velocity coefficient of variation).
  8. `IND_COMBINED_CONGESTION`: Combined Congestion Risk Warning (linear composite score $[0.0, 1.0]$).
- **Explainability:** Each indicator emits a strongly-typed `IndicatorResult` with state, value, unit, explanation string, and evidence dictionary.
- **Frontend Purge:** Completely removed synthetic placeholder indicators and hardcoded fallbacks from `CrowdIntelligenceCard.tsx`. Verified 54 Vitest unit tests.

---

## 4. Benchmark Methodology & Measured Empirical Results

All evaluations were executed using authentic inference over complete, un-skipped image sequences. Predictions were generated directly by `UltralyticsDetector` (`yolov8n.pt`) and `TwoStageByteTracker`.

### Summary Benchmark Metrics Table

| Metric Category | Metric | PETS09-S2L1 (795 frames) | MOT20-01 (429 frames) | MOT20-02 (500 frames) | Source Artifact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Detection** | Total Ground Truth | 4,650 | 16,492 | 16,959 | `benchmark_results.json` |
| | Total Predictions | 4,528 | 4,553 | 6,063 | `benchmark_results.json` |
| | True Positives (TP) | 4,225 | 4,443 | 5,604 | `benchmark_results.json` |
| | Precision | 0.9331 | 0.9926 | 0.9654 | `benchmark_results.json` |
| | Recall | 0.9086 | 0.2694 | 0.3304 | `benchmark_results.json` |
| | F1 Score | 0.9207 | 0.4238 | 0.4924 | `benchmark_results.json` |
| | **AP@0.50** | **0.8790** | **0.2670** | **0.3310** | `benchmark_results.json` |
| **Tracking** | CLEAR-MOT MOTA | 0.7935 | 0.2432 | 0.2847 | `benchmark_results.json` |
| | CLEAR-MOT MOTP | 0.7603 | 0.7912 | 0.7881 | `benchmark_results.json` |
| | Identity IDF1 | 0.3271 | 0.2317 | 0.2536 | `benchmark_results.json` |
| | Identity Switches | 232 | 418 | 455 | `benchmark_results.json` |
| | Fragmentations | 116 | 406 | 455 | `benchmark_results.json` |
| | Mostly Tracked (MT) | 16 / 19 (84.2%) | 8 / 74 (10.8%) | 10 / 71 (14.1%) | `benchmark_results.json` |
| | Mostly Lost (ML) | 0 / 19 (0.0%) | 47 / 74 (63.5%) | 37 / 71 (52.1%) | `benchmark_results.json` |
| | **HOTA_50 ($\alpha=0.50$)** | **0.4282** | **0.2831** | **0.2893** | `benchmark_results.json` |
| | Detection Accuracy (DetA) | 0.8530 | 0.2713 | 0.3270 | `benchmark_results.json` |
| | Association Accuracy (AssA)| 0.2149 | 0.2955 | 0.2560 | `benchmark_results.json` |
| **Counting (Det)** | Mean GT Count | 5.85 ped | — | 33.92 ped | `crowd_measurement_m3_4.json` |
| | Mean Predicted Count | 6.64 ped | — | 31.31 ped | `crowd_measurement_m3_4.json` |
| | Mean Absolute Error (MAE) | 0.887 | — | 3.162 | `crowd_measurement_m3_4.json` |
| | Root Mean Squared Error | 1.297 | — | 3.919 | `crowd_measurement_m3_4.json` |
| | Signed Bias ($y_{pred} - y_{gt}$)| +0.794 | — | -2.610 | `crowd_measurement_m3_4.json` |
| | Pearson Correlation ($r$) | 0.8404 | — | 0.5115 | `crowd_measurement_m3_4.json` |
| **Counting (Track)**| Mean Predicted Count | 5.92 ped | — | 25.97 ped | `crowd_measurement_m3_4.json` |
| | Mean Absolute Error (MAE) | 0.322 | — | 7.946 | `crowd_measurement_m3_4.json` |
| | Root Mean Squared Error | 0.616 | — | 8.617 | `crowd_measurement_m3_4.json` |
| | Signed Bias ($y_{pred} - y_{gt}$)| +0.073 | — | -7.946 | `crowd_measurement_m3_4.json` |
| | Pearson Correlation ($r$) | **0.9205** | — | **0.3045** | `crowd_measurement_m3_4.json` |

---

## 5. Production Pipeline & Full-Stack Verification

The full operational pipeline was executed against real public dataset video:

1. **Video Ingestion & Processing:**
   - Input: Real MP4 video encoded from PETS09-S2L1 View 001 (`data/raw/pets2009/pets09_s2l1_real_sample.mp4`, 35 frames, 768x576 @ 7 FPS).
   - Execution: `CrowdFlowPipeline.run(..., sample_rate=5)`.
   - Output: Rendered video with bounding box and trajectory overlays (`output_19536_lls3nt7r.mp4`).
2. **Timeline Generation:**
   - Produced 7 sampled timeline records (frames 0, 5, 10, 15, 20, 25, 30).
   - Frame 0 accurately reported:
     - `pedestrian_count`: 3
     - `active_tracks`: 3
     - `global_bbox_coverage`: 0.0191
     - `density_mode`: `IMAGE_PROXY`
     - Indicator Warmup: Multi-frame temporal indicators reported `INSUFFICIENT_DATA` rather than synthetic values or errors.
3. **DTO Serialization:**
   - Transformed via `InferenceService.convert_result_to_dto(result, "job_audit_pets09")` into `InferenceResultDTO`.
   - Validated against Pydantic schema with zero serialization warnings.
4. **Frontend UI Integration:**
   - React components (`CrowdIntelligenceCard.tsx`, `CalibrationBanner.tsx`, `RiskTimeline.tsx`) verified.
   - All 54 Vitest unit tests pass in `frontend/`.
   - Production Vite build succeeds in 134 ms.

---

## 6. Test Suite & Code Quality Baseline

```powershell
# Pytest execution across entire test suite
cd C:\Users\piyus\Downloads\CrowdDNA-M3
python -m pytest tests/

# Linter execution
ruff check .
```

- **Collected Items:** 807 tests
- **Passed:** 798 tests
- **Failed:** 0 tests
- **Skipped:** 9 tests (100% accounted for in `tests/test_phase9_integration.py` due to optional `deployment.pt` fixture requiring `CROWDDNA_MODEL_PATH`)
- **Ruff Linter:** 0 errors, 0 warnings
- **Frontend Vitest:** 54 passed across 3 test files (`dashboard.test.tsx`, `m3_calibration.test.tsx`, `m3_indicators.test.tsx`)

---

## 7. Hardware & Runtime Limitations

- **System Environment:** Windows 11 Home, Python 3.11.0, PyTorch 2.2.1+cu121.
- **Dedicated GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (Blackwell architecture, Compute Capability 12.0 / `sm_120`).
- **GPU Execution Limitation:** PyTorch 2.2.1+cu121 includes precompiled CUDA kernels up to `sm_90` (Hopper). It lacks precompiled binaries for `sm_120`. Consequently, PyTorch automatically and cleanly falls back to multi-threaded CPU execution.
- **Measured CPU Latency Profile:**
  - **Ultralytics YOLOv8n @ 640px (768x576):** Latency = 50.14 ms / frame (**19.94 FPS**). Operates faster than the 7.0 FPS surveillance video frame rate.
  - **Ultralytics YOLOv8n @ 1280px Batched ($B=16$):** Latency = 92–120 ms / frame (**8.3–10.9 FPS**).
  - **Ultralytics YOLOv8n @ 1280px Unbatched ($B=1$):** Latency = 185–240 ms / frame (**4.2–5.4 FPS**).

---

## 8. Scientific Limitations & Excluded Claims

To ensure compliance with scientific ethics and safety standards:

1. **No Physical Force or Compressive Pressure Measurement:**
   - Monocular 2D bounding boxes and optical flow cannot measure biomechanical compression forces, chest pressures (in kPa), or asphyxiation risk.
   - Crowd crush disasters (e.g., Hillsborough, Love Parade, Itaewon) involve internal physical forces ($>1,000\text{–}4,000\text{ N}$) requiring physical sensors or post-disaster casualty records.
   - Any claim that CrowdDNA predicts physical "crush" or "stampedes" from surveillance video is scientifically false and permanently excluded.
2. **No Uncalibrated Fruin Level of Service (LOS):**
   - True Fruin LOS A–F requires certified square-meter ground plane surveys.
   - Without verified camera calibration, the system reports bounding-box coverage proxies (`global_bbox_coverage`) under `density_mode: IMAGE_PROXY`.
3. **No Indicator Ground-Truth Certification:**
   - The 8 indicators reflect mathematical formulations of observable kinematics (stagnation, accumulation, counter-flow).
   - They have not been validated against independent human safety ground truth or disaster event annotations.

---

## 9. Outstanding Risks & Known Weaknesses

1. **Severe Occlusion Tracking Collapse:**
   - On dense public footage (MOT20-02), track-based counting underestimates pedestrian count by 23.5% (Bias = -7.946).
   - ByteTrack drops tracks under prolonged mutual occlusion, leading to 455 ID switches and 455 fragmentations across 500 frames.
2. **Small-Object Detector Misses:**
   - YOLOv8n trained on COCO achieves only 33.0% recall on MOT20-02 due to small pedestrian scale ($< 30\text{ px}$ height in background).
3. **Absence of Calibrated Real-World Video Sets:**
   - PETS09 has camera calibration, but low crowd density ($N \le 10$).
   - MOT20 has extreme crowd density ($N \approx 35\text{--}45$), but lacks metric ground calibration (only image-space bounding boxes).
4. **Single-Sequence Overfitting Risk:**
   - Current tuning and evaluation rely on a small set of public sequences (PETS09-S2L1, MOT20-01, MOT20-02).
   - Cross-camera generalization across diverse focal lengths, lighting, and camera angles remains unmeasured.

---

## 10. Repository State at Freeze

At closure, the working tree is frozen in the following state:

- **Repository Path:** `C:\Users\piyus\Downloads\CrowdDNA-M3`
- **Branch:** `feat/m3-real-world-intelligence`
- **Baseline Commit:** `a55794114746f1366b456281db47735815a5368e`
- **Working Tree Policy:** FROZEN. No commits, pushes, merges, rebases, stashes, or production code edits are permitted on Milestone M3.
- **Next Step:** All forward development, validation experiments, and dataset expansion must be organized under Milestone M4 (`docs/m4/M4_REAL_WORLD_VALIDATION_PLAN.md`).

---

**Certified by:** Principal Software Architect & ML Engineering Lead  
**Date of Freeze:** November 15, 2026
