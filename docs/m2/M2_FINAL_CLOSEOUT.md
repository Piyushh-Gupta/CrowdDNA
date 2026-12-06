# Milestone M2 — Final Engineering Closeout & Baseline Freeze Report

## 1. Executive Summary & Freeze Declaration

- **Milestone Designation**: Milestone M2 — Real Risk Intelligence & Model Validation
- **Status**: **FROZEN & FORMALLY CLOSED**
- **Repository Worktree**: `C:\Users\piyus\Downloads\CrowdDNA-M2`
- **Active Branch**: `feat/m2-real-risk-intelligence` (tracking `origin/develop` at commit `a557941`)
- **Evaluation Paradigm**: **Synthetic Heuristic-Distillation Baseline**

> [!IMPORTANT]
> **Synthetic-Only Validation Declaration**:
> Milestone M2 transitions CrowdDNA from a non-operational dummy pipeline (`predictions: []`) to an active, physically grounded macroscopic prediction engine. All empirical baseline models (`models/crowddna_rf_v1.joblib`) and evaluation metrics in M2 are strictly trained and validated on synthetic multi-agent crowd simulations generated via PySocialForce with rule-derived Fruin Level of Service (LOS) labels. 
> 
> The M2 system provides **no independently validated real-world risk prediction** and **no validated crowd-crush or stampede forecasting**. It operates exclusively as a macroscopic scene-level flow state classifier.

---

## 2. Final M2 Scope & Architectural Capabilities

Milestone M2 establishes the following operational capabilities:

1. **Macroscopic Scene-Level Prediction**:
   - Evaluates sliding temporal windows ($W = 10$ frames) of pedestrian bounding boxes and trajectories.
   - Emits exactly one macroscopic flow regime assessment for the active camera field of view (`region_id = 0`, `scope = PredictionScope.SCENE`).
   - Pedestrian bounding boxes display track-specific persistent IDs while reflecting global scene flow risk color (Green = Safe, Amber = Congesting, Red = Severe Gridlock).
2. **Tiered Inference Hierarchy & Rule-Based Fallback**:
   - **Tier 1 (Physics Rule Engine)**: `FruinBaselineClassifier` maps calibrated physical density ($\text{ped/m}^2$) and flow speed ($\text{m/s}$) directly to Fruin LOS standards. Zero training required; runs in $< 0.15\text{ ms}$.
   - **Tier 2 (Engineered Feature ML)**: `ConventionalCrowdClassifier` (Random Forest, 100 estimators, max depth 8) operating on a 12-dimensional summary feature vector extracted from tracking graphs. Verified inference latency $0.82\text{ ms}$.
   - **Tier 3 (Spatiotemporal GNN)**: `InferenceRuntime` supporting GATv2+GRU models via TorchScript and ONNX. Structurally verified and loadable, retained as experimental research.
   - **Guaranteed Fallback**: If model weights are missing or corrupt, `InferenceRuntime` immediately falls back to `RuleBaselineBackend` (Tier 1), eliminating dummy mode across all environments.
3. **Calibration-Dependent Physical Measurements**:
   - Full perspective homography transformation ($H$) maps pixel coordinates to physical ground-plane coordinates.
   - When calibrated (`is_metric_calibrated = True`), continuous physical density ($\text{ped/m}^2$) and flow speed ($\text{m/s}$) are extracted and forwarded to models and API responses.
   - When uncalibrated (`is_metric_calibrated = False`), the pipeline emits `status = PredictionStatus.CALIBRATION_REQUIRED`, sets physical density and speed to `None`, and falls back to pedestrian count proxies rather than passing raw unscaled pixel coordinates to metric ML models.
4. **Empty Scene & Warm-up Differentiation**:
   - Distinguishes initial buffer accumulation (`PredictionStatus.INSUFFICIENT_DATA`), unconfigured/failed models (`UNAVAILABLE`), uncalibrated feeds (`CALIBRATION_REQUIRED`), and observed empty frames.
   - An observed frame with zero active pedestrians in a warm buffer explicitly returns `Safe` (confidence $1.0$, density $0.0\text{ ped/m}^2$, speed $0.0\text{ m/s}$, status `AVAILABLE`), preventing false congestion alerts during lulls in activity.
5. **Intra-Sequence Temporal Stability**:
   - Temporal prediction flicker is evaluated strictly within contiguous frames of independent simulation episodes. Boundary transitions across distinct video sequences are excluded, verifying low prediction flicker ($\le 2.1\%$).

---

## 3. Verified Remediation Audit Summary

All critical (P0), high-priority (P1), and medium-priority (P2) remediation items identified during the independent M2 audit have been verified:

| Fix ID | Target Component | File Location | Verified Remediation |
|---|---|---|---|
| **P0-1** | Calibration Context Propagation | `crowdflow_dna/model/baseline_rules.py`<br>`crowdflow_dna/model/baseline_ml.py`<br>`crowdflow_dna/inference/runtime.py`<br>`crowdflow_dna/pipeline.py` | Propagated `is_metric_calibrated` across runtime, sequence buffer, models, and pipeline. Uncalibrated videos emit `CALIBRATION_REQUIRED` and fall back to count proxies without feeding raw pixels to metric Random Forest. |
| **P0-2** | Fruin Severe-Gridlock Rule Defect | `crowdflow_dna/model/baseline_rules.py` | Severed invalid low-speed trigger at low density. Low-density pausing pedestrians ($0.2\text{ ped/m}^2, 0.1\text{ m/s}$) strictly evaluate to Safe (LOS A). High-density stationary jams ($2.5\text{ ped/m}^2, 0.1\text{ m/s}$) evaluate to Severe Gridlock (LOS F). |
| **P1-1** | Scene vs. Region Representation | `crowdflow_dna/pipeline.py`<br>`crowdflow_dna/rendering/video_renderer.py`<br>`frontend/src/features/dashboard/components/RegionRiskBreakdown.tsx` | Emits single macroscopic scene prediction (`region_id = 0`, `scope = SCENE`). UI renders dedicated "Macroscopic Scene Assessment" card with physical density and speed metrics. Preserves regional grid when `scope = REGION`. |
| **P1-2** | Empty-Scene Disambiguation | `crowdflow_dna/model/baseline_rules.py`<br>`crowdflow_dna/pipeline.py` | Zero-pedestrian frames in warm buffers return Safe (conf 1.0, density 0.0). Not confused with pipeline failures or buffer warm-up. |
| **P2-1** | Rule-Based Production Fallback | `crowdflow_dna/inference/runtime.py`<br>`crowdflow_dna/api/services/inference_service.py` | Implemented `RuleBaselineBackend` wrapping `FruinBaselineClassifier`. Default fallback activates if `models/crowddna_rf_v1.joblib` is absent. |
| **Phase C** | Boundary Flicker Calculation | `training/evaluation_framework.py` | Grouped transitions by sequence ID; transitions across independent simulation episodes are excluded from temporal flicker metrics. |
| **Phase E** | Documentation Consistency | `docs/m2/M2_VALIDATION_REPORT.md`<br>`docs/PROJECT_STATUS.md`<br>`PROJECT_STATUS.md` | Removed misleading claims of real-world ground truth and unverified deep learning benchmarks. Documented synthetic heuristic-distillation baseline. |

---

## 4. Verification Evidence & Quality Gates

The stabilized M2 codebase satisfies 100% of repository quality and verification gates:

### 4.1 Backend Test Suite (Python 3.11 / Pytest)
- **Targeted M2 Tests**: `pytest tests/test_baseline_rules.py tests/test_m2_integration.py tests/test_evaluation_framework.py tests/test_baseline_ml.py tests/test_feature_extractor.py tests/test_m2_dataset_splits.py tests/test_prediction_contract.py`
  - **41 passed, 0 failed in 2.94s**
- **Complete Test Suite**: `pytest tests/`
  - **637 passed, 9 skipped, 0 failed in 24.83s**
- **Code Linter**: `ruff check crowdflow_dna tests training`
  - **Passed (0 errors, 0 warnings)**

### 4.2 Frontend Verification Suite (TypeScript / React)
- **Vitest Unit & Integration**: `npm test -- --run`
  - **47 passed, 0 failed across 4 test suites in 3.58s**
- **TypeScript Production Build**: `npm run build` (`tsc -b && vite build`)
  - **Completed in 131ms, 0 type errors**
- **Oxlint Code Quality**: `npm run lint`
  - **0 errors**

---

## 5. Known Limitations & Outstanding Technical Debt

1. **Synthetic Heuristic Distillation**:
   The Random Forest model (`models/crowddna_rf_v1.joblib`) was trained on synthetic PySocialForce crowd simulations labeled via Fruin Level of Service physical criteria. It is a heuristic-distillation baseline, not an independently validated predictor of human crowd behavior under real-world psychological or structural stress.
2. **Macroscopic Scope Only**:
   Predictions in M2 represent a macroscopic assessment of the entire camera field of view (`scope = SCENE`). Spatial micro-region segmentation and multi-zone hazard boundaries require multi-camera or camera-zoned deployments (deferred to M3/M4).
3. **Monocular Limitation**:
   Surveillance cameras cannot measure internal compressive forces ($> 1\text{--}4\text{ kN/m}$) or asphyxiation risk. CrowdDNA explicitly rejects speculative crowd-crush prediction.
4. **Calibration Dependency**:
   Physical density ($\text{ped/m}^2$) and physical speed ($\text{m/s}$) require a verified perspective calibration homography ($H$). In uncalibrated mode, the system provides only pedestrian count proxies.

---

## 6. Git State & Worktree Safety Verification

- **Current Worktree**: `C:\Users\piyus\Downloads\CrowdDNA-M2`
- **Current Branch**: `feat/m2-real-risk-intelligence`
- **Base Ancestry**: Strictly based on `origin/develop` at commit `a557941`.
- **Worktree Isolation**: Confirmed that the primary worktree `C:\Users\piyus\Downloads\CrowdDNA` and all other sibling worktrees (`CrowdDNA-Frontend`, `CrowdDNA-API`, etc.) were **never accessed or modified**.
- **No Unauthorized Git Mutations**: No commits, pushes, pull requests, merges, stashes, resets, or branch deletions were executed. All changes reside cleanly in the M2 working tree.
