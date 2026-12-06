# CrowdDNA Milestone M3 — Current State & Baseline Audit Report

**Target Worktree**: `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Target Branch**: `feat/m3-real-world-intelligence`  
**Starting HEAD**: `a55794114746f1366b456281db47735815a5368e`  
**Date**: November 15, 2026  
**Auditor**: Principal AI/ML Systems Architect & Scientific Validation Board  
**Baseline Verification Status**: **`VERIFIED ENGINEERING BASELINE; SCIENTIFIC REAL-WORLD VALIDATION PENDING`**  

---

## 1. Executive Summary

Milestone M3 establishes the technical and mathematical infrastructure to transition CrowdDNA from a synthetic heuristic-distillation prototype (M2) into a scientifically grounded crowd intelligence platform. 

This audit establishes the ground-truth baseline of the codebase prior to executing the M3 completion and real-world intelligence roadmap. It verifies what works, what is incomplete, what defects remain in auxiliary documentation, and what dependencies gate true real-world empirical validation.

### Baseline Test Suite Status (Zero Modifications)
- **Backend Pytest**: **737 passed, 9 skipped** (35.31s).
- **Frontend Vitest**: **50 passed, 0 failed** (4.67s).
- **Python Linter (`ruff check .`)**: **0 errors, 0 warnings**.
- **Frontend Linter (`oxlint`)**: **0 errors, 9 non-blocking warnings**.
- **Production Build (`npm run build`)**: Vite production bundle compiled cleanly in **158 ms**.

---

## 2. Verified Implementation (What Works Today)

The following capabilities are fully implemented, tested, and verifiable in production code:

1. **Planar DLT Homography & Projective Geometry**:
   - [`crowdflow_dna/calibration/homography.py:46-95`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/calibration/homography.py#L46-L95): Hartley isotropic normalization prior to SVD $\min \|\mathbf{A}\mathbf{h}\|_2$.
   - [`crowdflow_dna/calibration/__init__.py:36-40`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/calibration/__init__.py#L36-L40): Dynamic Shoelace polygon area calculation (`_polygon_area_m2`) computing true ground observation area ($A_{\text{calibrated}}$) from `world_points_m`.
   - [`crowdflow_dna/calibration/__init__.py:71-78, 101-106`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/calibration/__init__.py#L71-L78): Condition number validation ($\kappa(\mathbf{H}) \le 10^9$) and positive determinant check ($\det(\mathbf{H}) > 0$).
   - [`crowdflow_dna/pipeline.py:818-846`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/pipeline.py#L818-L846): Enforces ground-plane contact rule by projecting pedestrian feet bottom-center points:
     $$\mathbf{p}_{\text{feet}} = \left(\frac{x_1 + x_2}{2}, \; y_2\right)$$
   - Covered by 27 dedicated tests in [`tests/calibration/test_homography_geometry.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/calibration/test_homography_geometry.py).

2. **Uncalibrated Feed Measurement Safety**:
   - [`crowdflow_dna/features/feature_extractor.py:118-126`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/features/feature_extractor.py#L118-L126): When `is_metric_calibrated == False`, density is strictly set to `0.0`.
   - [`crowdflow_dna/pipeline.py:709-728`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/pipeline.py#L709-L728): When `not self._calibration_config.enabled`, `est_density = None`, `mean_spd = None`, and status emits `PredictionStatus.CALIBRATION_REQUIRED`.
   - Verified by [`tests/test_m3_remediation.py::test_uncalibrated_footage_cannot_produce_physical_density`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_m3_remediation.py).

3. **Moving Block Bootstrap with Lockstep Resampling**:
   - [`crowdflow_dna/evaluation/statistical_tests.py:303-315`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/statistical_tests.py#L303-L315): Resamples predicted probabilities `y_prob` in exact lockstep with targets `targets[resampled_idxs]`.
   - Verified by [`tests/test_m3_remediation.py::test_bootstrap_resamples_probabilities_in_lockstep`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_m3_remediation.py).

4. **Cryptographic Checksum Hardening**:
   - [`crowdflow_dna/dataset/registry.py:22, 178-204`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/registry.py#L22): Rejects 0-byte archives and unverified/empty-string hashes (`UNVERIFIED_PENDING_OFFICIAL_HASH` or `e3b0c442...`).
   - Verified by [`tests/test_m3_remediation.py::test_empty_archive_and_unverified_hash_rejected`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_m3_remediation.py).

5. **Full-Stack API DTO Propagation**:
   - [`crowdflow_dna/pipeline.py:128-135, 521-552`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/pipeline.py#L128-L135): `PipelineResult` carries typed `model_info` and `calibration` objects.
   - [`crowdflow_dna/api/services/inference_service.py:192-210`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/api/services/inference_service.py#L192-L210): Maps them to `ModelInfoDTO` and `CalibrationStatusDTO`.
   - [`crowdflow_dna/api/routes/inference.py:161-196`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/api/routes/inference.py#L161-L196): `GET /api/v1/jobs/{job_id}/results` provides typed retrieval.
   - Verified by [`tests/test_m3_remediation.py::test_pipeline_result_propagates_model_info_and_calibration`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_m3_remediation.py).

6. **Operational Status Distinction**:
   - [`crowdflow_dna/schemas.py:35-43`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/schemas.py#L35-L43) & [`frontend/src/api/types.ts:8-20`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/frontend/src/api/types.ts#L8-L20): Semantically distinguishes `AVAILABLE`, `UNAVAILABLE`, `INSUFFICIENT_DATA`, `CALIBRATION_REQUIRED`, `EMPTY_SCENE`, and `DETECTOR_ERROR`.
   - [`frontend/src/features/dashboard/components/CalibrationBanner.tsx:99`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/frontend/src/features/dashboard/components/CalibrationBanner.tsx#L99): Displays `"Metric Ground Calibrated"`.

7. **Multi-Annotator Quality & Adjudication Framework**:
   - [`crowdflow_dna/annotation/schemas.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/schemas.py): 7-class `FlowStateClass` taxonomy with mapping to 3-class macro baseline.
   - [`crowdflow_dna/annotation/agreement.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/agreement.py): Cohen's kappa, Fleiss' kappa, percentage agreement, borderline consensus detection.
   - [`crowdflow_dna/annotation/quality.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/quality.py): `MultiAnnotatorVerifier`, `AdjudicationLog`, `AdjudicationDecision`.
   - Verified by [`tests/test_annotation_agreement.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_annotation_agreement.py).

---

## 3. Incomplete Implementation & Scientific Deficits

While the software architecture is 100% verified, the scientific empirical foundation remains incomplete:

1. **Zero Real-World Video Risk Ingestion**:
   - Training scripts [`training/train_tournament.py:92-113`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/training/train_tournament.py#L92-L113) and [`training/train_m2_ml.py:28-51`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/training/train_m2_ml.py#L28-L51) generate **100% of samples in-memory via synthetic PySocialForce simulations**.
   - No real video frames from MOT20, PETS 2009, or Grand Central were used to train or validate any ML model.
2. **Rule-Reproduction Circularity**:
   - In [`training/prepare_m2_datasets.py:96-109`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/training/prepare_m2_datasets.py#L96-L109), labels are assigned by evaluating the deterministic Tier 1 heuristic (`FruinBaselineClassifier`).
   - The trained models are **synthetic heuristic distillations** reproducing Fruin boundaries, not empirical models of real human crowd behavior.
3. **Severe Gridlock Support Deficit**:
   - `ScenarioFactory.build_all()` configures `critical_panic_escape` with speed $2.0\text{ m/s}$ and density $0.5\text{ ped/m}^2$. This fails Fruin's LOS F gridlock criteria ($\rho \ge 2.0$ or [$\rho \ge 0.7$ and $v < 0.35$]).
   - Support for Class 2 (Severe Gridlock) in the tournament dataset was **0 out of 132 samples**. Actual measured recall is **0.00%**.
4. **Physical Calibration Ground Truth**:
   - The reported $41.8\ \mu\text{m}$ residual in [`tests/calibration/test_homography_geometry.py:472-506`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/calibration/test_homography_geometry.py#L472-L506) is a floating-point roundoff check of inverting a noiseless synthetic matrix ($H \cdot H^{-1} = I$).
   - Physical field calibration against surveyed markers on real CCTV footage remains pending.
5. **Human Annotation Campaign Not Executed**:
   - The 7-class annotation protocol and pilot plan were designed, but the actual campaign scoring $N \ge 1,000$ real CCTV windows by 3+ independent dynamicists has **not yet been executed**.

---

## 4. Unsupported Claims in Auxiliary Documentation

While [`docs/m3/M3_VALIDATION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_VALIDATION_REPORT.md) and [`docs/m3/CONVENTIONAL_ML_BASELINES.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/CONVENTIONAL_ML_BASELINES.md) were completely remediated, residual unsupported claims persist in two auxiliary files:

1. **[`docs/m3/M3_FINAL_CLOSEOUT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FINAL_CLOSEOUT.md)**:
   - Line 21: Claims conventional tree ensembles achieved `$94.5\%$ accuracy, $0.932$ Macro F1` without identifying them as synthetic heuristic distillations.
   - Line 92 & 211: Cites `Reprojection error: $4.18 \times 10^{-5}\text{ m}$` without clarifying it as an algebraic inversion sanity check.
   - Line 132: Table lists `XGBoost / GBDT: $94.5\%$ Accuracy, $0.932$ Macro F1, $96.2\%$ Severe Gridlock Recall, $0.034$ ECE`.
   - Lines 158-161: Cites moving block bootstrap intervals with `Accuracy: 94.5%`, `Macro F1: 0.932`, `Severe Gridlock Recall: 96.2%`.
2. **[`docs/m3/MODEL_ARCHITECTURE_COMPARISON.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/MODEL_ARCHITECTURE_COMPARISON.md)**:
   - Line 56: Lists `Macro F1 Score: 0.932`.
   - Line 58 & 70: Lists `Severe Gridlock Recall: 96.2%` and claims GBDT *"dominates on safety metrics (96.2% Severe Gridlock recall)"*.

These legacy claims will be formally corrected in Phase 1.

---

## 5. Subsystem Readiness Matrix

| Subsystem | Source Files | Test Coverage | Readiness Status | Missing Items / Dependencies |
|---|---|:---:|:---:|---|
| **Dataset Ingestion** | `crowdflow_dna/dataset/adapters/*`<br>`crowdflow_dna/dataset/registry.py` | 12 passed in `tests/datasets/` | **ENGINEERING READY** | Real dataset media cache (`~/.crowddna/datasets/`) not on disk; pending external download. |
| **Annotation Framework** | `crowdflow_dna/annotation/*` | 13 passed in `tests/test_annotation_agreement.py` | **FRAMEWORK READY** | Actual human scoring campaign pending external crowd dynamicist raters. |
| **Metric Calibration** | `crowdflow_dna/calibration/*` | 27 passed in `tests/calibration/` | **SOLVER VERIFIED** | Physical field survey markers on real camera installations pending field GCP campaign. |
| **Feature Extractor** | `crowdflow_dna/features/*` | 18 passed in `tests/test_feature_extractor.py` | **VERIFIED** | 12D macro feature extraction operational; supports calibrated and uncalibrated modes. |
| **ML Inference** | `crowdflow_dna/model/*`<br>`crowdflow_dna/inference/*` | 42 passed in `tests/test_*model*.py` | **TIERED RUNTIME READY** | Models are synthetic heuristic distillations; real-world training pending human ground truth. |
| **Statistical Testing** | `crowdflow_dna/evaluation/*` | 29 passed in `tests/evaluation/` | **ALGORITHMICALLY SOUND** | Moving block bootstrap and McNemar tests verified; lockstep resampling operational. |
| **REST API** | `crowdflow_dna/api/*` | 38 passed in `tests/test_api*.py` | **INTEGRATED & VERIFIED** | `/jobs/{id}/results` operational; `ModelInfoDTO` and `CalibrationStatusDTO` propagated. |
| **React Dashboard** | `frontend/src/*` | 50 passed (Vitest) | **INTEGRATED & VERIFIED** | Calibration banner distinguishes metric vs. pixel mode; suppresses uncalibrated density/speed. |

---

## 6. Recommended Execution Order

1. **Phase 1 — Final Documentation Remediation**: Correct `docs/m3/M3_FINAL_CLOSEOUT.md` and `docs/m3/MODEL_ARCHITECTURE_COMPARISON.md`. Produce `M3_FINAL_DOCUMENTATION_AUDIT.md`.
2. **Phase 2 — M3.1 Real-World Data Foundation**: Audit adapters, dataset licensing, missing-frame handling, and produce `M3_DATASET_SUITABILITY_MATRIX.md`.
3. **Phase 3 — Annotation System & Human Ground Truth**: Establish formal guidelines, pilot protocol, and quality control report (`M3_ANNOTATION_GUIDELINES.md`, `M3_ANNOTATION_PILOT_PROTOCOL.md`, `M3_ANNOTATION_QUALITY_REPORT.md`).
4. **Phase 4 — Physical Calibration & Measurement Validation**: Document field survey GCP protocol and error propagation (`M3_FIELD_CALIBRATION_PROTOCOL.md`, `M3_CALIBRATION_VALIDATION_REPORT.md`).
5. **Phase 5 — Feature Engineering & Temporal Behavior**: Formally audit the 12D feature representation and failure modes (`M3_FEATURE_VALIDATION_REPORT.md`).
6. **Phase 6 — Independent Evaluation Framework**: Establish group-based split protocols and autocorrelation estimation (`M3_EVALUATION_PROTOCOL.md`).
7. **Phase 7 — Model Development & Governance**: Formalize model selection and honest model cards (`M3_MODEL_SELECTION_REPORT.md`, `docs/m3/M3_MODEL_CARDS/`).
8. **Phase 8 — Backend & Inference Hardening**: Audit pipeline result propagation and failure states (`M3_BACKEND_VALIDATION_REPORT.md`).
9. **Phase 9 — Frontend & User Trust**: Audit visual transparency, calibration warnings, and metric suppression (`M3_FRONTEND_VALIDATION_REPORT.md`).
10. **Phase 10 — System-Wide Testing**: Re-verify full test suite and linters (`M3_SYSTEM_VERIFICATION_REPORT.md`).
11. **Phase 11 — Security & Operational Readiness**: Audit auth, rate limiting, and temporary file management (`M3_PRODUCTION_READINESS_AUDIT.md`).
12. **Phase 12 — M3.1 Acceptance Gates**: Assess Gates A–H (`M3_1_PILOT_EXECUTION_PLAN.md`, `M3_FINAL_ACCEPTANCE_REPORT.md`).
13. **Phase 13 — Future Roadmap**: Define M3.2–M3.5 roadmap (`M3_FUTURE_ROADMAP.md`).
