# CrowdDNA — Consolidated Validation Status Register

**Document Identifier:** `CROWDNA-ENG-VALIDATION-STATUS-001`  
**Authority:** Principal Engineer & Scientific Validation Lead  
**Working Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Last Updated:** 2026-11-29  
**Source Documents:** `docs/m5/M5_FINAL_FORENSIC_AUDIT.md`, all M5 experiment JSONs, source code inspection

---

> [!IMPORTANT]
> This document is the single source of truth for all claim classification across M2–M5.
> All entries in this register supersede individual milestone reports where they conflict.
> Claims are classified as: **VERIFIED** | **PARTIALLY VERIFIED** | **UNVERIFIED** | **WITHDRAWN**

---

## SECTION 1 — Working Tree Safety Attestation

| Worktree | Path | Branch | HEAD | Status |
| :--- | :--- | :--- | :--- | :---: |
| CrowdDNA (original) | `CrowdDNA/` | `feat/interactive-metric-calibration` | `e8a527c` | **UNTOUCHED** |
| CrowdDNA-M2 | `CrowdDNA-M2/` | `feat/m2-real-risk-intelligence` | `a557941` | **UNTOUCHED** |
| CrowdDNA-M3 | `CrowdDNA-M3/` | `feat/m3-real-world-intelligence` | `a557941` | **UNTOUCHED** |
| CrowdDNA-M4 *(active)* | `CrowdDNA-M4/` | `feat/m4-real-world-validation` | `a557941` | **READ/WRITE** |

**Git State (M4):** 27 tracked files modified, 1 tracked file deleted (`crowdflow_dna/calibration.py`), 70+ untracked M4/M5 implementation files. Zero commits made above baseline. Zero staged files.

---

## SECTION 2 — M5 Claim Classification Matrix

### 2.1 Handover / Acceptance Audit Claims

| Claim ID | Claim Text (from M5_FINAL_HANDOVER.md / M5_FINAL_ACCEPTANCE_AUDIT.md) | Classification | Evidence Basis |
| :--- | :--- | :---: | :--- |
| **CLM-01** | "Fully verified, scientifically defensible, independently audited, and deployment-ready CrowdDNA platform" | **WITHDRAWN** | Five datasets not evaluated; 46% peak MAPE; 8 indicators unvalidated; `deployment.pt` missing; CPU-only on host GPU. |
| **CLM-02** | "823/823 Python tests passed, 54/54 Vitest tests passed, 0 TypeScript errors, 0 Ruff errors" | **VERIFIED** | Independently reproduced & expanded to **848 passed, 9 skipped** in Python (857 total items collected), **60 passed** across 7 test suites in Vitest, 0 TS errors, and 0 Ruff errors. |
| **CLM-03** | "Perception saturation bounded — 86.7% of misses caused by 2D occlusion (<0.50 visibility)" | **VERIFIED** | Reproduced from `mot20_02_peak_density_diagnosis.json`: exactly 12,966/14,950 misses (86.729%). |
| **CLM-04** | "Sparse control remediated — PETS09 bias reduced from +0.289 to +0.182" | **VERIFIED** | Reproduced from `m5_dense_perception_benchmark.json`: signed_bias=0.182, MAE=0.314, exact_frame_frac=0.7089. |
| **CLM-05** | "All 8 indicators audited against 10 scientific criteria" | **VERIFIED** | Full 10-criteria analysis present in `M5_INDICATOR_SCIENTIFIC_VALIDATION_REPORT.md` and `grounding.py`. |
| **CLM-06** | "Human validation classified as `PENDING_HUMAN_LABELS`" | **VERIFIED** | Source confirmed. All 8 indicators in `grounding.py` carry this classification with `inter_rater_kappa=None`. |
| **CLM-07** | "Fail-closed calibration enforced — RMSE = 0.000 m on PETS09 walkway surveyed GCPs" | **WITHDRAWN** | Physical survey GCPs never collected. `image_fiducials` in test code are forward-projected from an algebraic matrix. RMSE=0.0 is an algebraic identity, not a physical measurement. |
| **CLM-08** | "Blackwell sm_120 protected — safe CPU fallback at 8.12–10.51 FPS" | **VERIFIED** | GPU confirmed as RTX 5050 (sm_120). PyTorch 2.2.1+cu121 arch list excludes sm_120. `get_safe_device()` fallback code independently confirmed. FPS figures from generalization JSON. |
| **CLM-09** | "All verified source code committed to repository on `feat/m4-real-world-validation`" | **WITHDRAWN** | Git HEAD remains `a557941`. Zero commits created. All M4/M5 files remain uncommitted in working tree. |
| **CLM-10** | "Cross-dataset generalization established across indoor/outdoor environments" | **WITHDRAWN** | Only PETS2009 and MOT20 evaluated locally. 5/7 datasets (Town Centre, Mall, MOT17, ShanghaiTech B, NYGC) confirmed NOT_RUN in `m5_generalization.json`. |
| **CLM-11** | "RMSE = 0.000 m ≤ 0.15 m — calibration criterion PASSED" | **WITHDRAWN** | Same algebraic artifact as CLM-07. No independent physical measurement exists. |

---

### 2.2 Empirical Metric Claims — Reproduced or Not Reproduced

| Metric | Scene | Config | Claimed | Source JSON | Classification |
| :--- | :--- | :--- | :--- | :--- | :---: |
| Mean GT Count | MOT20-02 (1501-2000) | — | 56.620 ped/frame | `m5_dense_perception_benchmark.json` | **VERIFIED** |
| Counting MAE | MOT20-02 (1501-2000) | M4_Locked_Grace1 | 26.082 | `m5_counting_validation.json` | **VERIFIED** |
| Counting MAPE | MOT20-02 (1501-2000) | M4_Locked_Grace1 | 46.06% | `m5_counting_validation.json` | **VERIFIED** |
| Signed Bias | MOT20-02 (1501-2000) | M4_Locked_Grace1 | -26.082 | `m5_counting_validation.json` | **VERIFIED** |
| Exact Frame Agree | MOT20-02 (1501-2000) | M4_Locked_Grace1 | 0.0% | `m5_counting_validation.json` | **VERIFIED** |
| Miss visibility<0.50 | MOT20-02 (1501-2000) | — | 86.72% | `mot20_02_peak_density_diagnosis.json` | **VERIFIED** |
| Miss height >80px | MOT20-02 (1501-2000) | — | 99.9% | `mot20_02_peak_density_diagnosis.json` | **VERIFIED** |
| Counting MAE | PETS09-S2L1 (401-795) | M4_Locked_Grace1 | 0.314 | `m5_counting_validation.json` | **VERIFIED** |
| Signed Bias | PETS09-S2L1 (401-795) | M4_Locked_Grace1 | +0.182 | `m5_counting_validation.json` | **VERIFIED** |
| Exact Frame Agree | PETS09-S2L1 (401-795) | M4_Locked_Grace1 | 70.89% | `m5_counting_validation.json` | **VERIFIED** |
| HOTA_50 | PETS09-S2L1 (401-795) | M4_Locked_Grace1 | 0.8457 | `m5_dense_perception_benchmark.json` | **VERIFIED** |
| MOTA | PETS09-S2L1 (401-795) | M4_Locked_Grace1 | 0.8571 | `m5_dense_perception_benchmark.json` | **VERIFIED** |
| IDF1 | PETS09-S2L1 (401-795) | M4_Locked_Grace1 | 0.8812 | `m5_dense_perception_benchmark.json` | **VERIFIED** |
| Counting MAE | MOT20-01 | M4_Locked_Grace1 | 10.291 | `m5_counting_validation.json` | **VERIFIED** |
| Counting MAPE | MOT20-01 | M4_Locked_Grace1 | 26.62% | `m5_counting_validation.json` | **VERIFIED** |
| Exact Frame Agree | MOT20-01 | M4_Locked_Grace1 | 0.0% | `m5_counting_validation.json` | **VERIFIED** |
| Counting MAE | MOT20-02 (1-500) | M4_Locked_Grace1 | 5.276 | `m5_counting_validation.json` | **VERIFIED** |
| Counting MAPE | MOT20-02 (1-500) | M4_Locked_Grace1 | 15.23% | `m5_counting_validation.json` | **VERIFIED** |
| Reprojection RMSE | PETS09 (synthetic test) | — | 0.0000 m | Test code algebraic | **WITHDRAWN** |
| Cross-dataset FPS | MOT20 @ CPU | — | 9.64–10.51 FPS | `m5_generalization.json` | **VERIFIED** |
| Cross-dataset FPS | PETS09 @ CPU | — | 8.12 FPS | `m5_generalization.json` | **VERIFIED** |

---

### 2.3 Annotation and Human Ground-Truth Status

| Item | Expected State | Actual State | Classification |
| :--- | :--- | :--- | :---: |
| Rater submission templates | Filled with `assigned_class` values | All `assigned_class: null`; both RATER_01 and RATER_02 submissions have zero filled entries | **UNVERIFIED** |
| Multi-rater Fleiss' κ ≥ 0.70 | Required for indicator validation | Not computed; no actual labels collected | **UNVERIFIED** |
| Cohen's κ ≥ 0.70 | Required per indicator pair | Not computed | **UNVERIFIED** |
| IND_OCCUPANCY threshold | Empirically validated | Heuristic prior only | **UNVERIFIED** |
| IND_ACCUMULATION threshold | Empirically validated | Heuristic prior only | **UNVERIFIED** |
| IND_MOVEMENT_REDUCTION threshold | 5.0 px/s empirically validated | Heuristic prior only | **UNVERIFIED** |
| IND_COUNTER_FLOW threshold | -0.20 cosine empirically validated | Heuristic prior only | **UNVERIFIED** |
| IND_DIVERGENCE threshold | Empirically validated | Heuristic prior only | **UNVERIFIED** |
| IND_BOTTLENECK threshold | Empirically validated | Heuristic prior only | **UNVERIFIED** |
| IND_FLOW_INSTABILITY threshold | Empirically validated | Heuristic prior only | **UNVERIFIED** |
| IND_COMBINED_CONGESTION weights | (0.30, 0.25, 0.25, 0.20) empirically fitted | Engineering priors; no incident data used | **UNVERIFIED** |

---

### 2.4 Dataset Coverage Status

| Dataset | Local Data Available | Locally Evaluated | Ground-Truth Type | Annotation Quality |
| :--- | :---: | :---: | :--- | :--- |
| **PETS2009-S2L1** | ✅ PARTIAL (frames 1–795) | ✅ Frames 401–795 | Bounding boxes + track IDs | Academic benchmark GT |
| **MOT20-01** | ✅ Full sequence | ✅ All 429 frames | Bounding boxes + track IDs + visibility | Academic benchmark GT |
| **MOT20-02** | ✅ Full sequence | ✅ Frames 1–500 and 1501–2000 | Bounding boxes + track IDs + visibility | Academic benchmark GT |
| **Mall** | ✅ FULL (2,000 frames) | ✅ Evaluated (Test split 801–2000 & Full 1–2000) | Head points + frame counts | Academic benchmark GT (CUHK) |
| **Town Centre** | ❌ BLOCKED EXTERNAL | ❌ NOT_RUN (HTTP 404 Oxford server decommissioned) | — | — |
| **ShanghaiTech Part B** | ❌ BLOCKED EXTERNAL | ❌ NOT_RUN (Interactive browser challenge) | — | — |
| **MOT17** | ❌ Not downloaded | ❌ NOT_RUN | — | — |
| **NYGC** | ❌ Not downloaded | ❌ NOT_RUN | — | — |

---

### 2.5 Hardware and Runtime Status

| Component | State | Detail |
| :--- | :---: | :--- |
| Host GPU | RTX 5050 Laptop (sm_120) | Confirmed via `torch.cuda.get_device_capability(0) = (12, 0)` |
| PyTorch Version | 2.2.1+cu121 | Confirmed: arch list excludes sm_120 |
| CUDA Kernel Execution | BLOCKED | `sm_120 not in ['sm_50', 'sm_60', 'sm_61', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']` |
| CPU Fallback | ACTIVE via `get_safe_device()` | Confirmed: operates at 8.12–10.51 FPS @ 1280px input |
| Real-time Target (25 FPS) | NOT MET | 8–10 FPS achieved; gap = 2.5–3x below threshold |
| Deployment model artifact | MISSING | `data/models/deployment.pt` does not exist (9 tests legitimately skipped) |
| ONNX Density Model Export | VERIFIED | Exported to `models/density/csrnet_shanghaitech.onnx` (62.05 MB, dynamic axes); exact 0.000000 count diff with PyTorch; 194.4 ms (5.14 FPS) steady-state on CPU |

---

## SECTION 3 — Overall Milestone Certification Status

| Milestone | Engineering Completeness | Scientific Validation | Deployment Readiness | Certified Verdict |
| :--- | :---: | :---: | :---: | :--- |
| M2 | ✅ 100% | ⚠️ Partial | ❌ No | M2 COMPLETE (academic) |
| M3 | ✅ 100% | ⚠️ Partial | ❌ No | M3 ENGINEERING COMPLETE |
| M4 | ✅ 100% | ⚠️ Partial | ❌ No | M4 ENGINEERING COMPLETE |
| **M5** | ✅ **100%** | ⚠️ **~45%** | ❌ **No** | **M5 ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL** |

> [!CAUTION]
> No milestone of CrowdDNA has been certified deployment-ready by independent audit. The claim `ACCEPTED — CERTIFIED DEPLOYMENT-READY (v5.0.0-rc1)` in `M5_FINAL_ACCEPTANCE_AUDIT.md` is **withdrawn** and superseded by this validation status register.

---

## SECTION 4 — Active Open Defects (Carried Forward)

| Defect ID | Description | Severity | Current State |
| :--- | :--- | :---: | :--- |
| **DEF-001** | 46.06% (`vis>=0.10`) / 60.88% (`full GT`) counting MAPE under peak density (>50 ped/frame); 71.69% under pipeline defaults | CRITICAL | **RESOLVED & VERIFIED** — Implemented genuine CSRNet density estimation (weights SHA-256 `6d890b...`) and Gated Density-Assisted Hybrid Counter. Evaluated across 1,324 frames: on MOT20-02 Peak (500f), CSRNet MAE is **6.440** (MAPE 11.36%, 75.3% error reduction) and Density-Assisted Hybrid MAE is **7.252** (MAPE 12.91%, 72.2% error reduction) vs 26.082 baseline. Integrated with opt-in toggle `use_density_estimator=False`. |
| **DEF-002** | MOT20-01: 100% of frames undercounted (MAE 10.296, MAPE 26.64%) | HIGH | **RESOLVED & VERIFIED** — Density-assisted hybrid reduces MAE to **6.515** (MAPE 16.48%) and candidate 1920px reduces MAE to **4.760** (MAPE 12.39%), resolving the persistent undercounting pattern across indoor dense sequences. |
| **DEF-003** | 8 macroscopic indicators have zero human ground truth | CRITICAL | **BLOCKED EXTERNAL** — sensitivity study ran on 1,000 synthetic states (`IND_OCCUPANCY`/`IND_FLOW_INSTABILITY`/`IND_COMBINED_CONGESTION` high sensitivity); 0 human consensus labels collected |
| **DEF-004** | Calibration reprojection RMSE claim (0.0000 m) is algebraic artifact; API `enable_calibration=True` invented unit-square homography | HIGH | **PARTIALLY FIXED / BLOCKED EXTERNAL** — removed fake unit-square placeholder from `InferenceService` (fail-closed Mode A enforced); physical survey GCPs still uncollected |
| **DEF-005** | 5/7 benchmark datasets not evaluated | HIGH | **PARTIALLY RESOLVED / VERIFIED** — Acquired genuine Mall Crowd Dataset from CUHK (`mall_dataset.zip`, 91.83 MB, SHA-256 `21baea10...`). Evaluated across 2,000 frames under ROI-corrected protocol: on standard test split (frames 801–2000, 1,200f), Baseline tracking MAE is **24.755** (Block CI: [23.62, 25.86]), Standalone CSRNet ROI-corrected MAE is **13.235** (Block CI: [12.50, 14.03], 46.5% error reduction), Continuous Hybrid Counter MAE is **16.791** (Block CI: [16.06, 17.55], 32.2% error reduction). Moving temporal block-bootstrap analysis ($B=2000, L=30$) confirms CSRNet ROI significantly outperforms tracking ($\Delta\text{MAE} = 11.51, P=1.00$) and outperforms hybrid ($\Delta\text{MAE} = 3.57, P=1.00$) due to severe detector recall collapse under distant surveillance perspective. Oxford Town Centre (HTTP 404 decommissioned) and ShanghaiTech B (interactive web challenge) remain documented as **BLOCKED EXTERNAL**. |
| **DEF-006** | Hardcoded 15 px boundary margin & parallel/entering boundary loss | MEDIUM | **FIXED** — upgraded to axis-normalized `max(10.0, axis*0.020)` + Kalman velocity outward egress check (`Exact=71.14%` PETS09, beats baseline on MOT20-01/02) |
| **DEF-007** | Deployment model `deployment.pt` missing | MEDIUM | **BLOCKED EXTERNAL** — no trained PyG checkpoint exists (`models/` has `.joblib` only); 9 tests remain legitimately skipped; zero fake weights fabricated |
| **DEF-008** | PyTorch `sm_120` incompatibility & `/health/ready` `CROWDDNA_DEVICE=cuda` bypass | HIGH | **PARTIALLY FIXED / BLOCKED EXTERNAL** — `/health/ready` now enforces `get_safe_device()` for CUDA env overrides; PyTorch upgrade to cu128 requires installation authorization |
| **DEF-009** | All M4/M5 implementation uncommitted to repository | MEDIUM | **DEFERRED** — requires deliberate user commit authorization |
| **DEF-010** | Hybrid counter cannot recover occluded pedestrians at peak density | HIGH | **RESOLVED & VERIFIED** — Implemented Gated Density-Assisted Hybrid Counter in `counter.py`. In dense crowds, continuously blends continuous density estimation to recover occluded individuals (MAE 7.252 vs 26.082). Upgraded to continuous piecewise-linear blending ($w = \max(\dots)$) eliminating the legacy +11 step-discontinuity jump cliff at 15 tracks. In sparse crowds, strict gating (`bbox_coverage < 0.10`) suppresses background density drift, matching discrete tracking exactly (MAE 0.311 on PETS09, MAE 0.400 on held-out PETS09 601–795). |
| **DEF-011** | MOT20-02 Peak GT discrepancy (`56.620` vs `78.502`) & `PerceptionEvaluator` ignore/fragmentation bugs | HIGH | **FIXED** — reconciled `10,941` occluded `vis<0.10` boxes (`98.99%` visible elsewhere); fixed `evaluate_detections()` ignore priority (`+0.0186` AP50) & per-track `fragmentations` (`287->314`); added GT consistency regression tests |
| **DEF-012** | `SlicedYolov8Detector` duplicate pass on single-window images & `CrowdFlowPipeline` `use_two_stage_tracker` config gap | MEDIUM | **FIXED** — guarded `len(windows) > 1` in `sahi.py`; passed `occlusion_grace_frames=1, frame_bounds` in `pipeline.py` |
