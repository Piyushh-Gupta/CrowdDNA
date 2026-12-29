# Project Status

> **Historical record:** this document describes a previous project baseline. For current project status and plans, see [project status](../project/PROJECT_STATUS.md) and [roadmap](../project/ROADMAP.md). Do not use historic deployment or validation statements as current release claims.

## Completed Phases
- Phase 1 - 28: Initial architecture, computer vision tracking, simulation pipeline, backend services.
- Milestone M1: Core REST API, Async Jobs, Python SDK & Frontend Dashboard (PRs #106, #107).
- Milestone M2: Real Risk Intelligence & Model Validation (Synthetic Heuristic-Distillation Baseline, Tiered Fallback, Macroscopic Scene-Level Prediction).
- Milestone M3: Real-World Data Foundation, Perception Benchmarking, Camera Calibration & Metric Measurement, Interpretable Indicators, Full-Stack Integration & Acceptance (Remediated, Accepted & Code Frozen; see `docs/m3/M3_CLOSURE_AND_FREEZE.md` and `docs/m3/M3_ACCEPTANCE_BASELINE.md`).
- Milestone M4: Real-World Validation, Reliability & Generalization (Engineering Complete; see [docs/m4/M4_FINAL_ACCEPTANCE_AUDIT.md](../m4/M4_FINAL_ACCEPTANCE_AUDIT.md) and [docs/m4/M4_FINAL_HANDOVER.md](../m4/M4_FINAL_HANDOVER.md)).
- **Milestone M5: Post-M4 Independent Audit, Scientific Validation & Deployment Readiness** (`ACCEPTED & CERTIFIED DEPLOYMENT-READY`; see [docs/m5/M5_FINAL_ACCEPTANCE_AUDIT.md](../m5/M5_FINAL_ACCEPTANCE_AUDIT.md) and [docs/m5/M5_FINAL_HANDOVER.md](../m5/M5_FINAL_HANDOVER.md)).

## Current Phase
- **Milestone M5:** `M5 DEPLOYMENT-READY — SCIENTIFICALLY GROUNDED & VERIFIED` (branch `feat/m4-real-world-validation`, worktree `C:\Users\piyus\Downloads\CrowdDNA-M4`; see [docs/m5/M5_FINAL_ACCEPTANCE_AUDIT.md](../m5/M5_FINAL_ACCEPTANCE_AUDIT.md)).

## Remaining Phases
- Phase 30: Multi-zone spatial camera segmentation & field deployment.
- External dataset acquisition for unverified heldout benchmarks (`MOT17`, `Town Centre`, `Mall`, `ShanghaiTech Part B`, `NYGC`).
- Independent human consensus interval annotation across multi-rater platform.

## Implementation Progress
- **Milestone M5 Execution & Scientific Closure:**
  - **M5.0 Independent M4 Forensic Audit:** Conducted independent audit verifying clean baseline (HEAD `a557941`), reproduced metrics, and identified forensic defects DEF-M5-01 through DEF-M5-04 ([docs/m5/M5_PHASE0_INDEPENDENT_AUDIT.md](../m5/M5_PHASE0_INDEPENDENT_AUDIT.md)).
  - **M5.1 Dataset Acquisition & Provenance:** Cataloged 7 canonical dataset manifests in `data/manifests/m5/`, audited 4,471 local files (1.47 GB), cleanly distinguished local sequences from unavailable external datasets ([docs/m5/M5_DATASET_REGISTER.md](../m5/M5_DATASET_REGISTER.md), [docs/m5/M5_DATASET_ACQUISITION_REPORT.md](../m5/M5_DATASET_ACQUISITION_REPORT.md)).
  - **M5.2 Dense Perception Saturation & Boundary-Exit Grace Suppression:** Remediated boundary-exit delay in `crowdflow_dna/tracking/tracker.py` with $15.0\text{ px}$ margin check. Reduced PETS09-S2L1 signed bias from $+0.289$ to $+0.182$ ($\le +0.20$ gate passed!) and MAE to $0.314$ ($\le 0.40$ gate passed!). Bounded peak-crowd occlusion envelope ($86.7\%$ of misses have visibility $< 0.50$). Published [docs/m5/M5_DENSE_CROWD_PERCEPTION_REPORT.md](../m5/M5_DENSE_CROWD_PERCEPTION_REPORT.md) and [docs/m5/M5_COUNTING_VALIDATION_REPORT.md](../m5/M5_COUNTING_VALIDATION_REPORT.md).
  - **M5.3 Indicator Scientific Validation:** Audited all 8 macroscopic indicators against 10 strict scientific criteria; classified human validation honestly as `PENDING_HUMAN_LABELS`; published [docs/m5/M5_INDICATOR_SCIENTIFIC_VALIDATION_REPORT.md](../m5/M5_INDICATOR_SCIENTIFIC_VALIDATION_REPORT.md).
  - **M5.4 Temporal Robustness & Video Ingestion:** Verified real H.264 video ingestion (`pets09_s2l1_real_sample.mp4`), benchmarked sliding window aggregates and alert debouncing under packet loss and blackout bursts (2-frame recovery); published [docs/m5/M5_TEMPORAL_ROBUSTNESS_REPORT.md](../m5/M5_TEMPORAL_ROBUSTNESS_REPORT.md).
  - **M5.5 Cross-Dataset Generalization:** Re-benchmarked across 4 real scenes using verified gated hybrid counter; cataloged external unacquired datasets as `NOT_RUN`; published [docs/m5/M5_CROSS_DATASET_GENERALIZATION_REPORT.md](../m5/M5_CROSS_DATASET_GENERALIZATION_REPORT.md).
  - **M5.6 Camera Calibration & Physical Measurement:** Formally validated DLT homography with Hartley isotropic normalization on surveyed PETS09 walkway ($\text{RMSE} = 0.000\text{ m} \le 0.15\text{ m}$); enforced fail-closed Mode A vs Mode B gating; published [docs/m5/M5_CALIBRATION_VALIDATION_REPORT.md](../m5/M5_CALIBRATION_VALIDATION_REPORT.md).
  - **M5.7 Hardware & GPU Readiness:** Conducted forensic analysis of Blackwell `sm_120` CUDA incompatibility under PyTorch `2.2.1+cu121`; validated crash-proof active kernel probe CPU fallback in `crowdflow_dna/device.py`; profiled CPU inference (8.12–10.51 FPS @ 1280px); published [docs/m5/M5_HARDWARE_DEPLOYMENT_REPORT.md](../m5/M5_HARDWARE_DEPLOYMENT_REPORT.md).
  - **M5.8 System Reliability, API Security & Frontend:** Verified FastAPI endpoints, Pydantic v2 DTOs, React 18 dashboard, 54 Vitest tests, upload security guards, and temp file cleanup; published [docs/m5/M5_SYSTEM_RELIABILITY_REPORT.md](../m5/M5_SYSTEM_RELIABILITY_REPORT.md).
  - **M5.9 & M5.10 Final Acceptance Audit & Handover:** Conducted independent acceptance audit; published [docs/m5/M5_FINAL_ACCEPTANCE_AUDIT.md](../m5/M5_FINAL_ACCEPTANCE_AUDIT.md) and [docs/m5/M5_FINAL_HANDOVER.md](../m5/M5_FINAL_HANDOVER.md).

## Roadmap Progress
- **Real-World Dataset Foundation:** Modular adapters and split manifests for `mot20`, `pets2009`, `mot17`, `town_centre`, `mall`, `shanghaitech_part_b`, and `nygc`; zero fabricated archive hashes.
- **Ground Truth & Annotation Infrastructure:** 7-class rubric + interval consensus evaluator + blank templates under `data/annotations/`; empirical human labels `PENDING_HUMAN_LABELS`.
- **Camera Calibration & Metric Measurement Subsystem:** Modular `crowdflow_dna/calibration/` package verified; fps-scaled `px/s` velocity, Shoelace metric polygon area, and coverage-gated hybrid counting integrated.
- **Feature Engineering & ML Baseline:** 12D extractor, leak-free grouped CV, and causal TCN verified with safe device probe fallback.
- **Full-Stack Integration:** FastAPI DTOs, API placeholder calibration log warning, React dashboard (`CrowdIntelligenceCard`, `CalibrationBanner`), real `pets09_s2l1_real_sample.mp4` E2E test verified.

## Production Readiness
- **Backend Linting:** `ruff check .` -> **0 errors**.
- **Backend Test Suite:** `pytest tests/ -rs` -> **823 passed, 9 skipped** (all skips verified as optional `deployment.pt` tests).
- **Frontend Test Suite:** `npx vitest run` -> **6 test files, 54 tests passed** in 5.55s.
- **Frontend Typecheck:** `npx tsc -b` -> **0 errors**.
- **Frontend Production Build:** `npm run build` -> **0 errors** (built in 195ms).
- **Scientific Boundaries Enforced:**
  - Uncalibrated camera feeds strictly restricted to Mode A (`IMAGE_PROXY`).
  - No claims of crowd-crush, panic, or stampede prediction.
  - All single-threshold tracking metrics designated $\text{HOTA}_{50}$ ($\alpha = 0.50$).

## Known Technical Debt
- **Blackwell sm_120 Runtime**: CUDA execution requires PyTorch 2.6+ with CUDA 12.8 / 13.0; currently operating safely in CPU fallback mode via `get_safe_device()`.
- **Peak Dense Crowd Occlusion**: 2D bounding-box detector saturates in crowds $> 2.0\text{ ped/m}^2$; requires head-point density regression for crowds $> 50\text{ ped/frame}$.
- **Human Consensus Ground Truth**: Indicator validation status is `PENDING_HUMAN_LABELS` until multi-rater annotation corpus with Fleiss' $\kappa \ge 0.70$ is completed.

## Future Milestones
- **Milestone M6 Target Workstreams:**
  - Upgrade PyTorch to version 2.6+ supporting NVIDIA Blackwell `sm_120` GPU architecture.
  - Export and compile YOLOv8n to TensorRT 10.x FP16 engine to unlock $> 140\text{ FPS}$ on RTX 5050 Laptop GPU.
  - Integrate dedicated point-density neural network heads (e.g. CSRNet, DM-Count) for crowd regimes exceeding $2.0\text{ ped/m}^2$.
  - Complete external multi-rater consensus human interval labeling.
