# CrowdDNA Milestone M5 — Master Execution & Validation Plan

**Document Identifier:** `CROWDNA-M5-PLAN-001`  
**Milestone:** M5 Scientific Validation & Deployment Readiness  
**Authority:** Principal Software Architect, CV Architect, & Scientific Validation Lead  
**Audit Reference Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Target Branch:** `feat/m4-real-world-validation`

---

## 1. Executive Vision & Scope

Milestone M5 represents the critical transition of CrowdDNA from an engineering prototype to a scientifically defensible, independently audited, deployment-ready crowd intelligence system. 

Where preceding milestones focused on pipeline assembly (M2), initial perception (M3), and empirical baseline evaluation (M4), Milestone M5 executes:
1. Forensic remediation of discovered perception and counting defects.
2. Complete mathematical and physical grounding of macroscopic indicators against strict scientific criteria.
3. Transparent cross-dataset evaluation with absolute data provenance.
4. Hardened production readiness across backend APIs, frontend visualization, and heterogenous GPU hardware.

---

## 2. Workstream Architecture (Phases 0–10)

```
[Phase 0: Independent M4 Forensic Audit]
  ├── Verify clean repository baseline (HEAD a557941)
  ├── Discover DEF-M5-01 (Peak Occlusion Saturation)
  ├── Discover DEF-M5-03 (Sparse Exit Boundary Delay)
  └── Establish empirical baseline across MOT20 & PETS09
              │
              ▼
[Phase 1: Dataset Acquisition & Provenance]
  ├── Catalog 7 canonical datasets in data/manifests/m5/
  ├── Audit local physical storage (4,471 files, 1.47 GB)
  └── Generate M5_DATASET_REGISTER.md & M5_DATASET_ACQUISITION_REPORT.md
              │
              ▼
[Phase 2: Dense Perception & Counting Remediation]
  ├── Implement boundary-margin grace suppression in TwoStageByteTracker
  ├── Benchmark MOT20-01, MOT20-02 Ingress, MOT20-02 Peak, and PETS09 Holdout
  ├── Verify PETS09 signed bias reduction (+0.289 -> +0.182 <= +0.20)
  └── Publish M5_DENSE_CROWD_PERCEPTION_REPORT.md & M5_COUNTING_VALIDATION_REPORT.md
              │
              ▼
[Phase 3: Indicator Scientific Validation]
  ├── Audit all 8 indicators against 10 strict scientific criteria
  ├── Formally classify human consensus validation as PENDING_HUMAN_LABELS
  └── Publish M5_INDICATOR_SCIENTIFIC_VALIDATION_REPORT.md
              │
              ▼
[Phase 4: Temporal Robustness & Video Ingestion]
  ├── Validate H.264 real video container ingestion (pets09_s2l1_real_sample.mp4)
  ├── Stress-test under 10%/25% drops, 5-frame burst blackout, flicker, and jitter
  └── Publish M5_TEMPORAL_ROBUSTNESS_REPORT.md
              │
              ▼
[Phase 5: Cross-Dataset Generalization]
  ├── Fix generalization evaluation to use compute_gated_hybrid_count directly
  ├── Quantify cross-domain shift (Outdoor Campus vs Indoor Commercial Hall)
  ├── Honestly report unavailable external datasets as NOT_RUN
  └── Publish M5_CROSS_DATASET_GENERALIZATION_REPORT.md
              │
              ▼
[Phase 6: Camera Calibration & Physical Measurement]
  ├── Validate DLT homography with Hartley isotropic normalization
  ├── Verify reprojection error <= 0.15m on PETS09 surveyed walkway GCPs
  ├── Enforce fail-closed Mode A (IMAGE_PROXY) vs Mode B (PHYSICAL_METRIC)
  └── Publish M5_CALIBRATION_VALIDATION_REPORT.md
              │
              ▼
[Phase 7: Hardware & GPU Readiness]
  ├── Perform forensic analysis of Blackwell sm_120 CUDA incompatibility
  ├── Validate crowdflow_dna.device crash-proof active kernel probe fallback
  ├── Benchmark CPU execution throughput (8.12-10.51 FPS @ 1280px)
  └── Publish M5_HARDWARE_DEPLOYMENT_REPORT.md
              │
              ▼
[Phase 8: System Reliability & API Audit]
  ├── Audit FastAPI endpoints, Pydantic v2 DTOs, and RFC 7807 problem details
  ├── Verify React 18 + TypeScript frontend dashboard (54 Vitest tests passing)
  ├── Audit file upload guards and temp file cleanup daemons
  └── Publish M5_SYSTEM_RELIABILITY_REPORT.md
              │
              ▼
[Phase 9 & 10: Acceptance Verification & Handover]
  ├── Execute full regression gates (ruff, pytest 823/823, vitest 54/54, tsc, build)
  ├── Update PROJECT_STATUS.md and release handover documentation
  └── Deliver Section 16 Final Handover Report
```

---

## 3. Non-Negotiable Scientific and Repository Principles

1. **Repository Safety**:
   - Zero modification to original `CrowdDNA`, `CrowdDNA-M2`, or `CrowdDNA-M3` worktrees.
   - Zero destructive Git operations (`git reset`, `clean`, `checkout` branch switch, `stash`, `commit`, `push`, `rebase`).
2. **Scientific Honesty & Transparency**:
   - Never synthesize fake predictions, mock annotations, or fabricated metrics for missing datasets.
   - All single-threshold tracking metrics must be explicitly designated $\text{HOTA}_{50}$ ($\alpha = 0.50$).
   - Never represent flow indicators as predictive models for crowd crush, panic, or stampede forecasting.
3. **Fail-Closed Physical Safety**:
   - Physical metric derivations ($\text{m/s}$, $\text{ped/m}^2$) are blocked unless calibrated ground control points with $\text{RMSE} \le 0.15\text{ m}$ are proven.
