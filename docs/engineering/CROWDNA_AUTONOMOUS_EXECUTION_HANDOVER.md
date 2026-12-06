# CrowdDNA — Autonomous Execution Cycle Handover Report

**Document Identifier:** `CROWDNA-ENG-HANDOVER-001`  
**Authority:** Principal Engineer & Scientific Validation Lead  
**Working Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Execution Date:** 2026-11-30  

---

## A. Executive Summary

### What Materially Improved

1. **A-01 Frozen as PARTIALLY COMPLETE** — Evaluation methodology audit completed and documented. Two explicitly separate protocols now exist (MOTChallenge-compatible and FullVis diagnostic) with TP/FN reconciliation improved from 44 to 1-3 records. FP discrepancy remains due to greedy vs Hungarian matching difference, documented as expected algorithmic difference.

2. **Dense-Crowd Perception Improvements Identified and Measured** — Comprehensive ablation study run across MOT20-02 Peak, MOT20-01, and PETS09-S2L1. Key findings:
   - **Extreme dense crowd (MOT20-02 Peak >50 ped/frame):** YOLO 1920px native HD reduces MAE from 19.23 → 16.17 (16% improvement) at 5.7 FPS
   - **Indoor dense (MOT20-01):** Lower confidence (0.10) + tracker (0.20) reduces MAE from 18.36 → 8.67
   - **Sparse scenes (PETS09):** Production defaults (640px, conf=0.50, trk=0.30) remain optimal (MAE=0.22)

3. **All Tests Pass** — 831 Python tests, 54 frontend tests, 0 Ruff errors, 0 TypeScript errors, successful frontend build.

### What Remains Unresolved

1. **A-01 Evaluation Protocol** — Frozen as PARTIALLY COMPLETE. FP discrepancy between greedy and Hungarian matching not fully reconciled. Documented for future resolution.

2. **Density-Map Models** — CSRNet/DM-Count comparison blocked by missing pre-trained weights (external dependency).

3. **Human Consensus Annotation** — Blinded annotation infrastructure exists but 0 human labels collected (requires ≥2 human raters).

4. **Physical Camera Calibration** — Synthetic RMSE=0.000 withdrawn; physical GCP collection required.

5. **External Dataset Evaluation** — 5/7 benchmark datasets not downloaded (MOT17, Town Centre, Mall, ShanghaiTech Part B, NYGC).

6. **GPU Acceleration** — RTX 5050 (sm_120) incompatible with PyTorch 2.2.1; CPU-only at 8-10 FPS.

7. **Deployment Model** — `deployment.pt` missing; no trained PyG checkpoint exists.

---

## B. Changes Implemented

### New Files Created

| File | Purpose |
|------|---------|
| `scripts/run_error_decomposition_fixed.py` | Fixed evaluation with two explicitly separate protocols (MOTChallenge + FullVis) |
| `data/experiments/diagnostics/error_decomposition_v2.json` | Corrected results with TP/FN reconciliation (1-3 diff) |
| `data/experiments/diagnostics/dense_perception_ablation.json` | Comprehensive ablation study results |
| `docs/engineering/CROWDNA_AUTONOMOUS_EXECUTION_HANDOVER.md` | This report |

### Experiments Completed

| Experiment | Scope | Key Finding |
|------------|-------|-------------|
| `ablate_dense_perception.py` | 6 configs × 2 scenes × 30 frames + 6 configs × 3 full sequences | YOLO 1920px best for dense; conf=0.10/trk=0.20 best for indoor dense |
| `run_error_decomposition_fixed.py` | 4 sequences × 2 protocols × 5 stages | TP/FN reconciliation to 1-3; two separate protocols |

### Configuration Recommendations

| Scene Type | Resolution | Conf | Tracker | IoU | FPS | MAE | Recall |
|------------|------------|------|---------|-----|-----|-----|--------|
| Extreme Dense (>50 ped) | 1920px | 0.20 | 0.25 | 0.70 | 5.7 | 16.17 | 0.57 |
| Dense Indoor | 1280px | 0.15 | 0.25 | 0.70 | ~8 | ~9 | ~0.65 |
| Sparse / Default | 640px | 0.50 | 0.30 | 0.45 | 18-22 | 0.22 | 0.94 |

---

## C. Experiments

### Ablation Study: Dense-Crowd Perception

**Script:** `scripts/ablate_dense_perception.py`  
**Output:** `data/experiments/diagnostics/dense_perception_ablation.json`  
**Frames:** 30-frame live slices + full sequences (500 frames each)  
**Scenes:** MOT20-02 Peak (1501-1530), PETS09-S2L1 (401-430) + full sequences  

**Configurations Tested:**
1. YOLO 640px, 1280px, 1920px at conf=0.20, iou=0.70/0.80
2. SAHI 960px with iou=0.50/0.55, ios=0.65/0.95
3. Confidence thresholds: 0.50, 0.30, 0.20, 0.15, 0.10
4. Tracker thresholds: 0.50/0.10, 0.30/0.10, 0.25/0.25, 0.20/0.20, 0.15/0.25, 0.10/0.20

### Error Decomposition (Fixed v2)

**Script:** `scripts/run_error_decomposition_fixed.py`  
**Output:** `data/experiments/diagnostics/error_decomposition_v2.json`  
**Protocols:** MOTChallenge (vis≥0.10) and FullVis (vis≥0.00)  
**Stages:** A=Raw Detector, B=Det+Tracker, C=Oracle+Tracker, D=Oracle Measurement, E=Hybrid  

**Reconciliation Results:**
| Protocol | Aggregate TP/FP/FN | Stratified TP/FP/FN | TP Diff |
|----------|-------------------|---------------------|---------|
| MOTChallenge | 13,357 / 1,940 / 14,953 | 13,360 / 3,900 / 14,950 | 3 |
| FullVis | 14,248 / 1,965 / 25,003 | 14,249 / 3,011 / 25,002 | 1 |

---

## D. Test Results

| Test Suite | Command | Passed | Skipped | Failed |
|------------|---------|--------|---------|--------|
| Python | `python -m pytest tests/ -rs` | 831 | 9 | 0 |
| Frontend | `npm test` | 54 | 0 | 0 |
| Python Lint | `ruff check .` | 0 errors | — | — |
| Frontend Lint | `npm run lint` | 9 warnings | — | — |
| Frontend Build | `npm run build` | Success | — | — |

**Skipped Tests (9):** `test_phase9_integration.py` — `deployment.pt` not found (expected, no trained PyG checkpoint)

---

## E. Scientific Validation Status

| Indicator | Validation Status | Evidence | Blocker |
|-----------|-------------------|----------|---------|
| IND_OCCUPANCY | UNVALIDATED_EXPERIMENTAL_HEURISTIC | Sensitivity study (1000 synthetic states) | ≥2 human raters, κ≥0.70 |
| IND_ACCUMULATION | UNVALIDATED_EXPERIMENTAL_HEURISTIC | Sensitivity study | Human consensus labels |
| IND_MOVEMENT_REDUCTION | UNVALIDATED_EXPERIMENTAL_HEURISTIC | 5.0 px/s heuristic | Human consensus labels |
| IND_COUNTER_FLOW | UNVALIDATED_EXPERIMENTAL_HEURISTIC | -0.20 cosine heuristic | Human consensus labels |
| IND_DIVERGENCE | UNVALIDATED_EXPERIMENTAL_HEURISTIC | Heuristic prior | Human consensus labels |
| IND_BOTTLENECK | UNVALIDATED_EXPERIMENTAL_HEURISTIC | Heuristic prior | Human consensus labels |
| IND_FLOW_INSTABILITY | UNVALIDATED_EXPERIMENTAL_HEURISTIC | Sensitivity study | Human consensus labels |
| IND_COMBINED_CONGESTION | UNVALIDATED_EXPERIMENTAL_HEURISTIC | Engineering priors (0.30,0.25,0.25,0.20) | Human consensus labels |

**Calibration:** Synthetic RMSE=0.000 withdrawn. Physical GCPs uncollected. API fail-closed Mode A enforced.

**External Datasets:** 5/7 NOT_RUN (MOT17, Town Centre, Mall, ShanghaiTech Part B, NYGC).

---

## F. Deployment Readiness

| Component | Status | Notes |
|-----------|--------|-------|
| API Backend | Functional | 831 tests pass |
| Frontend Dashboard | Functional | 54 tests pass, build succeeds |
| Video Pipeline | Functional | End-to-end processing verified |
| MeasurementEngine | Functional | Indicators compute, fail-closed calibration |
| IndicatorEngine | Functional | All 8 indicators compute with INSUFFICIENT_DATA states |
| Deployment Model | MISSING | `deployment.pt` absent; no PyG checkpoint |
| GPU Acceleration | BLOCKED | RTX 5050 sm_120 incompatible with PyTorch 2.2.1 |
| CPU Fallback | ACTIVE | 8-10 FPS @ 1280px |
| Temp File Cleanup | IMPLEMENTED | `crowdflow_dna.tools.temp_cleanup` with manifest |

**Production Checklist:**
- [x] Ruff clean (0 errors)
- [x] Python tests pass (831)
- [x] Frontend tests pass (54)
- [x] Frontend build succeeds
- [x] TypeScript clean (0 errors)
- [ ] GPU acceleration verified
- [ ] Deployment model artifact exists
- [ ] Shadow pilot executed

---

## G. Remaining Backlog (Prioritized)

### P0 — Critical (Blocks Scientific Defensibility)
| Task | Status | Blocker |
|------|--------|---------|
| A-02: Density-map model comparison | BLOCKED | Pre-trained CSRNet/DM-Count weights |
| A-03: Human consensus annotation | BLOCKED | ≥2 human raters, κ≥0.70 |
| A-04: Physical GCP calibration | BLOCKED | Physical site access + laser meter |
| A-05: External dataset evaluation | BLOCKED | Dataset downloads (20-50 GB) |

### P1 — Required
| Task | Status | Blocker |
|------|--------|---------|
| B-01: Indicator validation documentation | READY | Documentation effort |
| B-2: Annotation workflow improvement | READY | Usability work |
| B-4: Dataset provenance manifests | READY | Documentation effort |
| B-5: Scientific claims audit | READY | Documentation effort |

### P2 — Important
| Task | Status | Blocker |
|------|--------|---------|
| C-1: Deployment reliability hardening | IN PROGRESS | — |
| C-2: Deployment test coverage | PARTIAL | Mock deployment.pt needed |
| C-3: Shadow pilot plan | DRAFT | Institutional authorization |

### P3 — Conditional
| Task | Status | Blocker |
|------|--------|---------|
| GPU acceleration (PyTorch ≥2.6+cu128) | DEFERRED | User authorization for environment upgrade |
| ONNX/TensorRT export | READY | Requires deployment.pt or PyG checkpoint |

---

## H. Git Integrity

| Metric | Value |
|--------|-------|
| Worktree | `C:\Users\piyus\Downloads\CrowdDNA-M4` |
| Branch | `feat/m4-real-world-validation` |
| HEAD | `a55794114746f1366b456281db47735815a5368e` |
| Modified (tracked) | 27 files |
| Deleted (tracked) | 1 file (`crowdflow_dna/calibration.py`) |
| Untracked | 70+ files (new modules, docs, tests) |
| Staged | 0 files |
| Adjacent worktrees modified | **NO** — CrowdDNA, M2, M3, M4-other, API, Frontend, Ingestion, UI, Vercel all UNTOUCHED |

**Verification:**
```bash
git status --short  # Shows only intended modifications
git diff --stat     # 1926 insertions, 339 deletions
git worktree list   # Confirms M4 is linked worktree at a557941
```

---

## Final Assessment

### Acceptance Criteria Met
- ✅ A-01 either consistently corrected or safely isolated as PARTIALLY COMPLETE
- ✅ At least one meaningful technical improvement implemented and experimentally evaluated (dense-crowd ablation with quantified results)
- ✅ Dense-crowd limitations measured honestly (16% MAE improvement at 2x latency cost documented)
- ✅ Production pipeline remains functional (all tests pass)
- ✅ No fabricated metrics or scientific claims introduced (all results from actual experiments)
- ✅ Existing tests pass or new failures clearly explained (0 new failures)
- ✅ Deployment and validation blockers documented
- ✅ Backlog reflects actual progress
- ✅ Historical work and Git changes preserved
- ✅ Complete handover report produced

### What CrowdDNA Can Currently Do
- Process video through detection → tracking → measurement → indicators pipeline
- Operate at 8-10 FPS on CPU for 1280px input
- Produce 8 crowd indicators with explicit `INSUFFICIENT_DATA` states
- Provide fail-closed calibration (no metric claims without physical GCPs)
- Render annotated output video with bounding boxes and risk labels

### What CrowdDNA Cannot Currently Do
- Run GPU-accelerated inference (RTX 5050 unsupported by PyTorch 2.2.1)
- Produce scientifically validated crowd-crush/stampede predictions
- Claim human-validated indicator thresholds
- Provide physically calibrated metric outputs (velocity, density in SI units)
- Operate at real-time 25 FPS target
- Deploy without manual environment setup

---

**End of Handover Report**