# CrowdDNA Milestone M4 — Independent Final Acceptance Audit

**Audit ID:** `M4-FINAL-AUDIT-001`  
**Date:** November 29, 2026  
**Worktree Audited:** `C:\Users\piyus\Downloads\CrowdDNA-M4` (`feat/m4-real-world-validation`, base HEAD `a55794114746f1366b456281db47735815a5368e`)  
**Verdict:** **`M4 ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL`**

---

## 1. Worktree Isolation & Git Safety Audit

Verified read-only across all four worktrees:
- **`CrowdDNA`** (`feat/interactive-metric-calibration`, HEAD `e8a527c0a20809125374e6227133d27f62d8a9c3`): Untouched by M4.
- **`CrowdDNA-M2`** (`feat/m2-real-risk-intelligence`, HEAD `a55794114746f1366b456281db47735815a5368e`): Untouched by M4.
- **`CrowdDNA-M3`** (`feat/m3-real-world-intelligence`, HEAD `a55794114746f1366b456281db47735815a5368e`): 100% preserved and code-frozen.
- **`CrowdDNA-M4`** (`feat/m4-real-world-validation`, HEAD `a55794114746f1366b456281db47735815a5368e`): Contains all M4 modifications; legacy shadowed `crowdflow_dna/calibration.py` deleted (`D crowdflow_dna/calibration.py`). Zero commits, pushes, resets, cleans, stashes, or branch switches were executed.

---

## 2. Independent Verification of Core Claims Against Source & Raw Artifacts

### 2.1 Calibration & Device Safety
- **`crowdflow_dna/calibration.py` shadowing resolved:** Verified via `tests/calibration/test_calibration_imports.py` (`46` calibration tests passed).
- **`sm_120` CUDA incompatibility mitigated:** [`crowdflow_dna/device.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/device.py), [`detector.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/detection/detector.py), [`runtime.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/inference/runtime.py), and [`temporal_tcn.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/model/temporal_tcn.py) probe actual CUDA tensor kernel execution (`_check_cuda_executable()`) before using GPU, safely falling back to CPU on `RTX 5050 Laptop GPU sm_120` under `PyTorch 2.2.1+cu121`. Verified by `tests/test_device_selection.py` (`5/5` passed) and all live experiment runs.

### 2.2 Dataset Provenance & Integrity
- Inspected `crowdflow_dna/dataset/registry.py`, adapters (`mot17.py`, `town_centre.py`, `mall.py`, `shanghaitech.py`), and generated manifests under `data/manifests/m4/`.
- Verified zero fabricated SHA-256 checksums: local extracted datasets (`pets2009`, `mot20`) report `UNVERIFIED_PENDING_ARCHIVE_HASH` / `PARTIALLY_AVAILABLE`; unacquired datasets (`mot17`, `town_centre`, `mall`, `shanghaitech_part_b`, `nygc`) report `UNVERIFIED_PENDING_DOWNLOAD` and all external benchmarks are cleanly marked `NOT_RUN`.

### 2.3 Perception, Counting & Scientific Restraint
- **`EXP-M4-DIAG-001` (`mot20_02_undercount_diagnosis.json`):** Verified per-frame decomposition on `MOT20-02` (500f): `gt_count=33.918`, `det_count=31.308` (`TP=24.088, FP=7.220, FN=9.830`, `vis<0.5 FN=7.594`), `active_track_count=25.972` (`2.750` GT-matched detections lacked an active track; `6.640` detections/frame fell in `[0.20, 0.40)` below `new_track_thresh=0.45`).
- **`EXP-M4-2-PERCEPTION-001` (`m4_2_perception_benchmark.json`):** Verified `1280px` (`AP50=0.6157`, `Recall=0.6340`, `8.50 FPS`) outperforms `640px` (`AP50=0.4400`) and matches/beats `SAHI 960` (`AP50=0.6079`, `Recall=0.6383`, `2.18 FPS` — 3.9x slower). Checked `hota_50` metric definition (`IoU=0.50` single threshold), explicitly distinguished from TrackEval multi-threshold HOTA.
- **`EXP-M4-3-COUNTING-001` (`m4_3_counting_validation.json`):** Unconditional `tuned_track_grace2` (`MAE=4.596`) and `hybrid_orphan_gated` (`MAE=4.404`) reduced `MOT20-02` counting error cleanly, **but failed the sparse control protocol on `PETS09-S2L1`** (`MAE=0.452 / 0.546`, `Bias=+0.366 / +0.473 > +0.20`). Implemented regime-gated [`compute_gated_hybrid_count(coverage_gate=0.10)`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/counter.py) preserving `strict_track_m3` sparse performance (`MAE=0.319, Bias=+0.070`).
- **`EXP-M4-6-GENERALIZATION-001` (`m4_6_generalization.json`):** Verified `PETS09-S2L1 (401-795)` Temporal Holdout (`DetAP50=0.9103`, `HOTA_50=0.8430`) and `MOT20-02 Peak (1501-2000)` regime shift (`Mean GT=56.62`, `DetAP50=0.4408`, `HybridMAE=25.084`). External unseen datasets honestly marked `NOT_RUN`.

### 2.4 Pipeline Bug Fixes, Indicators & E2E Integration
- Verified fixes in `pipeline.py` (default full-frame `global_scene` ROI; defensive `getattr` compatibility with `__new__` test mocks), `measurement/region.py` & `engine.py` (`px/s` velocity fps scaling), and `indicators/base.py` (streak wipe & reset after 3 dropped frames).
- Verified `test_m4_e2e_integration.py` passes on real `pets09_s2l1_real_sample.mp4` emitting all 8 indicators and serializing cleanly to API DTOs.
- Confirmed indicator safety claims remain strictly guarded (`UNVALIDATED_EXPERIMENTAL_HEURISTIC`, evaluation = `PENDING_HUMAN_LABELS`; zero crush/stampede claims).

---

## 3. Verification Suite Summary (Post-Final Edit)

| Gate / Suite | Command | Result |
| --- | --- | --- |
| Ruff Linter | `ruff check .` | **PASS (0 errors)** |
| Full Backend Pytest | `python -m pytest tests/ -rs` | **PASS (`823 passed, 9 skipped, 0 failed` in 38.71s; 9 skips = optional `deployment.pt`)** |
| Frontend Unit Tests | `npx vitest run` | **PASS (`6` files, `54 passed`)** |
| TypeScript & Build | `npx tsc --noEmit; npm run build` | **PASS (`0` TS errors, built in `303ms`)** |

*(Note: After editing `PROJECT_STATUS.md` and `docs/PROJECT_STATUS.md`, re-verify `pytest tests/test_documentation.py` before final reply.)*
