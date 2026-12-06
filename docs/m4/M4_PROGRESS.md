# CrowdDNA Milestone M4 — Progress Tracker

**Document ID:** `M4-PROGRESS-003` (M4 Closeout Sync)  
**Current Date:** November 29, 2026  
**Milestone Status:** Engineering Complete — Scientific Validation Partial (External Archives & Human Consensus Labels Pending)  
**Active Phase:** Phase 7 Independent Final Acceptance Audit Complete  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e` (uncommitted M4 working tree changes)

---

## Phase Status Summary

| Phase | Workstream | Description | Status | Gate Verdict |
| :--- | :--- | :--- | :---: | :---: |
| **Phase 0** | Workspace & Baseline Verification | Verify M3 freeze, reconcile `695 vs 455` IDSW, run `EXP-M4-DIAG-001` | **COMPLETE** | **PASS** |
| **Phase 0-B** | Methodological Correction Audit | Remove `calibration.py`, fix `sm_120` runtime crash, separate modalities | **COMPLETE** | **PASS** |
| **Phase 1** | M4.1 Dataset Expansion | Add `MOT17`, `Town Centre`, `Mall`, `ShanghaiTech` adapters & fail-closed manifests | **ENGINEERING COMPLETE** | **PARTIAL** (`PARTIALLY_AVAILABLE` on disk; external downloads `NOT_RUN`) |
| **Phase 2** | M4.2 Dense Perception | Benchmark `640px`, `1280px`, `SAHI 960` & `TwoStageByteTracker` tuning | **COMPLETE** | **PASS** (`1280px` + tuned tracker cut MOT20-02 Count MAE `-42.2%`; `SAHI` `3.9x` slower) |
| **Phase 3** | M4.3 Counting & Measurement | Benchmark hybrid counter & enforce sparse `PETS09` double-counting gate; fix `px/s` fps scaling | **COMPLETE** | **CONDITIONAL PASS** (Unconditional hybrid **REJECTED** on sparse gate; coverage-gated `>=0.10` passes; Mall/ShanghaiTech `NOT_RUN`) |
| **Phase 4** | M4.4 Indicator Grounding | Audit all 8 indicators, fix `global_scene` ROI & dropout reset, build CLI annotation tool | **ENGINEERING COMPLETE** | **`PENDING_HUMAN_LABELS`** (0 fabricated human labels) |
| **Phase 5** | M4.5 Temporal Robustness | Run 6-scenario drop/flicker/jitter suite (`EXP-M4-5-TEMPORAL-ROBUSTNESS-001`) | **COMPLETE** | **PASS (Synthetic Perturbations)** |
| **Phase 6** | M4.6 Generalization | Run `PETS09 401-795`, `MOT20-01`, `MOT20-02 Ingress/Peak` (`EXP-M4-6-GENERALIZATION-001`) | **PARTIAL COMPLETE** | **PARTIAL** (Reveals `MOT20-02 Peak` `AP50 0.4408` saturation; unseen datasets `NOT_RUN`) |
| **Phase 7** | Audit & Closeout | Run full unit/integration/frontend/lint gates & independent evidence verification | **COMPLETE** | **PASS (Engineering) / PARTIAL (Scientific)** |

---

## Phase 0 Correction Audit Evidence

- **Repository Integrity:** Verified shared Git database at `C:/Users/piyus/Downloads/CrowdDNA/.git`. Confirmed `CrowdDNA-M3` is 100% untouched. Noted legacy `calibration.py` checkout in M4 (`RISK-07`).
- **Dataset Split Methodology Corrected:** Reclassified frame partitions as temporal holdouts; classified MOT20-02 as an M3 regression benchmark; established true intra-dataset and dataset holdout boundaries in `M4_DATASET_REGISTER.md`.
- **Dataset Modalities Separated:** Formally segregated point datasets (Mall, ShanghaiTech) from bounding box datasets (PETS, MOT20, MOT17, Town Centre).
- **GPU Execution Audited:** Confirmed PyTorch 2.2.1 throws fatal `RuntimeError` on `sm_120`. Documented application-level check in `detector.py` and flagged latent crash risk in `runtime.py:71`.
- **MOT20-02 Counting Failure Diagnosed:** Mathematically and empirically decomposed into -2.61 detector misses and -5.34 ByteTrack occlusion state drops. Formulated controlled hybrid experiment with parallel sparse overcounting controls.
- **Scope Reconciled:** Formally integrated MOT17 (`MOT17-04` and `MOT17-09`) with documented roles, licensing, and sequence partitions.
