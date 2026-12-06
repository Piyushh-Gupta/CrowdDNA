# CrowdDNA Milestone M4 — Technical Risk Register

**Document ID:** `M4-RISK-REGISTER-003` (M4 Closeout Sync)  
**Date:** November 29, 2026  
**Status:** Active Governance Log  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  

---

## Technical Risk Log

| Risk ID | Severity | Category | Risk Description | Root Cause | Impact | Mitigation Strategy | Status |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **RISK-01** | **HIGH** | Hardware / Performance | NVIDIA RTX 5050 Laptop GPU (`sm_120`) triggers fatal CUDA error in PyTorch 2.2.1. | PyTorch 2.2.1 only has precompiled kernels up to `sm_90`; driver raises `RuntimeError: no kernel image is available`. | Inference executes on CPU; unhandled CUDA calls crashed immediately (e.g. `runtime.py:71`). | Enforced `crowdflow_dna.device.get_safe_device()` probe across `detector.py`, `runtime.py`, and `temporal_tcn.py` with CPU fallback tests. | **MITIGATED (Runtime Safe; CPU Only)** |
| **RISK-02** | **HIGH** | Perception / Tracking | Tracking undercounting on dense crowds (`MOT20-02` Strict Track MAE = `7.970`, Bias = `-7.970` ped/fr). | Decomposed (`EXP-M4-DIAG-001`) into `-2.61` net detector gap (9.83 FNs vs 7.22 FPs) and `-5.34` ByteTrack occlusion/threshold drops. | Active track counts underestimate dense scenes by 23.5%; unconditional `grace=2` / orphan recovery fails sparse `PETS09` control (`Bias=+0.473`). | Added `compute_gated_hybrid_count()` with `bbox_coverage_proxy >= 0.10` regime gate + tuned `TwoStageByteTracker` options. | **MITIGATED (Regime-Gated; Sparse Gate Enforced)** |
| **RISK-03** | **HIGH** | Detection | Distant pedestrians missed in dense wide scenes (640px MOT20-01 Recall = `0.4422`). | Low input resize and occlusion degrade small/dense pedestrians (`<120px`). | High false negative rate on dense scenes. | Benchmarked `SAHI 960` (`0.6383` recall vs `0.6340` @ `1280px`, `AP50 0.6079` vs `0.6157`, `3.9x` slower); kept `1280px` default and exposed opt-in `SlicedYolov8Detector`. | **MITIGATED (Benchmarked; 1280px Retained)** |
| **RISK-04** | **HIGH** | Scientific Validity | Indicators 1–8 lack independent human safety ground truth. | M3 indicators were derived from heuristics; no independent human-labeled crowd anomaly corpus is available locally. | Indicators remain experimental heuristics and cannot be claimed as clinically/legally validated life-safety alerts. | Built `INDICATOR_AUDIT_CATALOG`, `evaluate_indicator_against_labels()`, and `scripts/annotate_m4_indicators.py` fail-closed `PENDING_HUMAN_LABELS` harness; documented `px/frame` -> `px/s` unit fix & full-frame default region fix. | **OPEN / GUARDED (`PENDING_HUMAN_LABELS`)** |
| **RISK-05** | **MODERATE**| Data Governance | Mixed annotation modalities (Head-points vs bounding boxes) and missing external archives. | `Mall` & `ShanghaiTech` use head-center points; external archives (`MOT17`, `Town Centre`, `Mall`, `ShanghaiTech`, `MOT20-03/05`) are not locally downloaded. | Cross-dataset generalization and point-counting benchmarks cannot run on unacquired datasets. | Implemented adapters, `PointAnnotation`, and `DatasetAvailabilityStatus` fail-closed registry manifests; cross-dataset runs explicitly marked `NOT_RUN`. | **ENGINEERING COMPLETE / DATA PENDING** |
| **RISK-06** | **LOW** | Documentation | Historical M3 reports contained conflicting metrics (`695` vs `455` IDSW) and PyTorch version strings. | Different frame subsets (`2,782` vs `500`) and tracker algorithms (`TwoStageByteTracker` vs `ByteTracker`). | Discrepancies during independent audits regarding official baselines. | Reconciled in `M4_MASTER_PLAN.md` and confirmed in `EXP-M4-DIAG-001`. | **RESOLVED** |
| **RISK-07** | **LOW** | Repository / Imports | Legacy `crowdflow_dna/calibration.py` module checked out alongside `calibration/` package in M4. | File tracked in baseline commit `a557941...` shadowed modular package in checkout. | Potential import ambiguity between `calibration.py` and `calibration/`. | Removed `crowdflow_dna/calibration.py` in M4 worktree and verified package resolution with `tests/calibration/test_calibration_imports.py`. | **RESOLVED** |
