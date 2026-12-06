# CrowdDNA Milestone M4 — Final Release Candidate Handover

**Release Candidate Status:** **`M4 ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL`**  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline Commit:** `a55794114746f1366b456281db47735815a5368e` (uncommitted M4 changes preserved without commit/push per governance)  

---

## 1. Executive Summary of Delivered Engineering

1. **Methodological & Codebase Integrity:** Reconciled historical `MOT20-02` IDSW (`695` over `2,782` frames vs `455` over `500` frames) and PyTorch runtime (`2.2.1+cu121`) discrepancies, executed per-frame root-cause decomposition (`EXP-M4-DIAG-001`), removed legacy shadowed `crowdflow_dna/calibration.py`, and kept `CrowdDNA`, `CrowdDNA-M2`, and `CrowdDNA-M3` completely untouched.
2. **Hardware Reliability (`RTX 5050 sm_120`):** Built execution-probing device fallback (`crowdflow_dna.device.get_safe_device()`) integrated across `detector.py`, `runtime.py`, and `temporal_tcn.py`, eliminating silent CUDA runtime crashes under PyTorch `2.2.1+cu121`.
3. **Dataset Expansion & Provenance (`M4.1`):** Added `MOT17`, `Oxford Town Centre`, `Mall Dataset`, and `ShanghaiTech Part B` adapters, `PointAnnotation` schema support, fail-closed `DatasetAvailabilityStatus`, and `data/manifests/m4/*.json` without fabricating any unverified SHA-256 digests.
4. **Perception & Counting (`M4.2`, `M4.3`):** Benchmarked `640px`, `1280px`, and `SlicedYolov8Detector` (`SAHI 960`), tuned `TwoStageByteTracker` (`occlusion_grace_frames`, `.reset()`), caught unconditional hybrid overcounting on sparse `PETS09-S2L1` (`Bias +0.473`), and implemented density-regime-gated [`compute_gated_hybrid_count()`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/counter.py) (`coverage_gate=0.10`).
5. **Scientific Indicator Fixes, Grounding & Temporal Stress (`M4.4`, `M4.5`):** Fixed missing default ROI in `CrowdFlowPipeline.run()`, `px/frame` vs `px/s` velocity fps scaling, and missing-frame stale alert persistence; built `INDICATOR_AUDIT_CATALOG`, `evaluate_indicator_against_labels()`, and CLI `scripts/annotate_m4_indicators.py`; validated 6 temporal perturbation profiles (`EXP-M4-5-TEMPORAL-ROBUSTNESS-001`).
6. **Multi-Scene & Regime-Shift Evaluation (`M4.6`):** Measured generalization across `PETS09-S2L1 (401-795)`, `MOT20-01`, `MOT20-02 Ingress`, and `MOT20-02 Peak (1501-2000)`, documenting pretrained `yolov8n.pt` occlusion saturation above ~45–50 pedestrians (`DetAP50 0.4408`).

---

## 2. Key Reports & Experiment Artifacts

- [`docs/m4/M4_1_DATASET_EXPANSION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_1_DATASET_EXPANSION_REPORT.md)
- [`docs/m4/M4_2_PERCEPTION_TRACKING_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_2_PERCEPTION_TRACKING_REPORT.md) & [`data/experiments/m4/m4_2_perception_benchmark.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_2_perception_benchmark.json)
- [`docs/m4/M4_3_MEASUREMENT_VALIDATION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_3_MEASUREMENT_VALIDATION_REPORT.md) & [`data/experiments/m4/m4_3_counting_validation.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_3_counting_validation.json)
- [`docs/m4/M4_4_INDICATOR_GROUNDING_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_4_INDICATOR_GROUNDING_REPORT.md) & [`scripts/annotate_m4_indicators.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/scripts/annotate_m4_indicators.py)
- [`docs/m4/M4_5_TEMPORAL_ROBUSTNESS_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_5_TEMPORAL_ROBUSTNESS_REPORT.md) & [`data/experiments/m4/m4_5_temporal_robustness.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_5_temporal_robustness.json)
- [`docs/m4/M4_6_GENERALIZATION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_6_GENERALIZATION_REPORT.md) & [`data/experiments/m4/m4_6_generalization.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_6_generalization.json)
- [`docs/m4/M4_FINAL_ACCEPTANCE_AUDIT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_FINAL_ACCEPTANCE_AUDIT.md)

---

## 3. Explicit Remaining External Blockers

1. **External Datasets (`NOT_RUN`):** `MOT17`, `Oxford Town Centre`, `Mall Dataset`, `ShanghaiTech Part B`, `MOT20-03`, and `MOT20-05` archives are not present under `data/raw/` and must be downloaded and SHA-256 verified to run unseen cross-camera / point-counting generalization.
2. **Independent Human Consensus Labels (`PENDING_HUMAN_LABELS`):** Blank templates are staged under `data/annotations/`; independent human raters must label crowd congestion/stagnation intervals before computing empirical PR/ROC or AUROC for the 8 indicators.
3. **Physical Camera Field Calibration:** Live metric validation (`ped/m^2`, `m/s`) awaits surveyed site GCPs (`N >= 4`) on target cameras.
