# CrowdDNA M4.5 — Temporal Robustness & Alert Stability Report

**Document ID:** `M4-5-ROBUSTNESS-REPORT-001`  
**Date:** November 29, 2026  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Raw Artifact:** [m4_5_temporal_robustness.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_5_temporal_robustness.json)  
**Benchmark Script:** [evaluate_m4_5_temporal_robustness.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/scripts/evaluate_m4_5_temporal_robustness.py)  
**Status:** **Implemented, Unit Tested, Stress-Tested (Controlled Synthetic Perturbations Only)**  

---

## 1. Scope & Boundary Disclaimer

All perturbation benchmarks reported below use a **controlled 120-frame deterministic synthetic scenario** transitioning across three regimes (frames 1–40 sparse moving flow, frames 41–90 stationary packed crowd, frames 91–120 recovery). In strict accordance with M4 governance rules, synthetic perturbation stress tests evaluate software resilience and state-machine determinism — they are **not** presented as real-world empirical validation.

---

## 2. Stress Test Results Summary

| Perturbation Scenario | Total Frames | `INSUFFICIENT_DATA` Frames | `IND_COMBINED` Transitions | Onset Delay (Frames) | Pre-Onset False High/Crit Alerts | Post-Burst Recovery Delay |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`clean_baseline`** | 120 | 0 | 5 | 1 | 0 | N/A |
| **`random_drop_10pct`** | 120 | 14 | 28 | 2 | 0 | N/A |
| **`random_drop_25pct`** | 120 | 33 | 49 | 3 | 0 | N/A |
| **`burst_blackout_5_frames`** | 120 | 5 | 7 | 1 | 0 | **1 frame** |
| **`detection_flicker_20pct`** | 120 | 0 | 3 | 1 | 0 | N/A |
| **`irregular_timestamp_jitter`** | 120 | 0 | 5 | 1 | 0 | N/A |

---

## 3. Architectural Remediations Verified

1. **Dropout Reset (`BaseIndicator._record_missing_data`):** Verified in [test_m4_5_temporal_robustness.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/tests/indicators/test_m4_5_temporal_robustness.py) that a 4-frame dropout (`is_missing_frame=True`) immediately emits `INSUFFICIENT_DATA` without hiding missing frames or carrying forward stale `CRITICAL` alerts after resumption.
2. **Persistence Suppression of Transient Spikes:** Verified that 1- to 2-frame occupancy spikes never falsely trigger `HIGH` or `CRITICAL` (`persistence_frames=3`).
3. **Detection Flicker Resilience:** Under 20% random per-frame detection dropout, `TwoStageByteTracker(occlusion_grace_frames=2)` maintained smooth occupancy/risk signals (`transitions=3`, 0 pre-onset false alerts).
4. **Honest Trade-Off Exposed by `random_drop_25pct`:** Because dropped frames explicitly emit `INSUFFICIENT_DATA` rather than carrying forward stale alerts, frequent single-frame drops increase visible state transitions (`5 -> 28 -> 49`). Downstream UI consumers must treat `INSUFFICIENT_DATA` as an explicit quality-gate interruption, not an oscillation between `NORMAL` and `CRITICAL`.
