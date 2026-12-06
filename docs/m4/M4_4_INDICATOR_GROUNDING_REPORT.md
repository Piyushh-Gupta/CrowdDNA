# CrowdDNA M4.4 — Scientific Grounding of Risk Indicators Report

**Document ID:** `M4-4-INDICATORS-REPORT-001`  
**Date:** November 29, 2026  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Status:** **Implemented, Audited, Perturbation-Tested (Human Safety Validation: `PENDING_HUMAN_LABELS`)**  

---

## 1. Scientific Audit & Code Remediations Applied

Every single indicator in `crowdflow_dna/indicators/definitions.py` was audited against mathematical formulas, physical units, failure cases, and published crowd dynamics literature ([grounding.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/indicators/grounding.py)).

### Critical Defects Discovered & Fixed
1. **Disconnected Region ROI in `CrowdFlowPipeline.run()` (`crowdflow_dna/pipeline.py`):**
   - *Before M4:* `CrowdFlowPipeline.run()` initialized `MeasurementEngine` with `regions=None`. Consequently, 6/8 indicators (`IND_OCCUPANCY`, `IND_MOVEMENT_REDUCTION`, `IND_COUNTER_FLOW`, `IND_DIVERGENCE`, `IND_BOTTLENECK`, `IND_COMBINED_CONGESTION`) silently returned `INSUFFICIENT_DATA` across real videos.
   - *Fix:* Connected a default full-frame `PolygonRegion("global_scene", ...)` whenever custom ROIs are omitted.
2. **Velocity Unit Mismatch (`px/frame` vs `px/s`) in `RegionManager.measure_regions()`:**
   - *Before M4:* `TrackItem.velocity` is `px/frame`, but `RegionManager` compared displacement magnitude directly against `stagnant_speed_thresh_px_s=5.0` without multiplying by `fps`, causing severe false stagnation at 25 FPS.
   - *Fix:* Passed `fps=self.fps` from `MeasurementEngine.process_frame()` into `RegionManager.measure_regions()` and scaled velocities to `px/s`.
3. **Dropout Streak Preservation in `BaseIndicator` (`crowdflow_dna/indicators/base.py`):**
   - *Before M4:* On missing frames, `_consecutive_*_count` and `_current_state` remained frozen in memory, allowing stale `CRITICAL` alerts to bridge across frame blackouts.
   - *Fix:* Added `BaseIndicator._record_missing_data()`, clearing pending streaks on dropout and resetting to `NORMAL` after 3 consecutive missing frames.
4. **Window Warmup Transparency in `CombinedCongestionIndicator`:**
   - Explicit tracking of `evidence["window_available"]` and confidence scaling (`0.88` with window vs `0.60` during warmup).

---

## 2. Indicator-by-Indicator Scientific Provenance Matrix

| ID | Formula Summary | Physical vs Proxy | Threshold Classification | Key Failure Modes | Validation Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **`IND_OCCUPANCY`** | $\min(1.0, \sum \text{Area}_{bbox} / A_{ROI})$ | **Image-Space Proxy** | **Experimental Heuristic** (0.35 / 0.55 / 0.75) | Foreshortening overlap near camera; double-counts vertical stacks | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |
| **`IND_ACCUMULATION`** | OLS slope $dN/dt$ over sliding window | Discrete Count Rate Proxy | **Experimental Heuristic** (+1.0 / +2.5 / +4.0 ped/s) | Detector occlusion recovery causes fake accumulation spikes | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |
| **`IND_MOVEMENT_REDUCTION`** | $\text{frac}(\|\mathbf{v}\| < 5.0\text{ px/s})$ | **Image-Space Kinematic Proxy** | **Experimental Heuristic** (0.40 / 0.65 / 0.85) | Perspective scaling makes distant pedestrians appear slow; benign queues look identical to gridlock | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |
| **`IND_COUNTER_FLOW`** | $\text{frac}(\hat{v}_i \cdot \hat{v}_{dom} < -0.2)$ | Image Directional Proxy | **Experimental Heuristic** (0.20 / 0.35 / 0.50) | Multi-way plaza scatter collapses dominant direction; ID swaps corrupt $\hat{v}_i$ | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |
| **`IND_DIVERGENCE`** | $1.0 - \Phi$ (Vicsek polar disorder) | Image Polar Disorder Proxy | **Experimental Heuristic** (0.40 / 0.60 / 0.80) | Two perpendicular pedestrians yield 0.29 disorder at zero density | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |
| **`IND_BOTTLENECK`** | $\sigma_{bbox} \times \text{Stagnation Ratio}$ | Image Co-Occurrence Proxy | **Experimental Heuristic** (0.20 / 0.35 / 0.55) | Inherits both foreshortening and perspective velocity errors | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |
| **`IND_FLOW_INSTABILITY`** | $\min(1.0, \sigma_v / \max(5.0, \bar{v}))$ | Image Speed CV Proxy | **Experimental Heuristic** (0.30 / 0.50 / 0.70) | Tracker ID switches inflate apparent velocity variance | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |
| **`IND_COMBINED_CONGESTION`** | Weighted composite $[0, 1]$ index | Heuristic Composite Index | **Experimental Heuristic** (0.35 / 0.60 / 0.80) | Weights are heuristic constants, not fitted to empirical outcomes | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` |

---

## 3. Distinction Between Observable Conditions & Safety Outcomes

CrowdDNA explicitly separates three distinct empirical levels:
1. **Observable Visual/Kinematic Proxies:** What M4 computes deterministically from 2D pixels (bbox coverage, count rate, speed dispersion).
2. **Crowd-Condition Classifications (Anomalies):** Queuing, accumulation, counter-flow, or flow slowdown (requires independent human multi-rater interval annotation via `evaluate_indicator_against_labels()`).
3. **Physical Safety / Harm Outcomes:** Compressive chest force ($>1,000\text{ N}$), crowd crush, stampedes, injuries, or fatalities. **Monocular surveillance CCTV cannot measure biomechanical force; these outcomes remain strictly excluded.**

---

## 4. Human Validation Status & Annotation Tooling

- Reproducible validation harness `evaluate_indicator_against_labels()` and CLI annotation workflow [`scripts/annotate_m4_indicators.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/scripts/annotate_m4_indicators.py) implemented and unit-tested ([`tests/indicators/test_m4_indicator_grounding.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/tests/indicators/test_m4_indicator_grounding.py), 4/4 passed).
- Blank multi-rater window templates generated at [`data/annotations/m4_4_mot20_02_template.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/annotations/m4_4_mot20_02_template.json) and [`data/annotations/m4_4_pets09_s2l1_template.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/annotations/m4_4_pets09_s2l1_template.json).
- Because independent human-annotated congestion/stagnation ground-truth intervals on held-out footage were not available during M4 (the manual annotation pilot was discontinued in M3.1), real-world scientific indicator validation reports **`PENDING_HUMAN_LABELS`**. Zero fake human labels were generated.
