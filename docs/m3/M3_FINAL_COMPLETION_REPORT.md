# CrowdDNA Milestone M3: Real-World Crowd Intelligence — Final Completion Report

**Document Status:** Formal Milestone Completion & Acceptance Report (Remediated)  
**Author:** Principal AI/ML Engineer, Computer Vision Architect & Technical Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e` (Strictly maintained; read-only Git history preserved)  
**Remediation Date:** 2026-11-15  

---

## 1. Executive Summary

Milestone M3 establishes CrowdDNA as a scientifically defensible, reproducible, real-world crowd-flow intelligence platform. Following an independent audit, all critical implementation and validation deficiencies were forensically remediated:

1. **Public Dataset Foundation & Provenance (M3.1):** Standardized public benchmarks (`MOT20` and `PETS 2009`). Corrected archive manifest checksums to remove empty-hash placeholders and honestly document extracted frame status.
2. **Perception Pipeline & Tracking Rigor (M3.2 & M3.3):** Resolution optimization ($imgsz=1280$) and implementation of `TwoStageByteTracker`. Clarified tracking metrics as single-threshold $\text{HOTA}_{50}$ ($\alpha=0.50$), reducing ID switches by **$77.45\%$** on held-out `MOT20-02` (2,782 frames) and **$90.04\%$** on `PETS09-S2L1` (795 frames).
3. **Authentic Measurement Benchmark (M3.4):** Completely eliminated synthetic Gaussian simulation. Executed empirical frame-by-frame inference across 1,295 benchmark frames. Track-based counting on `PETS09-S2L1` achieves **MAE = 0.322 ped/frame**, **Bias = +0.073**, **Pearson $r = 0.9205$**. Dense corridor evaluation (`MOT20-02`) empirically characterizes occlusion undercounting (MAE 3.16 on raw detections, MAE 7.95 on active tracks).
4. **End-to-End Production Pipeline Wiring (M3.5 & M3.6):** Fully integrated `MeasurementEngine` and `IndicatorEngine` into `CrowdFlowPipeline.run()`. Every processed frame directly feeds tracker outputs to measurements and indicators, propagating results through `InferenceService` to the API response.
5. **Frontend Fallback Mocking Removal:** Eliminated client-side synthetic indicator generation in `CrowdIntelligenceCard.tsx`. The dashboard renders genuine backend indicators or explicit status banners (`INSUFFICIENT_DATA`, `CALIBRATION_REQUIRED`, `UNAVAILABLE`).
6. **Hardware & Runtime Characterization:** Benchmarked honest CPU execution (50.14 ms/frame, 19.94 FPS on CPU) and documented NVIDIA RTX 5050 Laptop GPU (`sm_120`) PyTorch compatibility constraints.

---

## 2. Milestone Architecture Overview

```
                                  [Video Ingestion]
                                          │
                               [YOLOv8n Detector (1280)]
                                          │
                             [TwoStageByteTracker (Kalman)]
                                          │
            ┌─────────────────────────────┼─────────────────────────────┐
            ▼                             ▼                             ▼
    [PedestrianCounter]          [RegionManager (ROIs)]        [FlowAnalytics]
    - N_det vs. N_track          - Ground contact feet         - Virtual counting lines
    - Unique IDs                 - Occupancy ratios            - Directional flow / headings
    - Quality score              - Stagnation ratio            - Counter-flow detection
            │                             │                             │
            └─────────────────────────────┼─────────────────────────────┘
                                          ▼
                             [DensityEstimator (Dual-Mode)]
                             - Mode A: Image BBox Coverage Proxy
                             - Mode B: Gated Physical Density (m²)
                                          │
                                          ▼
                            [TemporalWindowAggregator]
                            - 3-5 second sliding windows
                            - Trend slopes (dN/dt via OLS)
                            - Missing-data propagation
                                          │
                                          ▼
                            [Deterministic IndicatorEngine]
                            - 8 Interpretable Indicators
                            - Hysteresis & 3-frame persistence
                            - Evidence & explainability contract
                                          │
                                          ▼
                            [CrowdFlowPipeline Output / Timeline]
                                          │
                                          ▼
                               [FastAPI REST Serialization]
                                          │
                                          ▼
                              [React Web Dashboard UI]
                              - CrowdIntelligenceCard (Zero Synthetic Fallbacks)
                              - Real-time frame scrubber
```

---

## 3. Verified Empirical Benchmark Results

### 3.1 Multi-Object Tracking Benchmark Comparison

| Evaluation Metric | Legacy Single-Stage Hungarian Tracker | Selected Two-Stage Kalman ByteTracker | Absolute Gain | Relative Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **`MOT20-02` Full Sequence (2,782 Frames)** |
| MOTA | 0.4525 | **0.4953** | +0.0428 | +9.46% |
| IDF1 | 0.3464 | **0.4854** | **+0.1390** | **+40.13%** |
| $\text{HOTA}_{50}$ ($\alpha=0.50$) | 0.3609 | **0.4727** | **+0.1118** | **+30.98%** |
| Association Accuracy ($\text{AssA}$) | 0.2618 | **0.4225** | **+0.1607** | **+61.38%** |
| Identity Switches (IDSW) | 3,082 | **695** | **-2,387** | **-77.45%** |
| Track Fragmentations | 3,227 | **1,337** | **-1,890** | **-58.57%** |
| Mostly Tracked Targets (MT) | 62 | **76** | +14 | +22.58% |
| Mostly Lost Targets (ML) | 40 | **31** | -9 | -22.50% |
| **`PETS09-S2L1` Full Sequence (795 Frames)** |
| MOTA | 0.8028 | **0.8477** | +0.0449 | +5.59% |
| IDF1 | 0.3568 | **0.7792** | **+0.4224** | **+118.39%** |
| $\text{HOTA}_{50}$ ($\alpha=0.50$) | 0.4504 | **0.7929** | **+0.3425** | **+76.04%** |
| Association Accuracy ($\text{AssA}$) | 0.2347 | **0.7279** | **+0.4932** | **+210.14%** |
| Identity Switches (IDSW) | 231 | **23** | **-208** | **-90.04%** |

### 3.2 Authentic Pedestrian Counting Benchmark Performance

> All metrics below reflect genuine empirical frame-by-frame inference from `data/experiments/crowd_measurement_m3_4.json`. Previous synthetic estimates have been withdrawn.

| Dataset Sequence | Evaluated Duration | Counting Method | Mean GT | Mean Pred | Bias | MAE | RMSE | MAPE (%) | Pearson $r$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PETS09-S2L1** | 795 frames | **Active Tracks** | 5.85 | 5.92 | **+0.073** | **0.322** | **0.616** | **5.41%** | **0.9205** |
| **PETS09-S2L1** | 795 frames | Raw Detections | 5.85 | 6.64 | +0.794 | 0.887 | 1.297 | 14.92% | 0.8404 |
| **MOT20-02 (Ingress)** | 500 frames | Raw Detections | 33.92 | 31.31 | -2.610 | 3.162 | 3.919 | 9.42% | 0.5115 |
| **MOT20-02 (Ingress)** | 500 frames | Active Tracks | 33.92 | 25.97 | -7.946 | 7.946 | 8.617 | 23.42% | 0.3045 |

---

## 4. Scientific Boundaries & Indicator Categorization

To maintain scientific defensibility, CrowdDNA indicators are categorized into four formal governance tiers:

1. **Category 1: Empirically Validated:**
   - Pedestrian detection counts and bounding boxes evaluated against ground truth.
   - Track continuity, association, and identity persistence metrics.
   - Virtual line directional crossing counts.
2. **Category 2: Literature-Informed Standards:**
   - Fruin Level of Service (LoS E/F) density limits ($> 2.0\text{ ped/m}^2$ warning, $> 4.0\text{ ped/m}^2$ critical) when physical 4-point homography is valid.
   - Walking velocity deceleration ($< 0.8\text{ m/s}$ queueing, $< 0.4\text{ m/s}$ stagnation).
   - Bi-directional stream conflict thresholds based on Helbing et al. lane formation breakdown.
3. **Category 3: Calibrated Engineering Heuristics:**
   - Image-space bounding box coverage proxy ($\sigma_r = \sum A_{bbox} / A_{region}$).
   - Flow alignment order parameter ($\Phi \in [0, 1]$).
   - 3-frame persistence and dual-threshold Schmitt trigger hysteresis.
4. **Category 4: Default Placeholders:**
   - Stationary cluster grouping radii without facility-specific architectural layout.

> [!IMPORTANT]
> **Explicit Boundary Statement:** CrowdDNA provides automated crowd congestion, movement anomaly, and flow rate monitoring. It does **not** claim to measure physical crowd pressure or predict stampedes or physical crowd crush disasters.

---

## 5. Verification & Acceptance Summary

- **M3 Test Suite:** 139 passed, 0 failed.
- **Frontend Test Suite:** 54 passed (including explicit tests verifying zero synthetic fallback generation).
- **Frontend Production Build:** Built cleanly in 134 ms.
- **Static Code Analysis (Ruff):** Passed with 0 errors.
- **End-to-End Integration:** Tested directly through `CrowdFlowPipeline` and `InferenceService`.
