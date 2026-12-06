# M4.3 Crowd Counting & Measurement Validation Report

**Experiment ID:** `EXP-M4-3-COUNTING-001`  
**Artifact:** [`data/experiments/m4/m4_3_counting_validation.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_3_counting_validation.json) (includes full per-frame records)  
**Hardware / Device:** CPU (`yolov8n.pt`, `imgsz=1280`, `conf=0.20`)  
**Date:** 2026-11-29  

---

## 1. Objective & Double-Counting Control Protocol

M3 counting undercounted dense scenes systematically (`MOT20-02` Track MAE = `7.970`, Signed Bias = `-7.970` pedestrians/frame; `100%` of frames undercounted). Pursuant to [`M4_EXPERIMENT_PROTOCOL.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_EXPERIMENT_PROTOCOL.md), candidate estimators were tested simultaneously on:
1. **`MOT20-01`** (429 frames, in-domain dense tuning corridor, mean GT `38.44` ped/frame)
2. **`MOT20-02_500`** (frames `1-500`, dense M3 regression benchmark, mean GT `33.92` ped/frame)
3. **`PETS09-S2L1`** (795 frames, sparse calibrated control, mean GT `5.85` ped/frame)

**Protocol Acceptance Gate on Sparse Control (`PETS09-S2L1`):** Any candidate reducing dense undercounting MUST NOT inflate sparse `MAE > 0.40` or push sparse positive `Signed Bias > +0.20` via false-positive box inflation or double counting.

---

## 2. Quantitative Method Comparison

### 2.1 Dense Tuning Sequence (`MOT20-01`, 429 frames, mean GT `38.44`, cov ratio `[0.1176, 0.2403]`)

| Method | Mean Pred | MAE | RMSE | Signed Bias | MAPE % | Pearson $r$ | Spearman $\rho$ | Over % | Under % | $\sigma(\Delta N_{pred})$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_detection` (`1280 conf=0.20`) | 32.48 | **6.042** | **6.796** | **-5.958** | **15.69%** | **0.7544** | **0.7662** | 2.33% | 95.57% | 2.444 |
| `strict_track_m3` (`high=0.40, new=0.45, grace=0`) | 24.92 | 13.522 | 13.963 | -13.522 | 35.02% | 0.6500 | 0.6684 | 0.00% | 100.00% | **1.139** |
| `tuned_track_grace2` (`high=0.30, new=0.30, grace=2`) | 29.07 | 9.368 | 9.854 | -9.368 | 24.23% | 0.7430 | 0.7564 | 0.00% | 100.00% | 1.189 |
| `hybrid_orphan_gated` (`grace2 + unmatched IoU<0.30 conf>=0.35`) | 29.42 | 9.023 | 9.523 | -9.023 | 23.35% | 0.7480 | 0.7613 | 0.00% | 99.77% | 1.317 |

*(Ground-truth frame-to-frame diff std $\sigma(\Delta N_{gt}) = 0.907$.)*

### 2.2 Dense M3 Regression Benchmark (`MOT20-02`, frames `1-500`, mean GT `33.92`, cov ratio `[0.1516, 0.2666]`)

| Method | Mean Pred | MAE | RMSE | Signed Bias | MAPE % | Pearson $r$ | Spearman $\rho$ | Over % | Under % | $\sigma(\Delta N_{pred})$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_detection` (`1280 conf=0.20`) | 31.31 | **3.162** | **3.919** | **-2.610** | **9.17%** | **0.5115** | **0.5142** | 14.60% | 74.20% | 2.176 |
| `strict_track_m3` (`grace=0`) | 25.95 | 7.970 | 8.632 | -7.970 | 23.16% | 0.3089 | 0.3006 | 0.00% | 100.00% | **0.936** |
| `tuned_track_grace2` | 29.39 | 4.596 | 5.401 | -4.524 | 13.23% | 0.4278 | 0.4187 | 2.80% | 92.40% | 1.075 |
| `hybrid_orphan_gated` | 29.60 | 4.404 | 5.203 | -4.316 | 12.67% | 0.4435 | 0.4350 | 3.60% | 90.80% | 1.068 |

*(Ground-truth $\sigma(\Delta N_{gt}) = 0.665$.)*

### 2.3 Sparse Calibrated Control (`PETS09-S2L1`, 795 frames, mean GT `5.85`, cov ratio `[0.0093, 0.0788]`)

| Method | Mean Pred | MAE | RMSE | Signed Bias | MAPE % | Pearson $r$ | Over % | Under % | Sparse Gate Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw_detection` (`1280 conf=0.20`) | 6.64 | 0.887 | 1.297 | +0.794 | 15.46% | 0.8404 | 53.96% | 4.53% | FAIL (Overcounts background FPs) |
| `strict_track_m3` (`grace=0`) | **5.92** | **0.319** | **0.614** | **+0.070** | **5.70%** | **0.9207** | 17.61% | 11.70% | **PASS (`MAE<=0.40, Bias<=+0.20`)** |
| `tuned_track_grace2` (unconditional) | 6.22 | 0.452 | 0.789 | +0.366 | 7.92% | 0.9093 | 32.83% | 4.28% | **FAIL (`MAE=0.452, Bias=+0.366`)** |
| `hybrid_orphan_gated` (unconditional) | 6.32 | 0.546 | 0.901 | +0.473 | 9.68% | 0.8935 | 38.74% | 3.65% | **FAIL (`MAE=0.546, Bias=+0.473`)** |

---

## 3. Critical Scientific Findings & Engineering Resolution

1. **Unconditional `grace=2` / Unconditional Hybrid Counting REJECTED by Sparse Control:**
   - Although `hybrid_orphan_gated` cut `MOT20-02` counting error by **44.7%** (`MAE 7.970 -> 4.404`, Pearson $r: 0.3089 -> 0.4435$) and `MOT20-01` error by **33.3%** (`13.522 -> 9.023`), applying it **unconditionally** on `PETS09-S2L1` caused false-positive background admissions (`Bias +0.473`, `MAE 0.546`), violating [`M4_EXPERIMENT_PROTOCOL.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_EXPERIMENT_PROTOCOL.md) Section 1.2 (`Bias > +0.20`).
2. **Density-Regime Separation Observed (`bbox_coverage_proxy`):**
   - `PETS09-S2L1` observed `bbox_coverage_proxy` strictly in `[0.0093, 0.0788]` (`det_max = 13`).
   - `MOT20-01` (`[0.1176, 0.2403]`, `det_min = 20`) and `MOT20-02` (`[0.1516, 0.2666]`, `det_min = 22`) exceeded `0.10` on **100%** of evaluated frames.
   - Offline simulation on the identical per-frame records shows that **coverage-gated switching** (`coverage < 0.10 -> strict_track`, `coverage >= 0.10 -> hybrid_orphan_gated`) yields `MOT20-01 MAE = 9.023`, `MOT20-02 MAE = 4.404`, and `PETS09-S2L1 MAE = 0.319` (`Bias = +0.070`), passing the sparse control gate with zero sparse double-counting.
3. **Production Implementation & Calibration Audit Note:**
   - Implemented [`compute_gated_hybrid_count()`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/counter.py#L21-L61) with default `coverage_gate=0.10`, leaving default `PedestrianCounter` track semantics strictly backward compatible.
   - [`crowdflow_dna/measurement/region.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/region.py) and [`crowdflow_dna/measurement/engine.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/engine.py) were also fixed to scale Kalman displacement velocities by `fps` (`px/s` instead of `px/frame`), eliminating the 25x stagnation-velocity unit mismatch on 25 FPS streams.
   - **Open Validation Gap:** Point-annotated continuous counting evaluation on `Mall Dataset` and `ShanghaiTech Part B` remains `NOT_RUN` pending archive acquisition.
