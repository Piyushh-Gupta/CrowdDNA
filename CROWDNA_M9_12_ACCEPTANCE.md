# CrowdDNA M9.12 — Predictive Intelligence & Anomaly Detection Acceptance Report

**Status:** `M9.12_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`
**Branch:** `feat/m912-predictive-intelligence` (from verified `develop` [`d286b55`](https://github.com/Piyushh-Gupta/CrowdDNA/commit/d286b55))

---

## 1. Existing Asset Audit & Scientific Methodology

- Audited `crowdflow_dna/model/` (`deployment_model.py`, `temporal_tcn.py`, `baseline_rules.py`, `baseline_ml.py`, `xgboost_ml.py`) and `experiments/deployment_validation/`. Existing classifiers map macroscopic Fruin features into categorical regimes (`Safe`, `Congesting`, `Severe Gridlock`) tied to synthetic/heuristic thresholds lacking external human behavioral labels (`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`).
- Rather than repurposing unvalidated safety-regime labels, M9.12 builds **evidence-based short-horizon pedestrian occupancy trend extrapolation (`+5s` to `+30s`) and historical-baseline anomaly detection** on verified temporal observations, evaluated against authentic `MOT20` (`MOT20-01`, `MOT20-02`, `MOT20-03`, `MOT20-05`) and `PETS2009-S2L1` ground-truth trajectory counts at `1.0 Hz`.

---

## 2. Delivered Capabilities & Architecture

### Backend (`crowdflow_dna/predictive/`, `alerts/`, `api/routes/predictive.py`, `api/routes/live.py`)
- **Gap-Aware Causal Feature Extraction (`predictive/features.py`):** Extracts scene- and zone-scoped occupancy, rate-of-change (`dN/dt`), rolling mean/std, EMA, causal median, MAD, robust z-score, and movement proxies (`stagnant_ratio`, `counterflow_ratio`, `flow_order_param`, `bbox_coverage_proxy`). Stale/invalid rows are dropped; observation gaps (`> gap_threshold_s`) reset rolling history and slopes without ever interpolating across missing frames.
- **Statistical Baselines & Fail-Closed Forecaster (`predictive/forecaster.py`):** Compares `last_value_persistence`, `damped_linear_trend`, and `damped_holt_conformal` with causal walk-forward conformal residual prediction intervals (`80%` and `95%` quantile widths scaled by horizon step `sqrt(k)`, clamped `>= 0`). Fails closed (`status = "INSUFFICIENT_DATA"`, empty `points`) whenever trailing contiguous history has fewer than `8` observations or insufficient duration.
- **Explainable Temporal Anomaly Detector (`predictive/anomaly.py`):** Detects sustained `occupancy_surge`, `accumulation_spike`, and `movement_pattern_shift` intervals using configurable robust MAD z-threshold (`z_threshold`) and minimum duration (`persistence_s`), emitting traceable baseline medians, MAD values, robust z-scores, calibration flags, and scientific limitations.
- **APIs & M9.11 Experimental Rule Integration (`api/routes/predictive.py`, `alerts/`, `routes/live.py`):**
  - Authorized `GET /api/predictive/analyze` (`job_id`, `session_id`, `camera_id`, optional `zone_id`) with `_require_local` and cross-owner `404` isolation, `GET /api/predictive/evaluation`, and admin/operator `POST /api/predictive/evaluation/run` (`403` for `viewer`).
  - Added `predictive_anomaly` (`state_in`) rules classified strictly as `experimental_indicator` with `EXPERIMENTAL_ALERT_NOTICE`, evaluated inside `LiveSession`'s bounded 60-observation ring buffer only when enabled.

### Frontend (`frontend/src/features/predictive/`, `analytics/`, `alerts/`)
- **SCMS `/analytics?view=predictive` Workspace (`PredictiveAnalyticsPanel.tsx`):**
  - Prominent epistemic disclaimer (`PREDICTIVE_DISCLAIMER`).
  - Interactive artifact picker (completed upload jobs, recorded live sessions, managed cameras), horizon (`+5s`..`+30s`), z-threshold, persistence, and zone scope controls.
  - Visual separation in SVG timeline: solid observed occupancy series (`HISTORICAL OBSERVATIONS`) left of the dashed vertical forecast origin vs dashed damped Holt forecast curve, dotted persistence baseline, and shaded 80%/95% conformal intervals (`EXPERIMENTAL FORECAST`) on the right — or explicit `INSUFFICIENT_DATA` notice when history is insufficient.
  - Explainable anomaly cards and Offline Ground-Truth Benchmark table + `"Predictive anomaly proxy (Exp.)"` selector option in `AlertRulesPanel`.

---

## 3. Reproducible Benchmark Results (`MOT20` & `PETS2009-S2L1`)

Evaluated deterministically across **2,280 total evaluation windows** (`1.0 Hz`, horizons `5.0s`, `10.0s`, `15.0s`) on `MOT20-01`, `MOT20-02`, `MOT20-03`, `MOT20-05`, and `PETS2009-S2L1` using chronological 50%/50% holdouts for statistical baselines and Leave-One-Sequence-Out (LOSO) training for `ridge_ar_lags`:

| Model | Split Strategy | Windows (`N`) | Mean MAE (ped) | Mean RMSE (ped) | sMAPE (%) | PI80 Cov. | PI95 Cov. |
|---|---|---:|---:|---:|---:|---:|---:|
| `damped_holt_conformal` | Chronological holdout | 570 | 10.897 | 12.713 | 16.02% | 71.4% | 83.8% |
| `damped_linear_trend` | Chronological holdout | 570 | 10.663 | 13.392 | 17.54% | 71.2% | 82.5% |
| `last_value_persistence` | Chronological holdout | 570 | 11.651 | 13.154 | 16.02% | 73.7% | 84.4% |
| `ridge_ar_lags` | Leave-One-Sequence-Out | 570 | 12.063 | 13.879 | 17.17% | 63.7% | 77.7% |

Key finding: Simple statistical damped baselines outperform the cross-sequence Ridge lag ML model across heterogeneous crowd densities, while conformal interval coverage (`71.4%`/`83.8%` vs nominal `80%`/`95%`) reflects non-stationary transition under-coverage — directly confirming why forecasts are flagged experimental.

---

## 4. Verification Results

- **Backend Ruff:** `ruff check crowdflow_dna/ tests/ training/` → **`0` errors**
- **Backend Pytest (authentic `deployment.pt`):** `pytest tests/ -rs -q` → **`1,074 passed, 0 failed, 0 skipped`** (`222.97 s`, including `tests/test_m912_predictive_analytics.py` `5/5`)
- **Frontend Production Build (`tsc -b && vite build`):** **Exited `0`** (`0` errors)
- **Frontend Lint (`oxlint`):** **`0` errors** (`14` pre-existing `react(only-export-components)` warnings in unrelated files)
- **Frontend Vitest (`npm test`):** **`34` test files / `180` tests passed** (`11.37 s`, including `src/features/predictive/predictive.test.tsx` `2/2`)
- **Real-Browser GPU QA (`http://127.0.0.1:8012`, `1440×900` Light/Dark & `390×844` Mobile):**
  - Registered `North Predictive RTSP` (`rtsp_gate`), caught and resolved `camera_id` argument swap `HTTP 500` in `routes/predictive.py`, verified pre-stream `GET /api/predictive/analyze?camera_id=...` returns `HTTP 200` with `INSUFFICIENT_DATA`, streamed RTSP footage (`70` observations @ `~12.2 FPS`), verified post-stream `camera_id` and `session_id` forecasts (`HTTP 200`, `27 peds`, `+1.38 /s`, separated `HISTORICAL OBSERVATIONS` vs dashed `EXPERIMENTAL FORECAST (+15s)` chart), verified MOT20/PETS2009 benchmark table & `POST /api/predictive/evaluation/run` (`HTTP 200`), created `predictive_anomaly` alert rule (`HTTP 201`), verified Light/Dark `1440×900` and `390×844` mobile layout with zero horizontal overflow (`data/m912/screenshots/`).

---

## 5. Known Limitations
1. Real ground-truth benchmarks evaluate short-horizon pedestrian count extrapolation only; crowd panic, injury, or incident causality remain unvalidated without human behavioral annotations (`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`).
2. Under uncalibrated cameras, density and speed-shift anomaly explanations describe image-space proxies rather than physical metric units (`m/s`, `ped/m^2`).
3. Causal conformal intervals under-cover during rapid arrivals/departures (`71.4%` empirical PI80 vs nominal `80%`).
