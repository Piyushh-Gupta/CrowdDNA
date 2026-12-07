# CrowdDNA M6 — Measurement Layer & Error Propagation Audit

**Audited Code:** [`crowdflow_dna/measurement/region.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/region.py), [`crowdflow_dna/measurement/temporal.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/temporal.py), [`crowdflow_dna/measurement/schemas.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/schemas.py), [`crowdflow_dna/indicators/definitions.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/indicators/definitions.py)

---

## 1. Measurement Improvements Implemented & Verified in M6

1. **Cross-Region Global Accumulation Leakage Fix (`IND_ACCUMULATION`):** `CrowdAccumulationIndicator` reads `region_occupancy_trends[region_id]` when `region_id != "global"`, computed via `np.polyfit` OLS regression.
2. **Union Bounding-Box Coverage Adoption (`IND_OCCUPANCY`, `IND_BOTTLENECK`, `IND_COMBINED_CONGESTION`):**
   - `RegionMeasurement.bbox_union_coverage_proxy` (`Optional[float] = None`, populated with rasterized mask union in `measure_regions()`) eliminates box-overlap double counting (`1.546x` on `MOT20-05` GT: `0.9940` sum vs `0.6452` union).
   - Production indicators now consume `bbox_union_coverage_proxy` under versioned union thresholds (`m6.union.0.28_0.45_0.62`, `m6.union.0.18_0.30_0.48`, `m6.union.0.35_0.60_0.80`) with safe fallback to legacy `bbox_coverage_proxy` when union is omitted (`None`), while keeping `bbox_coverage_proxy` intact inside frozen `counter.py` (hybrid density floor) and exports.
   - Explicitly distinguished from human body silhouette segmentation and calibrated $\text{ped/m}^2$.
3. **Causal EMA Velocity Smoothing & Stationary Directional Gating:**
   - Added physical time-constant EMA velocity smoothing (`velocity_ema_tau_s = 0.25s`) inside [`RegionManager`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/region.py) to dampen high-frequency bbox localization jitter across sample rates.
   - Raised directional heading floor from `1e-4 px/s` to `moving_speed_thresh = max(1e-4, stagnant_speed_thresh_px_s)` (`5.0 px/s`), stopping stationary jitter from hallucinating counter-flow alerts.
4. **Axial Nematic Order, Signed Radial Divergence & Intra-Frame Speed CV:** Exposed `axial_order_param`, `spatial_divergence_per_s` (`+0.09331 s^-1` expansion vs `-0.10659 s^-1` contraction), and `individual_speed_cv`.

---

## 2. Real-World Trajectory Reference & Overlap Inflation (`MOT20` & `PETS2009`)

| Sequence | Frames (`sr=3`) | GT Mean Count | GT Sum Cov | GT Union Cov | Overlap Inflation (`sum / union`) | GT Mean Speed (`px/s`) | GT Stagnant Ratio | GT Polar Order ($\Phi$) | GT Axial Order ($\Phi_{\text{ax}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MOT20-01`** | 143 | 44.45 | 0.2826 | 0.1897 | **1.491×** | 57.92 | 0.0197 | 0.4396 | 0.5718 |
| **`MOT20-02`** | 50 | 40.88 | 0.2954 | 0.2174 | **1.365×** | 56.01 | 0.0258 | 0.6048 | 0.3518 |
| **`MOT20-03`** | 250 | 96.34 | 0.4043 | 0.3382 | **1.199×** | 29.48 | 0.0193 | 0.7842 | 0.4333 |
| **`MOT20-05`** | 250 | 189.76 | 0.9940 | 0.6452 | **1.546×** | 42.41 | 0.0530 | 0.5966 | 0.3327 |
| **`PETS09-S2L1`** | 265 | 5.60 | 0.0337 | 0.0375 | 0.897× | 30.50 | 0.0814 | 0.4337 | 0.6782 |

### Perception vs GT Error Propagation (Updated With EMA + 5 px/s Gating)
- **`union_cov` vs `sum_cov` MAE (Pred vs GT):** On `MOT20-05`, `union_cov` achieves `MAE = 0.0971` (`r = 0.781`) vs `sum_cov` `MAE = 0.3890` (`r = 0.506`). On `MOT20-01`, `union_cov` achieves `MAE = 0.0242` (`r = 0.9166`).
- **Counterflow Accuracy Improvement on Real Videos:** Adding EMA + `5.0 px/s` stationary gating reduced predicted-vs-GT `counterflow_ratio` MAE on `MOT20-01` (`0.0929 -> 0.0691`), `MOT20-02` (`0.0891 -> 0.0714`), and `MOT20-05` (`0.1271 -> 0.1014`), lifting `IND_COUNTER_FLOW` exact GT agreement on `MOT20-05` from `0.4819` -> **`0.5944`**.

---

## 3. Perturbation Stress-Test Summary (Post-Fix `m6_validation_summary.json`)

| Perturbation | Target Scenario | Occupancy Union Delta | Primary State Agreement |
|---|---|---:|---|
| Missing detection dropout `15%` | `localized_bottleneck` | **`-0.0297`** | Bottleneck `1.0`, Stagnation `1.0` |
| Missing detection dropout `30%` | `localized_bottleneck` | **`-0.0699`** | Bottleneck `1.0`, Stagnation `1.0` |
| Missing detection dropout `50%` | `localized_bottleneck` | **`-0.1436`** | Bottleneck `0.9843`, Stagnation `0.9948` |
| Track ID fragmentation `10%` | `disruptive_counterflow` | — | Counterflow `1.0` (`1` insufficient frame) |
| Track ID fragmentation `25%` | `disruptive_counterflow` | — | Counterflow **`0.5226`** (`1` insufficient frame) |
| Localization jitter `sigma = 5 px` | `disruptive_counterflow` | — | Counterflow **`0.9899`**, Instability **`1.0`** |
| Localization jitter `sigma = 12 px` | `disruptive_counterflow` | — | Counterflow **`0.8844`**, Instability **`0.9032`** *(up from `0.0484` before fixes)* |
