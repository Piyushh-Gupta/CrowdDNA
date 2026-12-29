# CrowdDNA M6 — Experimental & Benchmark Evaluation Results

**Source Data:** [`crowdflow_dna/benchmark/manifests/m6_validation_summary.json`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/manifests/m6_validation_summary.json) (`m6.validation_summary.v2`) & local `data/experiments/m6/m6_full_scientific_report.json`.

> **Scope Reminder:** All confusion-matrix and F1 numbers below evaluate **controlled physics scenarios** (`14` scenario types across parameter-shifted `dev`, `val`, and `held_out` splits) and **reference trajectory error propagation (`MOT20`, `PETS2009`)**. Human behavioural agreement remains **`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`** (`0` rated intervals).

---

## 1. Controlled Held-Out Evaluation (Frozen M5 + M6 Union/EMA Config, `sr=1`)

Evaluated strictly on held-out seeds `(301, 302, 303)` and out-of-distribution `held_out` split physics (`f1_block_bootstrap_95ci` accounts for temporal autocorrelation):

| Indicator | Evidence Classification | Eval Frames | TP / FP / FN / TN | Prec | Rec | Spec | F1 | 95% Block-Bootstrap CI | Bal Acc | AUROC | FA Ep / min (Fr / min) | Delay (s) | tIoU |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`IND_OCCUPANCY`** *(m6.union)* | `REFERENCE_MEASUREMENT_EVALUATED` | 3,600 | 999 / 0 / 0 / 2,601 | 1.0000 | 1.0000 | 1.0000 | **1.0000** | `[1.0000, 1.0000]` | 1.0000 | 1.0000 | `0.00` (`0.00`) | 0.000 | 1.0000 |
| **`IND_ACCUMULATION`** | `REFERENCE_MEASUREMENT_EVALUATED` | 2,790 | 273 / 88 / 30 / 2,399 | 0.7562 | 0.9010 | 0.9646 | **0.8223** | `[0.7359, 0.8819]` | 0.9328 | 0.9832 | `1.72` (`18.93`) | 1.000 | 0.7398 |
| **`IND_MOVEMENT_REDUCTION`** | `REFERENCE_MEASUREMENT_EVALUATED` | 7,164 | 1,002 / 9 / 27 / 6,126 | 0.9911 | 0.9738 | 0.9985 | **0.9824** | `[0.9715, 0.9902]` | 0.9861 | 0.9888 | `0.75` (`0.75`) | 0.300 | 0.9646 |
| **`IND_COUNTER_FLOW`** | `REFERENCE_MEASUREMENT_EVALUATED` | 5,257 | 615 / 0 / 285 / 4,357 | 1.0000 | 0.6833 | 1.0000 | **0.8119** | `[0.7634, 0.8617]` | 0.8417 | 0.8402 | `0.00` (`0.00`) | 0.100 | 0.5297 |
| **`IND_DIVERGENCE`** | `REFERENCE_MEASUREMENT_EVALUATED` | 2,976 | 915 / 603 / 6 / 1,452 | 0.6028 | 0.9935 | 0.7066 | **0.7503** | `[0.7036, 0.7959]` | 0.8500 | 0.8147 | `1.21` (`121.57`) | 0.100 | 0.6566 |
| **`IND_BOTTLENECK`** *(m6.union)* | `CONTROLLED_SCENARIO_VERIFIED` | 3,582 | 390 / 0 / 3 / 3,189 | 1.0000 | 0.9924 | 1.0000 | **0.9962** | `[0.9912, 1.0000]` | 0.9962 | 0.9958 | `0.00` (`0.00`) | 0.100 | 0.9924 |
| **`IND_FLOW_INSTABILITY`** | `CONTROLLED_SCENARIO_VERIFIED` | 3,348 | 452 / 0 / 58 / 2,838 | 1.0000 | 0.8863 | 1.0000 | **0.9397** | `[0.8989, 0.9729]` | 0.9431 | 0.9801 | `0.00` (`0.00`) | 1.933 | 0.8863 |
| **`IND_COMBINED_CONGESTION`** | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` | 4,776 | 303 / 621 / 0 / 3,852 | 0.3279 | 1.0000 | 0.8612 | **0.4939** | `[0.3965, 0.5645]` | 0.9306 | 0.9860 | `1.13` (`78.02`) | 0.000 | 0.9902 |

### Key Scientific Takeaways From Challenging Controls
- **`IND_OCCUPANCY` & `IND_BOTTLENECK`:** `dense_orderly_transit` (`F1=1.0` occupancy positive while `F1=0.9962` bottleneck negative) plus `sustained_stationary` (open-square waiting negative for bottleneck) confirm neither rapid dense walking nor moderate stationary waiting falsely fires `IND_BOTTLENECK`. However, `MOT20`/`PETS2009` lack geometric constriction truth, holding `IND_BOTTLENECK` at `CONTROLLED_SCENARIO_VERIFIED`.
- **`IND_MOVEMENT_REDUCTION`:** `P=0.9911, Sp=0.9985` across `7,164` held-out frames confirms `short_pause_and_jitter`, `detector_dropout_fluctuations`, and `dense_orderly_transit` do not trigger spurious immobility alarms.
- **`IND_COUNTER_FLOW`:** Stationary jitter gating (`>= 5.0 px/s`) + EMA (`0.25s`) lowered episode false alarms to `0.0/min` (`P=1.0`, `Sp=1.0`), while exposing lower recall (`0.6833`) in `multi_factor_congestion_onset` when `~70%` of the crowd stalls `< 5 px/s` and leaves only the opposing stream moving.
- **`IND_DIVERGENCE`:** Evaluating `bidirectional_laminar` cleanly as a non-chaotic negative control reduced synthetic F1 from `1.0` -> `0.7503` (`Sp=0.7066`), quantitatively demonstrating calm 2-way sidewalk false alerts.
- **`IND_COMBINED_CONGESTION`:** Despite `100%` recall on `multi_factor_congestion_onset`, `621` FP frames occur under non-breakdown dense/bidirectional scenarios (`P=0.3279`, `F1=0.4939`).

---

## 2. Dev vs Val Generalization & Rejected Threshold Retuning

| Indicator | `dev` F1 | `val` F1 | `held_out` F1 (Prod) | Dev-Sweep Best -> Held-Out F1 | Adopted? |
|---|---:|---:|---:|---|---|
| **`IND_OCCUPANCY`** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | M6 union defaults kept (`0.28/0.45/0.62`) |
| **`IND_ACCUMULATION`** | 0.8411 | 0.8217 | 0.8223 | 0.8223 (`pers=1`) | Rejected `pers=1` (keep `pers=2` spike protection) |
| **`IND_MOVEMENT_REDUCTION`** | 0.9838 | 0.9838 | 0.9824 | 0.9824 (`pers=1`) | Rejected `pers=1` (keep `pers=3`) |
| **`IND_COUNTER_FLOW`** | 0.8111 | 0.8103 | 0.8119 | 0.8087 (*worse* on held-out) | **REJECTED** |
| **`IND_DIVERGENCE`** | 0.7515 | 0.7508 | 0.7503 | 0.7503 | Kept M5 defaults |
| **`IND_BOTTLENECK`** | 0.9962 | 0.9962 | 0.9962 | 0.9924 (*worse* on held-out) | **REJECTED** |
| **`IND_FLOW_INSTABILITY`** | 0.9274 | 0.9342 | 0.9397 | 0.9408 (`+0.11 pp`) | Rejected (`pers=1` + `+0.11 pp` negligible) |
| **`IND_COMBINED_CONGESTION`** | 0.4927 | 0.4927 | 0.4939 | 0.8707 (`mult=1.25`) | **REJECTED** (refuse synthetic threshold fitting without human GT) |

---

## 3. Sampling-Rate Invariance (`sr=3` vs `sr=1`, Held-Out)

- `IND_OCCUPANCY`: `1.0000` vs `1.0000`
- `IND_ACCUMULATION`: `0.8219` vs `0.8223`
- `IND_MOVEMENT_REDUCTION`: `0.9823` vs `0.9824`
- `IND_COUNTER_FLOW`: `0.8095` vs `0.8119`
- `IND_DIVERGENCE`: `0.7481` vs `0.7503`
- `IND_BOTTLENECK`: `0.9885` vs `0.9962`
- `IND_FLOW_INSTABILITY`: `0.9346` vs `0.9397`
- `IND_COMBINED_CONGESTION`: `0.4964` vs `0.4939`
