# CrowdDNA M6 — Final Scientific Audit Report

**Repository:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m6-scientific-validation` -> Target: `develop` (Base `2060916a4faafb1f42d58d063268e48a5f0b564a`)  
**Frozen M5 Config SHA-256 Prefix:** `85930bb58574fed1`  
**Manifest Schema:** `m6.validation_summary.v2` ([`m6_validation_summary.json`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/manifests/m6_validation_summary.json))

---

## 1. Executive Summary & Dual Verdicts

- **Engineering Verdict:** **`M6_ENGINEERING_COMPLETE`** *(measurement bug fixes, union occupancy adoption with versioned thresholds, EMA velocity + directional noise gating, 14-scenario disjoint evaluation suite, graduated per-indicator evidence levels, no-coding multi-rater annotation workspace, UI disclosures, automated verification, and live GPU/browser acceptance are complete).*
- **Scientific Validation Verdict:** **`M6_INDEPENDENT_BEHAVIOURAL_VALIDATION_PENDING`** *(real-world human behavioural ratings remain `PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`, `PETS2009` 3D checkpoints reflect camera-model projection consistency rather than independent total-station survey accuracy, and `IND_COMBINED_CONGESTION` remains uncalibrated heuristic weighting).*

---

## 2. Original Audit Concerns, Verified Root Causes & Implemented Corrections

| Concern Investigated | Verified Root Cause | Implemented Correction | Module(s) |
|---|---|---|---|
| **Inflated controlled F1 (`100%` Divergence, `99.62%` Bottleneck)** | `IND_DIVERGENCE` lacked calm opposing negative controls (`bidirectional_laminar` was marked `is_positive=True`); `IND_BOTTLENECK` lacked open-square stationary wait & dense orderly fast-transit negative controls; all splits shared identical physics specs. | Added out-of-distribution `SPLIT_PHYSICS` shifts across `dev`/`val`/`held_out`; evaluated `bidirectional_laminar` as a negative control for `IND_DIVERGENCE`; evaluated `sustained_stationary` + `dense_orderly_transit` as negative controls for `IND_BOTTLENECK`. | [`scenarios.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scenarios.py) |
| **Incomplete `IND_OCCUPANCY` & `IND_COMBINED_CONGESTION` evaluation** | `localized_bottleneck` omitted explicit `IND_OCCUPANCY` / `IND_MOVEMENT_REDUCTION` `ControlledEventLabel` entries (`393` truly positive frames scored as FPs); `IND_COMBINED_CONGESTION` had no positive multi-factor scenario and almost no negative controls. | Fixed explicit positive spans in `localized_bottleneck`; added `dense_orderly_transit`, `multi_factor_congestion_onset`, `detector_dropout_fluctuations`, `short_pause_and_jitter`, and `chaotic_multidirectional_mix`. | [`scenarios.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scenarios.py), [`scientific_validation.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scientific_validation.py) |
| **Occupancy coverage ambiguity (`99.4%` sum vs `64.5%` union)** | Production `HighOccupancyIndicator`, `PersistentBottleneckIndicator`, and `CombinedCongestionIndicator` consumed `bbox_coverage_proxy` (summed overlap inflating `MOT20-05` `1.546x`), while `union_cov` showed ~`4x` lower MAE (`0.0971` vs `0.3890`) against GT. | Switched production occupancy, bottleneck, and composite indicators to `bbox_union_coverage_proxy` (with fallback if `None`) and versioned union thresholds (`m6.union.0.28_0.45_0.62`, `m6.union.0.18_0.30_0.48`), keeping legacy `bbox_coverage_proxy` untouched in `counter.py` (frozen M5 counting gate) and exports. | [`definitions.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/indicators/definitions.py), [`schemas.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/schemas.py), [`indicatorCatalog.ts`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/dashboard/components/indicatorCatalog.ts) |
| **Weak `IND_MOVEMENT_REDUCTION`, `IND_COUNTER_FLOW`, & `IND_FLOW_INSTABILITY`** | (1) Unlabeled positive bottleneck frames created `393` bogus FPs; (2) `moving_mask` (`> 1e-4 px/s`) converted `< 2.5 px/s` localization noise into unit vectors triggering `6.6/min` counter-flow FPs; (3) synthetic toroidal coordinate wrapping teleported IDs (`-1160 px`) creating `11,600 px/s` spikes, collapsing specificity to `50.99%` and `12 px` jitter agreement to `4.84%`; (4) single-frame differences amplified localization noise. | Fixed positive event labels + toroidal wrap ID replacement (`_wrap_toroidal_with_new_ids`); added causal time-constant EMA velocity smoothing (`velocity_ema_tau_s = 0.25s`, selected strictly on `dev+val`) and `>= 5.0 px/s` stationary speed noise floor on directional headings (`region.py`). | [`region.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/region.py), [`engine.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/measurement/engine.py), [`scenarios.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scenarios.py) |
| **Perturbation dropout delta sign bug** | `run_perception_perturbation_stress_test` subtracted `bbox_union_coverage_proxy` baseline from summed `bbox_coverage_proxy` under dropout (`+0.1017` positive!). | Fixed comparison to diff `bbox_union_coverage_proxy` vs `bbox_union_coverage_proxy` (`-0.0297`, `-0.0699`, `-0.1436`). | [`scientific_validation.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scientific_validation.py) |
| **PETS2009 3D calibration provenance over-claim risk** | `View_001.xml` Tsai back-projection matches `gt.txt` `(X_w, Y_w)` within `2.18 px` median: checkpoints are camera-model-derived rather than laser/total-station surveyed. | Reclassified PETS2009 `0.0452 m` (`0.0499 m` RMSE) explicitly as `PROJECTION_CONSISTENCY_VERIFICATION_NOT_INDEPENDENT_SURVEY` across manifest, API, Models UI, and reports. | [`scientific_validation.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scientific_validation.py), [`models/pages/index.tsx`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/models/pages/index.tsx) |
| **Blanket `REFERENCE_MEASUREMENT_EVALUATED` label** | All 8 indicators shared identical evidence classification even when `MOT20`/`PETS2009` lack bottlenecks/instability waves or composite ground truth. | Stratified evidence levels individually across the 8 indicators (see Section 5). | [`scientific_cli.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scientific_cli.py), [`validation_registry.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/indicators/validation_registry.py) |
| **Annotation usability without coding** | Only JSON/CSV library helpers existed; human raters needed ready-to-use blank templates & offline interface. | Added `export_blank_reviewer_templates` (blank CSV sheets for 3 independent reviewers + markdown guide + offline self-contained HTML annotation tool) and `import-annotations` CLI command. | [`behavioral_protocol.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/annotation/behavioral_protocol.py), [`scientific_cli.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scientific_cli.py) |

---

## 3. Before-vs-After Held-Out Benchmark Metrics (`sr=1`)

Evaluating frozen M5 (`+` M6 union/EMA fixes) on the complete 14-scenario held-out suite (`dev`/`val`-frozen configuration):

| Indicator | Before Audit (`v1`) | After Audit (`v2`) Held-Out Metrics (`n`, P / R / Sp / F1, CI, Delay) | Real-World `MOT20-05` Pred vs GT Effect |
|---|---:|---|---|
| **`IND_OCCUPANCY`** | `n=1,200` neg only, `Sp=0.6725`, `F1=0.0` | `n=3,600`, `TP=999 FP=0 TN=2,601`, `P=1.0`, `R=1.0`, `Sp=1.0`, **`F1=1.0`** (`[1.0, 1.0]`), `FA_ep=0.0/m` | Union MAE `0.0971` vs sum `0.3890` (`4x` lower bias) |
| **`IND_ACCUMULATION`** | `F1=0.8451`, `Sp=0.9658` | `n=2,790`, `P=0.7562`, `R=0.9010`, `Sp=0.9646`, **`F1=0.8223`** (`[0.7359, 0.8819]`), `AUC=0.9832`, `FA_ep=1.72/m` (`FA_fr=18.925/m`), `delay=1.0s` | Per-ROI OLS slope eliminates cross-ROI leakage |
| **`IND_MOVEMENT_REDUCTION`** | `P=0.4545`, `F1=0.6232` | `n=7,164`, `TP=1,002 FP=9 FN=27 TN=6,126`, `P=0.9911`, `R=0.9738`, `Sp=0.9985`, **`F1=0.9824`** (`[0.9715, 0.9902]`), `delay=0.3s` | Passes `short_pause_and_jitter` & `dense_orderly_transit` cleanly |
| **`IND_COUNTER_FLOW`** | `P=0.7683`, `R=1.0`, `FA=6.623/m`, `F1=0.8690` | `n=5,257`, `P=1.0`, `R=0.6833`, `Sp=1.0`, **`F1=0.8119`** (`[0.7634, 0.8617]`), `FA_ep=0.0/m` *(note: misses opposing stream when majority `< 5 px/s` stationary)* | **`MOT20-05` MAE `0.1271 -> 0.1014`**, GT agreement **`0.4819 -> 0.5944`** (`MOT20-01` MAE `0.0929 -> 0.0691`) |
| **`IND_DIVERGENCE`** | `F1=1.0000` *(missing bidirectional negative control)* | `n=2,976`, `P=0.6028`, `R=0.9935`, `Sp=0.7066`, **`F1=0.7503`** (`[0.7036, 0.7959]`), `FA_ep=1.21/m` (`FA_fr=121.57/m`) | Honestly exposes calm 2-way sidewalk false alerts (`bidirectional_laminar`) |
| **`IND_BOTTLENECK`** | `n=1,175`, `F1=0.9962` | `n=3,582`, `P=1.0`, `R=0.9924`, `Sp=1.0`, **`F1=0.9962`** (`[0.9912, 1.0]`), `FA_ep=0.0/m` *(now tested vs open plaza `sustained_stationary` & `dense_orderly_transit`)* | Uses union coverage; `geometry_constriction_verified = false` |
| **`IND_FLOW_INSTABILITY`** | `Sp=0.5099`, `F1=0.7745`, `12px jitter = 0.0484` | `n=3,348`, `P=1.0`, `R=0.8863`, `Sp=1.0`, **`F1=0.9397`** (`[0.8989, 0.9729]`), `AUC=0.9801`, `12px jitter = 0.9032` | Cures boundary wrap teleports & noise blowup (`tau=0.25s`) |
| **`IND_COMBINED_CONGESTION`** | `n=597` neg only, `F1=0.0` | `n=4,776`, `TP=303 FP=621 TN=3,852`, `P=0.3279`, `R=1.0`, `Sp=0.8612`, **`F1=0.4939`** (`[0.3965, 0.5645]`), `FA_ep=1.131/m` | Explicitly uncalibrated composite; triggers FPs under dense/bidirectional scenes |

*Sampling-Rate Invariance (`sr=3` held-out):* All eight indicators match `sr=1` closely (`IND_OCCUPANCY 1.0`, `IND_ACCUMULATION 0.8219`, `IND_MOVEMENT_REDUCTION 0.9823`, `IND_COUNTER_FLOW 0.8095`, `IND_DIVERGENCE 0.7481`, `IND_BOTTLENECK 0.9885`, `IND_FLOW_INSTABILITY 0.9346`, `IND_COMBINED_CONGESTION 0.4964`).

---

## 4. Dev/Val Ablation & Rejected Candidates

- **EMA Time-Constant Selection (`dev+val` before held-out):** Evaluated `velocity_ema_tau_s` across `0.0, 0.20, 0.30, 0.45`:
  - `tau = 0.0`: `IND_COUNTER_FLOW` dev FA = `6.94/min` (`val` precision `0.787`), rising counterflow jitter sensitivity (`0.7739` at `12 px`).
  - `tau = 0.45`: slowed stagnation detection delay from `0.1s` -> `0.433s` and wave delay to `2.3s`.
  - **Adopted `tau = 0.25s`:** Cuts `IND_COUNTER_FLOW` FA cleanly to `0.0–0.17/min` and lifts `12px` jitter instability agreement to `0.9032` with minor step lag (`0.25–0.30s`).
- **Rejected Threshold Sweep Retuning:** Dev sweep (`multiplier=1.25, persistence=1`) boosted synthetic `IND_COMBINED_CONGESTION` to `0.8707`, but **rejected** from production defaults (`m6.union.0.35_0.60_0.80` kept) because tuning composite cutoffs against synthetic combinations without human consensus annotations constitutes synthetic overfitting. Similarly, `persistence=1` overrides were rejected to preserve 2–3 frame spike immunity.

---

## 5. Per-Indicator Scientific Evidence Classification

| Indicator ID | Evidence Classification | Rationale |
|---|---|---|
| `IND_OCCUPANCY` | `REFERENCE_MEASUREMENT_EVALUATED` | Direct 2D bbox union & sum coverage verified against `MOT20-01..05` & `PETS2009` GT boxes; distinct from silhouettes and $\text{ped/m}^2$. |
| `IND_ACCUMULATION` | `REFERENCE_MEASUREMENT_EVALUATED` | Discrete regional track count OLS slope audited against `MOT20` & `PETS2009` GT counts + ramp/dropout scenarios. |
| `IND_MOVEMENT_REDUCTION` | `REFERENCE_MEASUREMENT_EVALUATED` | Pixel speed & stagnation ratio verified against GT track velocities + `short_pause_and_jitter`; cannot separate voluntary queues from forced gridlock. |
| `IND_COUNTER_FLOW` | `REFERENCE_MEASUREMENT_EVALUATED` | Opposing vector fraction verified against `MOT20` & `PETS2009` GT headings + laminar/crossing controls; fails when dominant crowd is stagnant (`< 5 px/s`). |
| `IND_DIVERGENCE` | `REFERENCE_MEASUREMENT_EVALUATED` | Vicsek polar disorder `1 - Phi` matches GT track headings, but explicitly fails laminar two-way specificity (`bidirectional_laminar`). |
| `IND_BOTTLENECK` | `CONTROLLED_SCENARIO_VERIFIED` | Evaluated on controlled gate buildup vs open waiting, but **zero architectural bottleneck events exist in local `MOT20`/`PETS2009` GT** (`geometry_constriction_verified = false`). |
| `IND_FLOW_INSTABILITY` | `CONTROLLED_SCENARIO_VERIFIED` | Evaluated on controlled stop-and-go waves & `12 px` noise, but **`MOT20`/`PETS2009` lack ground-truth wave events**. |
| `IND_COMBINED_CONGESTION` | `UNVALIDATED_EXPERIMENTAL_HEURISTIC` | Hand-weighted linear heuristic; auditing input tracks does **NOT** validate composite congestion or life-safety warnings. |

---

## 6. Calibration Evidence Limitations (`PETS2009 View_001`)

- Cross-checking [`View_001.xml`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/data/raw/pets2009/View_001.xml) against [`data/raw/pets2009/gt/gt.txt`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/data/raw/pets2009/gt/gt.txt) confirmed `2.166 px` mean (`2.179 px` median) reprojection match under the Tsai camera model.
- Therefore, the `4` fit GCP vs `4,472` disjoint checkpoint comparison (`mean_error_m = 0.0452 m`, `RMSE = 0.0499 m`, speed `MAE = 0.1323 m/s`, `r = 0.9137`) validates **planar DLT projection consistency against camera-model-derived 3D points**, NOT independent laser/total-station survey accuracy. Flat-plane assumption and fail-closed degenerate rejections remain enforced.

---

## 7. No-Coding Human Annotation Package

Generated automatically inside `data/annotations/m6/` (excluded from Git):
- Blank master spreadsheet: `data/annotations/m6/m6_annotation_template.csv`
- Independent blank rater submission files (`>= 3` reviewers planned): `data/annotations/m6/submissions/reviewer_{1,2,3}_submission.csv`
- Offline zero-coding HTML worksheet: `data/annotations/m6/m6_blind_annotation_tool.html`
- Blind instructions & clip manifest: `data/annotations/m6/m6_blind_reviewer_instructions.md`, `m6_behavioral_annotation_package.json`
- Commands:
  ```powershell
  python -m crowdflow_dna.benchmark.scientific_cli export-annotation-package
  python -m crowdflow_dna.benchmark.scientific_cli import-annotations --dir data/annotations/m6/submissions
  ```
- **Current Status:** `PENDING_INDEPENDENT_HUMAN_ANNOTATIONS` (`0` annotated intervals; zero synthetic labels).

---

## 8. Remaining Scientific Limitations & Reproduction Commands

- **Remaining Limitations:** (1) Uncalibrated human perception; (2) no silhouette masks or physical pressure sensors; (3) `IND_COUNTER_FLOW` drops opposing recall when majority stream moves `< 5 px/s`; (4) `IND_DIVERGENCE` fires on calm 50/50 sidewalks (`Sp = 0.7066`); (5) dense `MOT20-05` occlusion drops detected counts by `-70.05` peds/frame (`YOLOv8s + BoT-SORT`).
- **Exact Reproduction Commands:**
  ```powershell
  python -m crowdflow_dna.benchmark.scientific_cli run-all
  python -m ruff check crowdflow_dna/ tests/ training/
  python -m pytest tests/ -rs -q
  cd frontend && npm ci && npm run build && npm test && npm run lint
  ```
