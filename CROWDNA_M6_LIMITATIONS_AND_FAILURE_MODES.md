# CrowdDNA M6 — Scientific Limitations, Epistemic Boundaries & Failure Modes

---

## 1. Mandatory Epistemic Guardrails & Non-Supported Claims

CrowdDNA **must never** be presented or deployed as:
1. A life-safety certification tool, structural crowd-crush predictor ($\text{kg/m/s}^2$), or medical/injury risk scorer.
2. A replacement for certified stadium/transit safety officers or physical crowd-control engineering audits.
3. A calibrated classifier validated against human behavioural perception while [`m6_validation_summary.json`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/manifests/m6_validation_summary.json#L34-L41) reports `human_behavioural_validation_gate.status = "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS"` (`annotated_intervals = 0`).

Every UI panel ([`indicatorCatalog.ts`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/dashboard/components/indicatorCatalog.ts), [`CrowdIntelligenceCard.tsx`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/dashboard/components/CrowdIntelligenceCard.tsx), [`models/pages/index.tsx`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/models/pages/index.tsx)) and API schema ([`GET /system/validation`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/routes/system.py)) exposes **`whatCannotBeConcluded`** and graduated evidence levels (`REFERENCE_MEASUREMENT_EVALUATED` for `IND_OCCUPANCY`, `IND_ACCUMULATION`, `IND_MOVEMENT_REDUCTION`, `IND_COUNTER_FLOW`, `IND_DIVERGENCE`; `CONTROLLED_SCENARIO_VERIFIED` for `IND_BOTTLENECK`, `IND_FLOW_INSTABILITY`; `UNVALIDATED_EXPERIMENTAL_HEURISTIC` for `IND_COMBINED_CONGESTION`).

---

## 2. Documented Failure Modes Verified in M6 Experiments

| Failure Mode | Affected Component / Indicator | Observed Quantitative Impact | Mitigation Applied in M6 |
|---|---|---|---|
| **Overlap box saturation vs silhouettes** | `IND_OCCUPANCY` | Legacy `sum_cov` hits `0.994` (`MOT20-05`) while geometric union is `0.645` (`1.546x`); even `union_cov` remains coarse bbox area, not silhouette occupancy. | Production switched to `bbox_union_coverage_proxy` (`m6.union.0.28_0.45_0.62`), cutting `MOT20-05` MAE `4x`; UI distinguishes bbox union vs silhouettes vs $\text{ped/m}^2$. |
| **Orderly opposing lanes triggering "Divergence"** | `IND_DIVERGENCE` (`1 - Phi_polar`) | Fires `HIGH/CRITICAL` on calm 50/50 separated lanes (`bidirectional_laminar` controlled specificity `70.66%`) and `MOT20-01` corridor; saturates `~1.0` on radial expansion and contraction alike. | Renamed display label to **Directional Flow Disorder (Polar Proxy)**; added `axial_order_param` and `spatial_divergence_per_s` (`+0.0933` vs `-0.1066 s^-1`). |
| **Symmetric & stagnant counterflow limitations** | `IND_COUNTER_FLOW` | Equal `50/50` streams collapse `\|\|mean_u\|\| <= 0.1` (`0.0`); additionally, filtering `< 5 px/s` stationary noise causes recall drops (`0.6833`) when ~70% of a corridor is stalled (`< 5 px/s`) while an opposing lane walks through. | Added `5.0 px/s` stationary floor + `tau=0.25s` EMA (`MOT20-05` GT agreement `0.4819 -> 0.5944`); documented majority-stall limitation explicitly. |
| **Architectural geometry blindness** | `IND_BOTTLENECK` (`union_cov * stag`) | Cannot distinguish doorway funnels from open waiting queues; `MOT20`/`PETS2009` lack bottleneck ground-truth events. | Relabeled to **Crowd Concentration & Slowdown Index** (`CONTROLLED_SCENARIO_VERIFIED`); added `geometry_constriction_verified: false`. |
| **Spatial mean variance cancellation & jitter** | `IND_FLOW_INSTABILITY` | Averaging ~`150+` tracks in `MOT20-05` drives temporal variance near zero (`228/239` `NORMAL`), and no local wave GT exists (`CONTROLLED_SCENARIO_VERIFIED`). | Added causal EMA velocity smoothing (`tau = 0.25s`) boosting `12 px` jitter agreement to `0.9032` and added `individual_speed_cv`. |
| **Dense occlusion selection bias** | `YOLOv8s + BoT-SORT` frozen M5 | Under-counts `MOT20-05` by `-70.05` peds/frame (`bias = -12.85` on `MOT20-01`), biasing observed speeds upward `+22.7 to +25.1 px/s`. | Quantified in `MOT20` propagation error audit; surfaced missing-data fallbacks. |
| **Composite heuristic false positives** | `IND_COMBINED_CONGESTION` | Uncalibrated weights yield `32.79%` precision (`621` FPs across dense/bidirectional scenarios). | Locked at **`UNVALIDATED_EXPERIMENTAL_HEURISTIC`**, pending multi-rater human consensus. |
| **Camera-model-derived 3D checkpoints** | Mode B Calibration (`PETS2009`) | `gt.txt` `(X_w, Y_w)` derives from `View_001.xml` Tsai back-projection (`2.18 px` median residual); `5 px` GCP noise triples error (`0.0452 m -> 0.1975 m`). | Reclassified `0.0452 m` (`0.0499 m` RMSE) as projection consistency, not independent physical survey. |

---

## 3. Specific Gaps Left Open Deliberately for Future Milestones

1. **Human Behavioural Annotation Study (`M7+`):** Requires $\ge 2$ blinded human reviewers scoring clean source clips in `data/annotations/m6/m6_behavioral_annotation_package.json` until ordinal Krippendorff's $\alpha \ge 0.67$ before any promotion to `REAL_WORLD_BEHAVIOUR_EVALUATED`.
2. **External Calibrated Overhead Ground Truth (`ETH/UCY`, `FZ Jülich`):** Downloading and running controlled metric-density & fundamental-diagram benchmarks for calibrated bottleneck throughput.
3. **Architecture-Aware Geometric Bottleneck Detection:** Incorporating manually annotated constriction line/throat geometry rather than relying solely on area product `coverage * stagnation`.
