# CrowdDNA M6 — Scientific Foundations & Literature Audit

**Scope:** Complete mathematical, physical, and epistemic audit of all eight crowd behaviour indicators in CrowdDNA ([`crowdflow_dna/indicators/definitions.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/indicators/definitions.py)), measurement layer (`crowdflow_dna/measurement/`), and spatial calibration safeguards (`crowdflow_dna/calibration/`).

> **Epistemic Notice:** Peer-reviewed citations establish conceptual motivation from crowd dynamics physics and transportation engineering. **Published equations do not automatically validate CrowdDNA's uncalibrated image-space proxies or heuristic thresholds.** Every indicator remains classified as experimental for real-world behavioural risk until supported by independent blinded human annotations or verified empirical physical ground truth.

---

## 1. Six Distinct Levels of Scientific Evidence

CrowdDNA M6 explicitly separates six independent categories of evidence so passing lower tiers never falsely implies safety validation:

1. **Mathematical Correctness:** Deterministic formula execution, edge-case guards, hysteresis/persistence state machine, and fail-closed missing-data semantics.
2. **Measurement Accuracy:** Agreement of image/world counts, union/sum coverage proxies, velocities (`px/s` and `m/s`), directions, and slopes against independently supplied ground-truth trajectories.
3. **Controlled Scenario Verification:** Expected responses across synthetic, physically interpretable sequences (`free_flow`, `increasing_inflow`, `sustained_stationary`, `bidirectional_laminar`, `disruptive_counterflow`, `crossing_flows`, `localized_bottleneck`, `stop_and_go_waves`, `radial_expansion_contraction`) whose condition intervals originate from generative physics rather than CrowdDNA thresholds.
4. **Real-World Behavioural Agreement:** Event-level F1, weighted kappa, detection delay, and false-alarm rates against multi-rater blinded human annotations on real video footage (`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`).
5. **Statistical Generalization:** Out-of-sample stability on unseen camera viewpoints/sequences (e.g., `MOT20-03`, `MOT20-05`, `PETS2009 S2.L1`) with sequence-level partitions and block-bootstrap confidence intervals.
6. **Predictive Safety Validity:** Empirical correlation with externally documented crowd incidents, structural pressure measurements ($\text{kg/m/s}^2$), or injury outcomes (**not claimed and not supported in CrowdDNA**).

---

## 2. Detailed Mathematical Audit of All Eight Indicators

Common temporal state machine (`BaseIndicator._apply_hysteresis_state_machine` in [`crowdflow_dna/indicators/base.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/indicators/base.py)):
- **Escalation hysteresis + persistence:** Moving upward into `HIGH` or `CRITICAL` requires `value >= trigger` for `persistence_frames` consecutive valid sampled frames (`persistence_frames = 3` for occupancy, stagnation, bottleneck, combined index; `2` for accumulation, counterflow, divergence, instability). Transitioning into `ELEVATED` checks `elevated_trigger`.
- **De-escalation hysteresis:** Dropping requires falling strictly below lower release bounds (`elevated_release < elevated_trigger`, etc.) to prevent flicker across boundary noise.
- **Dropout decay:** `_record_missing_data(max_missing_before_reset=3)` clears all escalation counters immediately and resets stale alert states to `NORMAL` after 3 consecutive invalid/missing frames while emitting `INSUFFICIENT_DATA`.
- **Confidence field (`DATA_SUFFICIENCY_RATIO`):** All `IndicatorResult.confidence` values in `[0.0, 1.0]` report input data completeness (velocity-initialized track fraction, temporal window fill fraction, or active composite signal share), **never** calibrated probability of hazard or statistical precision.

### 2.1 `IND_OCCUPANCY` — High Local Occupancy
- **Formula (`m6.v2.union_bbox_coverage`, threshold `m6.union.0.28_0.45_0.62`):**
  $$C_{\text{union}}(R) = \frac{|\bigcup_{i \in R} B_i \cap R|}{A_{\text{px}}(R)}, \quad C_{\text{sum}}(R) = \min\!\left(1.0,\ \frac{\sum_{i \in R} (x_{2,i}-x_{1,i})(y_{2,i}-y_{1,i})}{A_{\text{px}}(R)}\right)$$
  *(M6 v2 adopts non-overlapping $C_{\text{union}}$ in production occupancy with union-calibrated thresholds Elevated $\ge 0.28$, High $\ge 0.45$, Critical $\ge 0.62$ (rel $0.20 / 0.35 / 0.52$), falling back to legacy $C_{\text{sum}}$ only when `bbox_union_coverage_proxy` is omitted (`None`). Both are logged in `evidence` along with `overlap_inflation_factor`. Frozen `counter.py` keeps `sum_cov` for its M5 hybrid gate.)*
- **Inputs & Units:** `bbox_union_coverage_proxy` (`ratio`, `[0.0, 1.0]`), `bbox_coverage_proxy` (`ratio`, `[0.0, 1.0]`), `pedestrian_count`.
- **Temporal Requirement:** Single valid frame (`persistence_frames = 3` for High/Critical).
- **Spatial Assumptions:** Rectangular bounding boxes remain coarser than true human body silhouette masks; shallow oblique angles still cause perspective foreground scaling.
- **Thresholds (Experimental):** Elevated $\ge 0.28$ (rel $0.20$), High $\ge 0.45$ (rel $0.35$), Critical $\ge 0.62$ (rel $0.52$).
- **Missing-Data Behavior:** Emits `INSUFFICIENT_DATA` (`confidence = 0.0`, `UNAVAILABLE`) when `region_measurement` is missing or invalid.
- **Tracking & Perspective Sensitivity:** Switching from $C_{\text{sum}}$ to $C_{\text{union}}$ cuts `MOT20` prediction error ~`4x` (`MOT20-05` MAE `0.0971` vs `0.3890`) and removes `1.546x` oblique overlap saturation.
- **Scientific Interpretation & Known Limitations:** Measures 2D rectangular bounding-box union area fraction in the image plane—**distinct from true human silhouette segmentation and never physical crowd density ($\text{ped/m}^2$)**.
- **Name Accuracy:** Accurate if interpreted strictly as image-plane bbox union occupancy; never labeled physical crowd density or silhouette coverage.

### 2.2 `IND_ACCUMULATION` — Increasing Crowd Accumulation
- **Formula (`m6.v2.regional_ols_slope`):**
  $$\frac{dN_R}{dt} = \text{OLS slope of } N_R(t_k) \text{ vs } (t_k - t_0) \text{ over sliding } 3.0\text{s window}$$
  *(M6 Fix: uses `region_occupancy_trends[region_id]` computed by `np.polyfit` OLS when `region_id != "global"`, eliminating M4/M5 cross-region global-count leakage; M4/M5 previously read global `count_trend_slope` for every ROI.)*
- **Inputs & Units:** `window_aggregate.region_occupancy_trends`, `window_aggregate.count_trend_slope` (`ped/s`).
- **Temporal Requirement:** Temporal sliding window (`3.0s`) reaching $\ge 50\%$ expected valid observations ($\ge 3$ frames).
- **Spatial Assumptions:** Static ROI boundaries over camera frame; ROI size normalization omitted (`+3 ped/s` means different crowding in a doorway vs a large hall).
- **Thresholds (Experimental):** Elevated $\ge +1.0$, High $\ge +2.5$, Critical $\ge +4.0\text{ ped/s}$ (rel $0.5 / 1.8 / 3.0$, `persistence_frames = 2`).
- **Missing-Data Behavior:** Fails closed to `INSUFFICIENT_DATA` during initial 3s warmup (`expected_frames = round(3.0 * effective_fps)`) or window dropout gaps.
- **Tracking & Perspective Sensitivity:** Sensitive to detector recall fluctuations (e.g., sudden recovery after group occlusion mimics spurious $+dN/dt$) and people entering frame FOV near camera borders.
- **Name Accuracy:** Accurate for net active track count rate inside the visible ROI.

### 2.3 `IND_MOVEMENT_REDUCTION` — Sustained Movement Reduction
- **Formula (`m6.v2.ema_valid_kinematics_stagnation`):**
  $$R_{\text{stag}} = \frac{\left|\{i \in V_{\text{hist}} : \|\vec{v}_i^{\,\text{EMA}}\| < 5.0\text{ px/s}\}\right|}{|V_{\text{hist}}|}, \quad \tau_{\text{EMA}} = 0.25\text{s}$$
  where $V_{\text{hist}}$ includes strictly tracks with observed motion history ($\ge 2$ frames, `has_motion_history(track_id)`).
- **Inputs & Units:** `region_measurement.stagnant_ratio` (`ratio`, `[0.0, 1.0]`), `mean_speed_px_s` (`px/s`).
- **Temporal Requirement:** Requires `valid_velocity_count > 0` (`>= 2` frames for at least one track inside ROI); `persistence_frames = 3`.
- **Spatial Assumptions:** Uniform pixel speed cutoff `5.0 px/s` across frame depth.
- **Thresholds (Experimental):** Elevated $\ge 0.40$ (rel $0.30$), High $\ge 0.65$ (rel $0.50$), Critical $\ge 0.85$ (rel $0.70$).
- **Missing-Data Behavior:** Emits `INSUFFICIENT_DATA` on frame 0 (`velocity_unavailable_count == pedestrian_count`) or empty ROI (`pedestrian_count == 0`).
- **Tracking & Perspective Sensitivity:** Under perspective projection, a pedestrian walking $0.4\text{ m/s}$ far from the camera covers fewer pixels/s than near the foreground; meanwhile causal EMA smoothing + `short_pause_and_jitter` gating achieve `99.11%` precision on controlled waiting scenarios (`P=0.9911`, `Sp=0.9985`), while heavy occlusion misses in `MOT20-05` still bias observed `stagnant_ratio` downward (`3.06%` pred vs `5.30%` GT). Cannot separate voluntary waiting at crosswalks/booths from forced gridlock.
- **Name Accuracy:** Accurate as pixel-displacement slowdown fraction, provided stationary voluntary queues are disclosed.

### 2.4 `IND_COUNTER_FLOW` — Counter-Flow Intensity
- **Formula (`m6.v2.ema_cosine_opposing_stream`):**
  For $N_{\text{mov}} \ge 2$ moving tracks ($\|\vec{v}_i^{\,\text{EMA}}\| \ge 5.0\text{ px/s}$), unit headings $\hat{u}_i = \vec{v}_i / \|\vec{v}_i\|$, and dominant direction $\hat{d} = \bar{u} / \|\bar{u}\|$ when $\|\bar{u}\| > 0.1$:
  $$R_{\text{cf}} = \frac{|\{i : \hat{u}_i \cdot \hat{d} < -0.2\}|}{N_{\text{mov}}} \quad (0.0 \text{ if } \|\bar{u}\| \le 0.1)$$
- **Inputs & Units:** `counterflow_ratio` (`ratio`, `[0.0, 1.0]`), `flow_order_param`, `axial_order_param`.
- **Temporal Requirement:** Valid motion history for $\ge 2$ moving tracks ($\ge 5.0\text{ px/s}$); `persistence_frames = 2`.
- **Thresholds (Experimental):** Elevated $\ge 0.20$ (rel $0.15$), High $\ge 0.35$ (rel $0.25$), Critical $\ge 0.50$ (rel $0.40$).
- **Limitations & Sensitivity:** Stationary localization jitter ($< 5.0\text{ px/s}$) is ignored, lowering `MOT20-05` counterflow MAE (`0.1271 -> 0.1014`) and eliminating jitter FPs; however, exact 50/50 balanced lanes cancel $\|\bar{u}\| \le 0.1$, and when ~70% of a corridor stalls ($< 5.0\text{ px/s}$) while one opposing lane walks, dominant heading flips to the walking lane (recall `0.6833` in controlled `multi_factor_congestion_onset`).
- **Name Accuracy:** Moderately accurate for unbalanced moving opposing-stream ratio relative to dominant mean heading.

### 2.5 `IND_DIVERGENCE` — Directional Flow Disorder *(Clarified from "Movement Flow Divergence")*
- **Formula (`m6.v3.ema_polar_disorder_with_axial_audit`):**
  $$D_{\text{polar}} = 1.0 - \Phi_{\text{polar}}, \quad \Phi_{\text{polar}} = \left\|\frac{1}{N_{\text{mov}}} \sum_{i=1}^{N_{\text{mov}}} \frac{\vec{v}_i}{\|\vec{v}_i\|}\right\|_2$$
  *(M6 additionally logs nematic/axial order $\Phi_{\text{axial}} = \|\frac{1}{N}\sum (\cos 2\theta_i, \sin 2\theta_i)\|$ and centroid radial spatial divergence $\nabla\cdot\vec{v} \approx \frac{\sum \vec{r}_i \cdot \vec{v}_i}{\sum \|\vec{r}_i\|^2}\ [\text{s}^{-1}]$ in `evidence`.)*
- **Scientific Audit Finding (Phase F5):**
  **The implemented formula is Vicsek polar directional disorder ($1 - \Phi_{\text{polar}}$), NOT mathematical vector-field spatial divergence ($\nabla \cdot \vec{v}$).**
  1. In a radial expansion vs radial contraction scenario (`radial_expansion_contraction`), vector-field spatial divergence flips cleanly from $+0.0933\text{ s}^{-1}$ to $-0.1066\text{ s}^{-1}$, whereas $1 - \Phi_{\text{polar}}$ remains saturated near $1.0$ (`CRITICAL`) in both cases.
  2. Evaluated with `bidirectional_laminar` explicitly marked as a non-chaotic negative control, `IND_DIVERGENCE` achieves `70.66%` controlled specificity (`F1 = 0.7503`), confirming calm two-way corridors trigger `HIGH`/`CRITICAL` disorder.
  3. Sparse courtyards (`PETS2009 S2.L1`, 3–5 pedestrians) also fire `CRITICAL` when 2 people walk opposite ways at near-zero density.
- **M6 Remediation:** Clarified UI/code display name to **Directional Flow Disorder (Polar Proxy)** (retaining `indicator_id = "IND_DIVERGENCE"` for schema compatibility) and exposed both `axial_order_param` and `spatial_divergence_per_s` in evidence.

### 2.6 `IND_BOTTLENECK` — Crowd Concentration & Slowdown Index *(Clarified from "Persistent Bottleneck Formation")*
- **Formula (`m6.v3.union_concentration_slowdown`, threshold `m6.union.0.18_0.30_0.48`):**
  $$I_{\text{bn}} = C_{\text{union}}(R) \times R_{\text{stag}} \in [0.0, 1.0]$$
  *(Elevated $\ge 0.18$, High $\ge 0.30$, Critical $\ge 0.48$, release $0.12 / 0.22 / 0.38$, fallback to $C_{\text{sum}}$ if omitted.)*
- **Scientific Audit Finding (Phase F6):** Occupancy $\times$ stagnation alone does **not** verify a physical architectural constriction (doorway, funnel, narrow stair) or upstream/downstream density & throughput drop; moreover, `MOT20` / `PETS2009` lack labeled architectural constriction events (holding evidence level at `CONTROLLED_SCENARIO_VERIFIED`).
- **M6 Remediation:** Relabeled display title to **Crowd Concentration & Slowdown Index**, adopted $C_{\text{union}}$, and explicitly emitted `geometry_constriction_verified: false` in `evidence`.

### 2.7 `IND_FLOW_INSTABILITY` — Flow Instability and Turbulence
- **Formula (`m6.v2.ema_window_speed_cv_with_indiv_audit`):**
  $$I_{\text{instab}} = \min\!\left(1.0,\ \frac{\sqrt{\text{Var}_t(\bar{v}_R(t))}}{\max(5.0,\ \text{Mean}_t(\bar{v}_R(t)))}\right)$$
  *(Track velocities are causally smoothed with $\tau = 0.25\text{s}$ EMA inside `RegionManager`, eliminating raw single-frame `12 px` position jitter amplification; intra-frame `individual_speed_cv` is audited alongside temporal CV.)*
- **Scientific Audit Finding (Phase F7):** Frame averaging across `150+` pedestrians in `MOT20-05` drives temporal variance of the *mean* near zero (`228/239` `NORMAL`), and local `MOT20`/`PETS2009` sequences contain no ground-truth stop-and-go wave labels (evidence level `CONTROLLED_SCENARIO_VERIFIED`), nor does speed CV measure biomechanical crowd pressure $P = \rho\,\text{Var}(\vec{v})$.

### 2.8 `IND_COMBINED_CONGESTION` — Combined Congestion Index *(Experimental)*
- **Formula (`m6.v2.union_renormalized_composite`, threshold `m6.union.0.35_0.60_0.80`):**
  $$I_{\text{comp}} = \frac{0.30\,\min(1, C_{\text{union}}/0.55) + 0.25\,\text{clip}(dN/dt / 3.0) \cdot \mathbf{1}_{\text{win}} + 0.25\,R_{\text{stag}} \cdot \mathbf{1}_{\text{kin}} + 0.20\,\min(1, R_{\text{cf}}/0.50)\cdot \mathbf{1}_{\text{dir}}}{\sum w_{\text{avail}}}$$
  (Fails closed to `INSUFFICIENT_DATA` when `< 2` component signals are active.)
- **Scientific Audit Finding (Phase F8):** Component weights $(0.30, 0.25, 0.25, 0.20)$ remain hand-authored heuristics. Even after adopting union coverage, controlled false positives under dense/bidirectional flows keep precision at `0.3279`. Classified strictly as **`UNVALIDATED_EXPERIMENTAL_HEURISTIC`** (position/velocity checks on components do not validate composite risk).

---

## 3. Literature Traceability Table

| Indicator ID | Primary Peer-Reviewed Basis | Verified DOI / Source | What Literature Measures | How CrowdDNA Differs |
|---|---|---|---|---|
| `IND_OCCUPANCY` | Fruin (1971), *Pedestrian Planning and Design* | Walkway Level of Service (A–F, $\text{m}^2/\text{ped}$) | Physical floor space per person | Uncalibrated 2D pixel bbox area ratio (overlap-sensitive) |
| `IND_ACCUMULATION` | Helbing, Buzna, Johansson & Werner (2005), *Transportation Science* 39(1), 1–24 | `10.1287/trsc.1040.0108` | Continuum conservation $d\rho/dt = -\nabla\cdot(\rho\vec{v})$ | Discrete tracker OLS count slope $dN/dt$ without ROI area scaling |
| `IND_MOVEMENT_REDUCTION` | Seyfried, Steffen, Klingsch & Boltes (2005), *JSTAT* P10002 | `10.1088/1742-5468/2005/10/P10002` | Physical speed-density fundamental diagram ($\text{m/s}$ vs $\text{ped/m}^2$) | Uncalibrated pixel threshold `< 5.0 px/s` |
| `IND_COUNTER_FLOW` | Helbing & Molnár (1995), *Phys. Rev. E* 51, 4282 | `10.1103/PhysRevE.51.4282` | Bidirectional lane formation dynamics | Instantaneous cosine opposing fraction relative to mean heading |
| `IND_DIVERGENCE` | Vicsek et al. (1995), *Phys. Rev. Lett.* 75, 1226 | `10.1103/PhysRevLett.75.1226` | Polar alignment phase transition parameter $\Phi$ | Mapped `1 - Phi` to "divergence" alert tiers without axial/spatial distinction |
| `IND_BOTTLENECK` | Helbing, Johansson & Al-Abideen (2007), *Phys. Rev. E* 75, 046109 | `10.1103/PhysRevE.75.046109` | Clogging/pressure $\rho\,\text{Var}(\vec{v})$ before physical bottlenecks | Heuristic pixel product `coverage * stagnant_ratio` (no geometry check) |
| `IND_FLOW_INSTABILITY` | Moussaïd, Helbing & Theraulaz (2011), *PNAS* 108(17), 6884–6888 | `10.1073/pnas.1016507108` | Cognitive heuristic & stop-and-go transition to crowd turbulence | Window CV of regional mean speed (`px/s`) |
| `IND_COMBINED_CONGESTION` | None (internal heuristic) | Author-defined linear weights | — | Linear composite over 4 uncalibrated heuristic proxies |
