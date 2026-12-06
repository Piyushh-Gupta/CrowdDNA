# CrowdDNA M5 — Indicator Scientific Validation & Grounding Report

**Document Identifier:** `CROWDNA-M5-IND-001`  
**Milestone:** M5 Scientific Validation & Deployment Readiness  
**Authority:** Scientific Validation Lead & Physics Engine Architect  
**Audit Reference Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Registry Catalog Reference:** `crowdflow_dna/indicators/grounding.py` (`INDICATOR_AUDIT_CATALOG`)

---

## 1. Executive Summary & Methodological Governance

CrowdDNA implements a suite of eight macroscopic crowd behavior and congestion indicators designed to quantify spatial density, directional coherence, flow divergence, and localized stagnation. In strict compliance with the CrowdDNA Scientific Rigor Standard, this report evaluates every indicator against ten mandatory scientific criteria:

1. Exact Mathematical Formulation
2. Required Input Quantities & Feature Dependencies
3. Output Measurement Units & Scale
4. Underlying Physical, Geometric, and Behavioral Assumptions
5. Validity Conditions & Operating Regimes
6. Missing, Partial, and Degraded Data Handling
7. Confidence Score Derivation & Grace Degradation
8. Known Limitations, Confounders, and Failure Modes
9. Ground-Truth Validation Status (Formally Marked: `PENDING_HUMAN_LABELS`)
10. Strict Mode A vs. Mode B Gating (SI Physical Units vs. 2D Image-Space Proxies)

> [!CAUTION]
> **Safety and Ethical Boundary:**
> CrowdDNA indicators measure optical motion patterns and geometric spatial occupancy in video. They **MUST NEVER** be advertised, deployed, or interpreted as predictive models for *crowd crush*, *stampede forecasting*, or *panic prediction*. The physics of crowd turbulence (Helbing et al., 2007) requires mechanical force transfer ($> 1000\text{ N/m}$) which is unobservable via single-view monocular RGB surveillance.

---

## 2. Comprehensive 10-Criteria Indicator Audit

### 2.1 IND_OCCUPANCY — High Local Occupancy Indicator
1. **Mathematical Formula**:
   $$\text{Coverage}_{\text{ROI}} = \min\left(1.0, \frac{\sum_{i \in \text{ROI}} \text{Area}(\text{bbox}_i)}{\text{Area}(\text{ROI}_{\text{px}})}\right)$$
2. **Inputs**: Bounding box coordinates $[x_1, y_1, x_2, y_2]$ of detected pedestrians within the defined polygon ROI.
3. **Output Unit**: Normalized area ratio $[0.0, 1.0]$ (`ratio`).
4. **Assumptions**: Bounding box pixel footprint is proportional to pedestrian floor occupancy; vertical height perspective is uniform across the ROI.
5. **Validity Conditions**: ROI area $> 1000\text{ px}^2$; camera pitch angle $\theta \ge 25^\circ$.
6. **Missing Data Handling**: If detector fails or frame drops, emits `INSUFFICIENT_DATA`; clears escalation streak; resets to `NORMAL` after 3 missing frames.
7. **Confidence Derivation**: Product of detector average confidence and bounding-box boundary containment score ($c \in [0.60, 0.95]$).
8. **Limitations & Failure Modes**: Low-pitch cameras ($< 20^\circ$) cause extensive vertical box overlap (stacked boxes), falsely saturating coverage to $1.0$ even at moderate densities.
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: **Image-Space Proxy (Mode A)**. Does not emit $\text{ped/m}^2$.

---

### 2.2 IND_ACCUMULATION — Increasing Crowd Accumulation Indicator
1. **Mathematical Formula**:
   $$\frac{dN}{dt} = \frac{\sum_{k=1}^W (t_k - \bar{t})(N_k - \bar{N})}{\sum_{k=1}^W (t_k - \bar{t})^2} \quad \text{(OLS slope over sliding temporal window } W = 3.0\text{s)}$$
2. **Inputs**: Timestamped pedestrian headcount $N(t)$ from measurement engine.
3. **Output Unit**: Pedestrians per second ($\text{ped/s}$).
4. **Assumptions**: Detection recall remains stationary across the 3.0s window; camera field of view is static.
5. **Validity Conditions**: Requires at least $50\%$ valid frames in the 3.0s window ($N_{\text{valid}} \ge 0.5 \cdot \text{FPS} \cdot W$).
6. **Missing Data Handling**: Emits `INSUFFICIENT_DATA` when valid window frames fall below threshold; linear fit is skipped.
7. **Confidence Derivation**: Scaled by OLS coefficient of determination $R^2$ and frame coverage ratio ($c \in [0.50, 0.90]$).
8. **Limitations & Failure Modes**: Sudden detector recovery after occlusion appears as a sudden positive accumulation spike; unscaled to ROI area ($+2\text{ ped/s}$ in a doorway is critical, whereas in an open plaza it is negligible).
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: Discrete Count Rate Proxy. Mode B conversion requires calibrated physical cordon lines.

---

### 2.3 IND_MOVEMENT_REDUCTION — Sustained Movement Reduction (Stagnation)
1. **Mathematical Formula**:
   $$\text{StagnationRatio} = \frac{\sum_{i \in \text{ROI}} \mathbb{I}(\|\mathbf{v}_i\| < v_{\text{stagnant}})}{N_{\text{ROI}}}, \quad v_{\text{stagnant}} = 5.0\text{ px/s}$$
2. **Inputs**: Tracklet 2D velocity vectors $\mathbf{v}_i = (\Delta x / \Delta t, \Delta y / \Delta t)$.
3. **Output Unit**: Ratio $[0.0, 1.0]$.
4. **Assumptions**: Optical tracklet velocity reflects ground displacement; $5.0\text{ px/s}$ threshold corresponds to near-zero pedestrian motion.
5. **Validity Conditions**: At least 2 active confirmed tracklets in the ROI ($N_{\text{ROI}} \ge 2$).
6. **Missing Data Handling**: Emits `INSUFFICIENT_DATA` if tracklet count $< 2$ or frame is dropped.
7. **Confidence Derivation**: Based on tracklet duration and Kalman filter covariance consistency ($c \in [0.70, 0.92]$).
8. **Limitations & Failure Modes**: Perspective foreshortening near the camera horizon causes distant walking pedestrians to exhibit apparent speeds $< 5.0\text{ px/s}$; benign queues (bus stops, coffee lines) trigger false alarms.
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: **Image-Space Kinematic Proxy (Mode A)**. Mode B emits metric speed in $\text{m/s}$ using homography.

---

### 2.4 IND_COUNTER_FLOW — Counter-Flow Intensity Indicator
1. **Mathematical Formula**:
   $$\text{CounterFlowRatio} = \frac{1}{N_{\text{moving}}} \sum_{i=1}^{N_{\text{moving}}} \mathbb{I}\left( \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|} \cdot \hat{\mathbf{v}}_{\text{dom}} < -0.20 \right)$$
   where $\hat{\mathbf{v}}_{\text{dom}} = \frac{\sum \mathbf{v}_j}{\|\sum \mathbf{v}_j\|}$ is the dominant corridor flow unit vector.
2. **Inputs**: Individual pedestrian velocity vectors $\mathbf{v}_i$ for pedestrians with $\|\mathbf{v}_i\| \ge 5.0\text{ px/s}$.
3. **Output Unit**: Ratio $[0.0, 1.0]$.
4. **Assumptions**: A directional corridor exists with a statistically dominant flow vector ($\|\sum \mathbf{v}_j\| / N > 0.10$).
5. **Validity Conditions**: $N_{\text{moving}} \ge 2$; directional corridor geometry.
6. **Missing Data Handling**: Emits `INSUFFICIENT_DATA` if fewer than 2 pedestrians are moving.
7. **Confidence Derivation**: Scaled by the magnitude of dominant directional polarity $\|\hat{\mathbf{v}}_{\text{dom}}\|$.
8. **Limitations & Failure Modes**: In isotropic omnidirectional plazas (4-way intersections), dominant vector magnitude collapses near zero, yielding undefined or noisy counterflow scores.
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: Geometric Directional Index.

---

### 2.5 IND_DIVERGENCE — Movement Flow Divergence & Disorder
1. **Mathematical Formula**:
   $$\Phi_{\text{disorder}} = 1.0 - \frac{1}{N_{\text{moving}}} \left\| \sum_{i=1}^{N_{\text{moving}}} \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|} \right\| \quad \text{(Vicsek Polar Order Parameter Complement)}$$
2. **Inputs**: Normalized unit velocity vectors of moving pedestrians.
3. **Output Unit**: Polarization index $[0.0, 1.0]$ ($0.0 = \text{perfect laminar alignment}, 1.0 = \text{complete angular chaos}$).
4. **Assumptions**: Organized crowd flow exhibits high angular alignment ($\Phi \to 1$); turbulence drops alignment towards $0$.
5. **Validity Conditions**: $N_{\text{moving}} \ge 3$.
6. **Missing Data Handling**: Returns `NORMAL` with score $0.0$ and confidence $0.50$ when $N_{\text{moving}} < 2$.
7. **Confidence Derivation**: Modulated by sample size $\min(1.0, N_{\text{moving}} / 10.0)$.
8. **Limitations & Failure Modes**: Normal multi-directional pedestrian crossings naturally generate disorder indices $> 0.30$ without any physical danger.
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: Angular Dispersion Index.

---

### 2.6 IND_BOTTLENECK — Persistent Bottleneck Formation
1. **Mathematical Formula**:
   $$\text{BottleneckIndex} = \text{Coverage}_{\text{ROI}} \times \text{StagnationRatio}$$
2. **Inputs**: Bounding box coverage proxy and stationary pedestrian fraction.
3. **Output Unit**: Dimensionless index $[0.0, 1.0]$.
4. **Assumptions**: Simultaneous occurrence of high spatial packing and velocity collapse indicates constriction or bottlenecking.
5. **Validity Conditions**: Valid ROI measurement with $N \ge 2$.
6. **Missing Data Handling**: Emits `INSUFFICIENT_DATA` if either sub-indicator is unavailable.
7. **Confidence Derivation**: Geometric mean of coverage and stagnation confidence scores.
8. **Limitations & Failure Modes**: Conflates stationary seated spectators or bus lines with emergent bottlenecks.
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: Joint Flow-Kinematic Proxy.

---

### 2.7 IND_FLOW_INSTABILITY — Flow Instability & Speed Variance
1. **Mathematical Formula**:
   $$I_{\text{instability}} = \min\left(1.0, \frac{\sqrt{\text{Var}(\|\mathbf{v}\|)}}{\max(5.0, \text{Mean}(\|\mathbf{v}\|))}\right) \quad \text{(Coefficient of Variation of Speed)}$$
2. **Inputs**: Temporal sliding window velocity distribution.
3. **Output Unit**: Dimensionless coefficient of variation $[0.0, 1.0]$.
4. **Assumptions**: Stop-and-go shockwaves and unstable flow regimes increase temporal velocity dispersion relative to mean flow.
5. **Validity Conditions**: Sliding window contains $\ge 15$ frames and $\ge 3$ moving tracks.
6. **Missing Data Handling**: Emits `INSUFFICIENT_DATA` during initial window buffer warmup.
7. **Confidence Derivation**: Confidence $0.85$ when window full; drops to $0.50$ during warmup.
8. **Limitations & Failure Modes**: Track ID switches introduce single-frame velocity spikes that artificially inflate variance.
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: Optical Kinematic Variance Proxy.

---

### 2.8 IND_COMBINED_CONGESTION — Composite Congestion Warning
1. **Mathematical Formula**:
   $$\text{Risk}_{\text{composite}} = 0.30 \min\left(1, \frac{\text{cov}}{0.7}\right) + 0.25 \text{clip}\left(\frac{dN/dt}{3.0}, 0, 1\right) + 0.25 \text{stag} + 0.20 \min\left(1, \frac{\text{cflow}}{0.5}\right)$$
2. **Inputs**: Bounding box coverage, accumulation slope, stagnation ratio, and counterflow ratio.
3. **Output Unit**: Composite risk index $[0.0, 1.0]$.
4. **Assumptions**: Linear additive weighting captures multi-attribute macroscopic congestion build-up.
5. **Validity Conditions**: Active ROI measurement.
6. **Missing Data Handling**: Evaluates available terms and penalizes confidence if sliding-window accumulation is warming up ($c = 0.60$ vs $0.88$).
7. **Confidence Derivation**: Weighted sum of input component confidence values.
8. **Limitations & Failure Modes**: Weights ($0.30, 0.25, 0.25, 0.20$) are heuristic engineering priors, not fitted on downstream incident data.
9. **Ground-Truth Status**: `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`.
10. **Physical vs. Proxy**: Heuristic Alert Index.

---

## 3. Ground-Truth Consensus Labeling Protocol Status

In Milestone M4, a formal multi-rater annotation architecture was implemented (`data/annotations/raters/`):
- `pilot_assignment_manifest.json` allocates evaluation clips across independent raters (`RATER_01`, `RATER_02`).
- Submission templates require frame-interval categorization: `NORMAL`, `ELEVATED_DENSITY`, `STAGNATION_QUEUE`, `GRIDLOCK_BOTTLENECK`.
- Inter-rater agreement requires Fleiss' $\kappa \ge 0.70$ and Cohen's $\kappa \ge 0.70$ before labels are locked into the benchmark registry.

**Official Audit Disclosure:**
Because human consensus datasets with verified multi-rater $\kappa \ge 0.70$ have not been submitted, **all eight indicators are formally certified as `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`**. No synthetic or simulated annotations have been substituted.

---

## 4. Strict Mode A vs. Mode B Gating Standard

| Mode | Trigger Condition | Emitted Metrics | Emitted Units | Gating Safeguard |
| :--- | :--- | :--- | :--- | :--- |
| **Mode A** (`IMAGE_PROXY`) | Default; uncalibrated feeds; missing or unverified camera matrices | `ped_count`, `bbox_coverage_proxy`, `px_speed`, `disorder_index` | `ped`, `ratio [0.0, 1.0]`, `px/s`, `index [0.0, 1.0]` | **FAIL-CLOSED**: Blocks all metric speed and physical density conversions. |
| **Mode B** (`PHYSICAL_METRIC`)| Calibrated feed with verified Tsai/DLT ground control points ($\text{RMSE} < 0.25\text{ m}$) | `metric_density`, `mean_ground_speed`, `flow_rate` | $\text{ped/m}^2$, $\text{m/s}$, $\text{ped/(m}\cdot\text{s)}$ | Active only when homography matrix $H$ passes planarity and condition number checks. |

This fail-closed boundary prevents dangerous ungrounded physical assumptions in real-world deployment.
