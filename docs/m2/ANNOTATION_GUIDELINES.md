# M2 Crowd Annotation Guidelines & QA Protocol

## 1. Operational Framework

These guidelines specify how crowd video windows are annotated for macroscopic crowd flow regime and congestion state.

---

## 2. Temporal Window & Unit of Annotation

- **Granularity**: 10 sampled frames (at 5–10 fps, spanning 1.0 to 2.0 seconds).
- **Spatial Scope**: Field of view of the camera covering the primary pedestrian walking zone.

---

## 3. Label Taxonomy & Decision Criteria

Annotators must assign exactly one primary class per window:

### 3.1 Class 0: `Safe` (Free Flow / Fruin LOS A–C)
- **Objective Criteria**:
  - Calibrated density $\rho < 0.7\text{ ped}/m^2$.
  - Mean pedestrian walking speed $v \ge 1.0\text{ m/s}$.
  - Velocity direction alignment $\Phi \ge 0.8$.
- **Qualitative Indicators**:
  - Pedestrians maintain normal walking gait without decelerating.
  - Passing slower pedestrians occurs freely without path restriction.
  - No queuing or stationary clustering.

### 3.2 Class 1: `Congesting` (Impeded Flow / Fruin LOS D–E)
- **Objective Criteria**:
  - Calibrated density $0.7 \le \rho < 2.0\text{ ped}/m^2$.
  - Mean pedestrian walking speed $0.35 \le v < 1.0\text{ m/s}$.
  - Velocity direction alignment $0.4 \le \Phi < 0.8$.
- **Qualitative Indicators**:
  - Pedestrians visibly reduce speed due to proximity to others.
  - Freedom to maneuver is restricted; lateral dodging is required.
  - Influx into a bottleneck exceeds discharge capacity.

### 3.3 Class 2: `Severe Gridlock` (Flow Breakdown / Fruin LOS F)
- **Objective Criteria**:
  - Calibrated density $\rho \ge 2.0\text{ ped}/m^2$.
  - Mean pedestrian walking speed $v < 0.35\text{ m/s}$.
- **Qualitative Indicators**:
  - Stop-and-go or shuffling motion; forward movement halts.
  - Intermittent pressure waves; dense clusters of stationary pedestrians.

---

## 4. Quality Assurance Protocol

1. **Dual Annotation**: 20% of all windows are independently evaluated by a secondary annotator.
2. **Agreement Threshold**: Cohen's Kappa must satisfy $\kappa \ge 0.75$.
3. **Dispute Resolution**: Disputed windows are resolved by an adjudication panel or marked with `status="UNCERTAIN"`.
