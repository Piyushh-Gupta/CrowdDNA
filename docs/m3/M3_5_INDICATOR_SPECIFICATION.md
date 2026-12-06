# CrowdDNA M3.5 — Interpretable Crowd-Risk Indicator Specification

**Document Status:** Complete Engineering Specification  
**Author:** Principal AI/ML Engineer, Computer Vision Architect & Crowd Safety Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Package:** `crowdflow_dna/indicators`

---

## 1. Scope and Scientific Boundaries

### 1.1 Purpose
This specification defines the mathematical formulas, threshold configurations, state transitions, and explainability evidence contracts for CrowdDNA's deterministic crowd-risk indicators.

### 1.2 Mandatory Scientific Guardrails
In strict accordance with CrowdDNA's scientific integrity rules:
- **No Direct Physical Pressure or Crush Claims:** 2D bounding boxes and camera trajectories cannot measure physical compression, human chest pressure (in Pascals/kPa), or physiological distress.
- **No Stampede or Catastrophe Predictions:** Indicators characterize *observable crowd flow anomalies* (stagnation, accumulation, counter-flow, turbulence) that correlate with congestion risk, but do not claim predictive forecasting of catastrophic human panics.
- **No Uncalibrated Fruin LOS Claims:** Level of Service (Fruin LOS A–F) requires site-specific certified spatial surveys; without validated calibration, image-space proxies are strictly reported.

---

## 2. Discrete Alert States

Every indicator outputs one of the following discrete states:

| State | Severity Level | Operational Meaning |
| :--- | :---: | :--- |
| **`NORMAL`** | Level 0 | Uninhibited, laminar flow; nominal occupancy and nominal velocities. |
| **`ELEVATED`** | Level 1 | Mild flow resistance or localized accumulation; early monitoring stage. |
| **`HIGH`** | Level 2 | Sustained congestion, queuing, significant velocity reduction, or opposing streams. |
| **`CRITICAL`** | Level 3 | Severe spatial saturation, complete stagnation, or persistent bottleneck formation. |
| **`INSUFFICIENT_DATA`**| Quality Gate | Dropped frames, occlusion gaps ($>50\%$), or missing temporal window observations. |
| **`CALIBRATION_REQUIRED`**| Geometry Gate | Invoked if a physical metric is queried without validated camera calibration. |
| **`UNAVAILABLE`** | System Error | Upstream detector or tracker failure. |

---

## 3. The 8 Interpretable Indicators

### 3.1 `IND_OCCUPANCY`: High Local Occupancy
- **Description:** Evaluates localized pedestrian spatial saturation within a region using image-space bounding-box coverage proxy ($\sigma_r$).
- **Formula:**
  $$\sigma_r = \min\left(1.0, \frac{\sum_{i \in r} (w_i \cdot h_i)}{A_{r, px}}\right)$$
- **Thresholds (Coverage Ratio):**
  - Elevated Trigger: $\ge 0.35$ (Release: $< 0.25$)
  - High Trigger: $\ge 0.55$ (Release: $< 0.45$)
  - Critical Trigger: $\ge 0.75$ (Release: $< 0.65$)
  - Persistence: 3 consecutive frames ($\approx 0.12\text{s}$ at 25 FPS, $0.43\text{s}$ at 7 FPS)

### 3.2 `IND_ACCUMULATION`: Increasing Crowd Accumulation
- **Description:** Detects rapid influx or pooling of pedestrians over a 3.0s sliding window.
- **Formula:** First-order OLS linear regression slope $dN/dt$ across active frames in the window.
- **Thresholds (pedestrians / second):**
  - Elevated Trigger: $\ge +1.0\text{ ped/s}$ (Release: $< +0.5\text{ ped/s}$)
  - High Trigger: $\ge +2.5\text{ ped/s}$ (Release: $< +1.8\text{ ped/s}$)
  - Critical Trigger: $\ge +4.0\text{ ped/s}$ (Release: $< +3.0\text{ ped/s}$)
  - Persistence: 2 consecutive windows

### 3.3 `IND_MOVEMENT_REDUCTION`: Sustained Movement Reduction
- **Description:** Identifies queuing and stagnation by measuring the fraction of pedestrians moving below minimum transit speed ($v < 5\text{ px/s}$).
- **Formula:**
  $$\text{Stagnation Ratio} = \frac{|\{i \in r : \|\vec{v}_i\| < 5.0\text{ px/s}\}|}{N_r}$$
- **Thresholds (Stagnant Ratio):**
  - Elevated Trigger: $\ge 0.40$ (Release: $< 0.30$)
  - High Trigger: $\ge 0.65$ (Release: $< 0.50$)
  - Critical Trigger: $\ge 0.85$ (Release: $< 0.70$)
  - Persistence: 3 consecutive frames

### 3.4 `IND_COUNTER_FLOW`: Counter-Flow Intensity
- **Description:** Identifies opposing movement vectors relative to dominant regional flow in bidirectional corridors.
- **Formula:**
  $$\text{Counterflow Ratio} = \frac{1}{N_{moving}} \sum_{i \in r} \mathbb{I}\left(\frac{\vec{v}_i}{\|\vec{v}_i\|} \cdot \hat{v}_{dom} < -0.2\right)$$
- **Thresholds (Opposing Fraction):**
  - Elevated Trigger: $\ge 0.20$ (Release: $< 0.15$)
  - High Trigger: $\ge 0.35$ (Release: $< 0.25$)
  - Critical Trigger: $\ge 0.50$ (Release: $< 0.40$)
  - Persistence: 2 consecutive frames

### 3.5 `IND_DIVERGENCE`: Movement Flow Divergence
- **Description:** Measures macroscopic directional disorder or multi-directional turbulence.
- **Formula:** $\text{Disorder Index} = 1.0 - \Phi$, where $\Phi = \frac{1}{N}\|\sum \hat{v}_i\|$.
- **Thresholds (Disorder Index):**
  - Elevated Trigger: $\ge 0.40$ (Release: $< 0.30$)
  - High Trigger: $\ge 0.60$ (Release: $< 0.45$)
  - Critical Trigger: $\ge 0.80$ (Release: $< 0.65$)
  - Persistence: 2 consecutive frames

### 3.6 `IND_BOTTLENECK`: Persistent Bottleneck Formation
- **Description:** Captures the classic bottleneck hydrodynamic failure signature: simultaneous high density and low velocity.
- **Formula:**
  $$\text{Bottleneck Index} = \sigma_r \times \text{Stagnation Ratio}$$
- **Thresholds (Multiplicative Index):**
  - Elevated Trigger: $\ge 0.20$ (Release: $< 0.15$)
  - High Trigger: $\ge 0.35$ (Release: $< 0.25$)
  - Critical Trigger: $\ge 0.55$ (Release: $< 0.45$)
  - Persistence: 3 consecutive frames

### 3.7 `IND_FLOW_INSTABILITY`: Flow Instability and Turbulence
- **Description:** Detects turbulent stop-and-go wave dynamics through velocity coefficient of variation.
- **Formula:** $CV_v = \frac{\sqrt{\text{Var}(v)}}{\max(5.0, \bar{v})}$.
- **Thresholds (Coefficient of Variation):**
  - Elevated Trigger: $\ge 0.30$ (Release: $< 0.20$)
  - High Trigger: $\ge 0.50$ (Release: $< 0.40$)
  - Critical Trigger: $\ge 0.70$ (Release: $< 0.60$)
  - Persistence: 2 consecutive frames

### 3.8 `IND_COMBINED_CONGESTION`: Combined Congestion Risk Warning
- **Description:** Transparent, linear composite index synthesizing spatial saturation, accumulation, stagnation, and opposing turbulence into a single operational risk indicator.
- **Formula:**
  $$I_{comb} = 0.30 \cdot \min\left(1.0, \frac{\sigma_r}{0.70}\right) + 0.25 \cdot \text{NormAccum} + 0.25 \cdot \text{Stagnation} + 0.20 \cdot \min\left(1.0, \frac{\text{Counterflow}}{0.50}\right)$$
- **Thresholds (Risk Score $[0.0, 1.0]$):**
  - Elevated Trigger: $\ge 0.35$ (Release: $< 0.25$)
  - High Trigger: $\ge 0.60$ (Release: $< 0.50$)
  - Critical Trigger: $\ge 0.80$ (Release: $< 0.70$)
  - Persistence: 3 consecutive frames

---

## 4. Evidence and Explainability Contract

Each indicator returns a strongly-typed `IndicatorResult`:
```json
{
  "indicator_id": "IND_OCCUPANCY",
  "name": "High Local Occupancy",
  "state": "CRITICAL",
  "value": 0.782,
  "unit": "ratio",
  "region_id": "south_concourse",
  "timestamp_s": 42.5,
  "window_duration_s": 3.0,
  "input_measurements": ["region_measurement.bbox_coverage_proxy"],
  "calculation_method": "Sum of pedestrian bbox areas intersecting ROI / total ROI pixel area.",
  "evidence": {
    "bbox_coverage_proxy": 0.782,
    "pedestrian_count": 48,
    "persistence_frames": 5
  },
  "explanation": "Region 'south_concourse' bbox coverage proxy is 0.78 (Elevated >= 0.35, High >= 0.55, Critical >= 0.75). State: CRITICAL (persisted 5 frames).",
  "confidence": 0.90,
  "requires_calibration": false
}
```
