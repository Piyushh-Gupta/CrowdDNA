# CrowdDNA M3.5 — Indicator Threshold Rationale & Hysteresis Design

**Document Status:** Complete Scientific & Engineering Rationale  
**Author:** Principal AI/ML Engineer, Crowd Dynamics Researcher & Technical Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Package:** `crowdflow_dna/indicators`

---

## 1. Threshold Categorization Framework

To prevent arbitrary thresholds from being presented as physical absolutes, CrowdDNA classifies all operational thresholds into three distinct governance categories:

1. **Category A: Externally Validated Empirical Thresholds:**  
   Derived from published crowd hydrodynamic research (e.g., Fruin's pedestrian level of service standards, Helbing's stop-and-go wave thresholds). Strictly requires physical calibration.
2. **Category B: Benchmark-Calibrated Engineering Heuristics:**  
   Derived from empirical distributions on public surveillance datasets (`MOT20` and `PETS 2009`). These govern image-space proxies (coverage ratios, bounding box densities).
3. **Category C: Operational Safety Heuristics:**  
   Designed to eliminate sensor chatter, false alarm cascades, and transient detector flutter (persistence counters and hysteresis margins).

---

## 2. Threshold Calibration and Rationale Matrix

| Indicator ID | Category | Elevated Trigger / Release | High Trigger / Release | Critical Trigger / Release | Persistence Frames | Empirical & Physical Rationale |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`IND_OCCUPANCY`** | Cat B | $0.35$ / $0.25$ | $0.55$ / $0.45$ | $0.75$ / $0.65$ | 3 frames | In image space, bounding box coverage of $0.35$ corresponds to dense queuing where pedestrians begin losing lateral passing space. At $0.75$, visual overlap exceeds $50\%$, corresponding to extreme congestion where physical contact is imminent. |
| **`IND_ACCUMULATION`** | Cat B | $+1.0$ / $+0.5$ | $+2.5$ / $+1.8$ | $+4.0$ / $+3.0$ | 2 windows | In transit bottlenecks, an influx exceeding $+2.5\text{ ped/s}$ over a 3.0s window indicates surge inflow that exceeds nominal egress rates, leading to rapid pool formation. |
| **`IND_MOVEMENT_REDUCTION`** | Cat B | $0.40$ / $0.30$ | $0.65$ / $0.50$ | $0.85$ / $0.70$ | 3 frames | A stagnation ratio $\ge 0.65$ (pedestrians moving $< 5\text{ px/s}$) signifies that free-flow transit has transitioned into a standing queue. At $0.85$, flow has effectively collapsed. |
| **`IND_COUNTER_FLOW`** | Cat B | $0.20$ / $0.15$ | $0.35$ / $0.25$ | $0.50$ / $0.40$ | 2 frames | Flannery et al. and Helbing et al. demonstrate that when opposing stream fraction in a narrow corridor exceeds $20\%$, lane formation breaks down and turbulent mixing increases flow resistance. At $50\%$, gridlock occurs. |
| **`IND_DIVERGENCE`** | Cat B | $0.40$ / $0.30$ | $0.60$ / $0.45$ | $0.80$ / $0.65$ | 2 frames | A disorder index $> 0.60$ ($\Phi < 0.40$) indicates chaotic, multi-directional scattering rather than coherent directional evacuation. |
| **`IND_BOTTLENECK`** | Cat B | $0.20$ / $0.15$ | $0.35$ / $0.25$ | $0.55$ / $0.45$ | 3 frames | Joint product of coverage and stagnation. Evaluates physical bottleneck accumulation where high volume is trapped with low discharge velocity. |
| **`IND_FLOW_INSTABILITY`**| Cat B | $0.30$ / $0.20$ | $0.50$ / $0.40$ | $0.70$ / $0.60$ | 2 frames | Coefficient of variation $CV_v > 0.50$ captures stop-and-go shockwaves where queue discharge alternates violently with abrupt blockages. |
| **`IND_COMBINED_CONGESTION`**| Cat B | $0.35$ / $0.25$ | $0.60$ / $0.50$ | $0.80$ / $0.70$ | 3 frames | Linear weighted composite ($0.30\sigma + 0.25\Delta N + 0.25\text{Stag} + 0.20\text{CFlow}$) providing single-pane operator triage. |

---

## 3. Hysteresis State Machine Architecture

In surveillance computer vision, momentary detector false negatives, occlusions from structural pillars, or single-frame bounding box fluttering cause high-frequency signal noise. Without hysteresis, a threshold at $0.55$ would cause the indicator to rapidly flip between `NORMAL` and `HIGH` on adjacent frames (alarm chattering).

### 3.1 Dual-Threshold Schmitt Trigger Mechanism
To eliminate chattering, CrowdDNA employs a dual-threshold Schmitt trigger design:
- **Escalation Rule:** An indicator in `NORMAL` or `ELEVATED` state can only escalate to `HIGH` if the measurement exceeds the **Trigger Threshold** ($T_{high} = 0.55$) AND satisfies the **Persistence Requirement** ($P \ge 3\text{ frames}$).
- **De-escalation Rule:** Once in `HIGH` state, the indicator *remains* in `HIGH` even if the value drops below $0.55$, as long as it stays above the **Release Threshold** ($R_{high} = 0.45$). It only de-escalates to `ELEVATED` when the measurement drops strictly below $0.45$.

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> ELEVATED: Value >= 0.35
    ELEVATED --> NORMAL: Value < 0.25
    ELEVATED --> HIGH: Value >= 0.55 (persisted 3 frames)
    HIGH --> ELEVATED: Value < 0.45
    HIGH --> CRITICAL: Value >= 0.75 (persisted 3 frames)
    CRITICAL --> HIGH: Value < 0.65
```

---

## 4. Missing Data and Quality Guardrails

1. **No False Normal:** If video ingestion drops frames or a region experiences $> 50\%$ detection failure, the indicator immediately shifts to `INSUFFICIENT_DATA`. It is strictly forbidden to default missing values to 0.0, which would falsely report a safe `NORMAL` condition.
2. **Calibration Safeguard:** Physical density indicators strictly output `CALIBRATION_REQUIRED` when running on uncalibrated camera streams, preventing misleading metric claims.
