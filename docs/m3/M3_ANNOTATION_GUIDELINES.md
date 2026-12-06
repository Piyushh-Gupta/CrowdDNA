# Milestone M3 — Human Crowd Dynamicist Annotation Guidelines

**Document Version**: 1.0.0  
**Milestone**: Milestone M3 — Real-World Ground Truth & Measurement Validation  
**Target Audience**: Certified Human Crowd Dynamicists & Senior Adjudicators  
**Date**: November 15, 2026  
**Governance Standard**: Seven-Class FlowState Behavioral Taxonomy (`FlowStateClass`)  

---

## 1. Purpose and Operational Philosophy

Accurate crowd safety modeling requires moving beyond arbitrary subjective impressions. Visual density alone is deceptive: a static, orderly crowd waiting at a crosswalk can exhibit high visual density without being at risk, while a moderate-density crowd experiencing sudden counter-flow turbulence at a bottleneck can rapidly deteriorate into shockwaves.

These guidelines establish rigorous behavioral, observable, and temporal criteria for human dynamicists annotating video sequences in CrowdDNA.

### Core Principles:
1. **Temporal Context is Mandatory**: Annotators shall never classify isolated static video frames. Every annotation must be assigned by observing a minimum **$3.0\text{-second}$ temporal window** ($W = 10\text{--}30\text{ frames}$) to observe pedestrian speed choices, overtaking capability, and headway adjustments.
2. **Kinematic Evidence Over Visual Clutter**: Headway distance, passing freedom, velocity consistency, and stop-and-go shockwaves govern class assignment.
3. **Class 6 Isolation**: Class 6 (*Dangerous Compression*) strictly requires independent, verified physical incident documentation. It shall **never be assigned from monocular visual impression alone**.

---

## 2. Seven-Class Operational Flow Taxonomy (`FlowStateClass`)

```mermaid
flowchart LR
    C0["Class 0: Free Flow
    (LOS A-C)"] --> C1["Class 1: Increasing Concentration
    (LOS D)"]
    C1 --> C2["Class 2: Impeded Flow
    (LOS E)"]
    C2 --> C3["Class 3: Bottleneck Formation"]
    C3 --> C4["Class 4: Flow Breakdown
    (LOS F)"]
    C4 --> C5["Class 5: Persistent Restriction"]
    C5 -. Requires External Incident .-> C6["Class 6: Dangerous Compression
    (Restricted)"]
```

---

### Class 0: Free Flow (LOS A–C)
- **Fruin Alignment**: Level of Service A, B, and C.
- **Physical Characteristics**: Density $\rho < 0.70\text{ ped/m}^2$, mean walking speed $\bar{v} \ge 1.20\text{ m/s}$.
- **Observable Evidence**:
  - Pedestrians walk at their naturally preferred unconstrained locomotion speed.
  - Overtaking slower pedestrians is effortless without altering walking paths.
  - Ample interpersonal buffer ($> 1.5\text{ m}$ headway between individuals).
  - Cross-directional passing occurs with zero deceleration.
- **Inclusion Criteria**: Completely unrestricted locomotion; no involuntary queueing.
- **Exclusion Criteria**: Platooning or trailing behind slower individuals for $> 2.0\text{ seconds}$.

---

### Class 1: Increasing Concentration (LOS D)
- **Fruin Alignment**: Level of Service D.
- **Physical Characteristics**: Density $0.70 \le \rho < 1.40\text{ ped/m}^2$, mean walking speed $0.90 \le \bar{v} < 1.20\text{ m/s}$.
- **Observable Evidence**:
  - Pedestrians visibly alter lateral paths to bypass oncoming or slower individuals.
  - Natural speed selection is slightly restricted; temporary formation of loose moving platoons.
  - Minor deceleration during counter-directional flow crossing, but forward progress is continuous.
- **Inclusion Criteria**: Observable path adjustments; localized density increases without flow stoppage.
- **Exclusion Criteria**: Full halts; physical contact; queueing.

---

### Class 2: Impeded Flow (LOS E)
- **Fruin Alignment**: Level of Service E.
- **Physical Characteristics**: Density $1.40 \le \rho < 2.00\text{ ped/m}^2$, mean walking speed $0.40 \le \bar{v} < 0.90\text{ m/s}$.
- **Observable Evidence**:
  - Forward locomotion is constrained by the speed of the collective platoon.
  - Overtaking is severely restricted or virtually impossible.
  - Stride length is visibly shortened; pedestrians transition from natural stride to shuffling gait.
  - Intermittent involuntary pauses ($< 1.0\text{ second}$).
- **Inclusion Criteria**: Inability to select personal walking speed; continuous platooning.
- **Exclusion Criteria**: Stationary queues lasting $> 3.0\text{ seconds}$; backward shockwaves.

---

### Class 3: Bottleneck Formation
- **Physical Characteristics**: Localized density gradient upstream of a physical or virtual constriction.
- **Observable Evidence**:
  - Funnel-shaped crowd accumulation upstream of a narrow doorway, turnstile, escalator, or corridor constriction.
  - Divergence in flow speed: high velocity downstream of the choke point, stagnation upstream.
  - Inter-pedestrian spacing contracts significantly at the constriction entrance ($headway < 0.5\text{ m}$).
- **Inclusion Criteria**: Clear spatial convergence into an identifiable physical or optical constriction.
- **Exclusion Criteria**: Uniform open-area congestion without spatial constriction.

---

### Class 4: Flow Breakdown (LOS F)
- **Fruin Alignment**: Level of Service F.
- **Physical Characteristics**: Density $\rho \ge 2.00\text{ ped/m}^2$, mean walking speed $\bar{v} < 0.40\text{ m/s}$.
- **Observable Evidence**:
  - Complete breakdown of laminar pedestrian flow.
  - Emergence of backward-propagating stop-and-go shockwaves (waves of sudden halts propagating against the direction of travel).
  - Involuntary halts lasting between $1.0$ and $5.0\text{ seconds}$.
  - Pedestrians visibly wait for space ahead to clear before taking steps.
- **Inclusion Criteria**: Stop-and-go wave dynamics; involuntary halts; cyclic compression-expansion.
- **Exclusion Criteria**: Orderly, voluntary queueing (e.g. ticket line, coffee queue).

---

### Class 5: Persistent Restriction
- **Physical Characteristics**: Density $\rho \ge 2.50\text{ ped/m}^2$, mean walking speed $\bar{v} < 0.15\text{ m/s}$.
- **Observable Evidence**:
  - Continuous stagnation lasting $> 5.0\text{ seconds}$ across the monitored zone.
  - Zero or near-zero forward progress; pedestrians shuffle laterally in place.
  - Interpersonal space $< 0.3\text{ m}$; personal body buffer collapsed.
  - Noticeable signs of collective restlessness (frequent head movements, torso reorientation).
- **Inclusion Criteria**: Prolonged stagnation without forward flow; persistent lack of headway.
- **Exclusion Criteria**: Temporary shockwaves that dissipate within $< 3.0\text{ seconds}$.

---

### Class 6: Dangerous Compression (Restricted Governance)
- **Physical Characteristics**: Compressive physical forces ($F > 1.0\text{--}4.5\text{ kN/m}$), turbulent crowd collapse, asphyxiation hazard.
- **MANDATORY GOVERNANCE CLAUSE**:
  > [!CAUTION]
  > **STRICT ADJUDICATION RULE FOR CLASS 6**:
  > Monocular surveillance video cannot measure lateral compressive force. Optical occlusion and visual body overlap in dense crowds can easily simulate physical compression.
  > Therefore, **Class 6 strictly CANNOT be assigned by visual impression alone**.
  > - An annotator selecting Class 6 must supply an independent, verified external incident record (`verified_external_incident = True`).
  > - Supported evidence includes official municipal incident logs, verified medical responder logs, or documented structural barrier failures.
  > - Any visual annotation of Class 6 lacking external incident corroboration is **automatically rejected by the adjudication engine** and down-classified to Class 5 (*Persistent Restriction*).

---

## 3. Disambiguation of Edge Cases & Ambiguities

### 3.1 Voluntary Queues vs. Involuntary Breakdowns
- **The Ambiguity**: People standing in an orderly line at an airport ticket counter or venue entrance exhibit high local density and zero velocity, which can superficially mimic Class 5.
- **Disambiguation Rule**:
  - Examine body orientation, luggage positioning, and interpersonal spacing.
  - If pedestrians stand calmly facing a service point with stable headway, tag with attribute `voluntary_queuing` and classify as **Class 1** or **Class 2**.
  - If people are attempting to move forward but are blocked by crowd mass with lateral shuffling and agitation, classify as **Class 4** or **Class 5**.

### 3.2 Transient Shockwaves vs. Persistent Jams
- If a halt wave propagates and clears within $2.0\text{ seconds}$ (flow resumes to $> 0.8\text{ m/s}$), classify as **Class 4** (*Flow Breakdown*).
- If the halt persists without recovery across the entire temporal window, classify as **Class 5** (*Persistent Restriction*).

---

## 4. Confidence Scoring and Inter-Rater Adjudication

Annotators must provide a self-reported confidence score $\gamma \in [0.0, 1.0]$:
- **$\gamma \ge 0.85$ (High Confidence)**: Unambiguous kinematic indicators; clear visibility; minimal camera occlusion.
- **$0.65 \le \gamma < 0.85$ (Moderate Confidence)**: Partial optical occlusion; boundary cases between adjacent Fruin classes.
- **$\gamma < 0.65$ (Low Confidence / Contested)**: Heavy glare, extreme distance, or ambiguous voluntary behavior.

### Inter-Annotator Agreement Thresholds:
- **Fleiss' Kappa $\kappa \ge 0.75$**: Excellent agreement; consensus label computed via majority vote.
- **$0.60 \le \kappa < 0.75$**: Acceptable agreement; borderline windows routed to Senior Adjudicator review.
- **$\kappa < 0.60$**: Inadequate consensus; entire sequence quarantined for joint review.
