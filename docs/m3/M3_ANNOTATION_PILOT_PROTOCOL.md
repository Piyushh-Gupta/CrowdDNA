# Milestone M3 — Human Annotation Pilot Protocol

**Document Version**: 1.0.0  
**Milestone**: Milestone M3 — Stage Gate M3.1 Protocol  
**Date**: November 15, 2026  
**Auditor**: Principal AI/ML Systems Architect & Lead Research Scientist  
**Implementation Tooling**: `crowdflow_dna/annotation/quality.py` & `agreement.py`  

---

## 1. Executive Summary & Purpose

The purpose of the **Stage Gate M3.1 Annotation Pilot** is to establish empirical ground truth on real surveillance video using trained human crowd dynamicists.

Rather than blindly annotating arbitrary frames, this protocol establishes a representative, stratified sampling design that maximizes diversity across:
- Sensor viewpoints (oblique CCTV, elevated balcony, corridor).
- Lighting conditions (outdoor daylight, diffuse overcast, indoor artificial).
- Flow regimes (unimpeded pedestrian locomotion, bottleneck constriction, market stalls, rush-hour concourses).

---

## 2. Pilot Stratification Design

### 2.1 Video Corpus & Sequence Allocation
The pilot corpus comprises **60 continuous video sequences** drawn from three public surveillance datasets:

```mermaid
flowchart TD
    Corpus["Pilot Corpus: 60 Sequences (1,000 Total Windows)"]
    Corpus --> PETS["PETS 2009 (25 Sequences)
    - Outdoor walkway
    - Multi-sensor views 001-004
    - Calibrated ground truth"]
    Corpus --> MOT["MOT20 (20 Sequences)
    - Dense market & concourses
    - Heavy body occlusion
    - High-density stress"]
    Corpus --> NYGC["NYGC Grand Central (15 Sequences)
    - Indoor transit concourse
    - Multi-directional flow
    - Long temporal continuity"]
```

### 2.2 Stratification Parameters
1. **Window Duration**: $3.0\text{ seconds}$ ($90\text{ frames}$ at $30\text{ fps}$, or $22\text{ frames}$ at $7.0\text{ fps}$).
2. **Window Stride**: $1.5\text{ seconds}$ ($50\%$ temporal overlap within contiguous sequences).
3. **Total Windows Sampled**: $N = 1,000$ windows across the 60 sequences.
4. **Independent Viewpoints**: 8 distinct camera mountings (PETS Views 001, 002, 003, 004; MOT20-01, MOT20-02, MOT20-03; NYGC Balcony).
5. **Lighting & Environment Diversity**:
   - Outdoor sunny/shadowed: PETS 2009 S1, S2 runs.
   - Outdoor overcast/dusk: MOT20-01, MOT20-02.
   - Indoor fluorescent / high reflection: MOT20-03, NYGC Grand Central.

---

## 3. Multi-Rater Adjudication Architecture

### 3.1 Rater Assignment
To satisfy statistical power requirements for inter-rater reliability:
- Every window $w_i \in \{1, \dots, 1,000\}$ is independently evaluated by **$M = 3$ certified crowd dynamicists**:
  $$\text{Raters} = \{R_1, R_2, R_3\}$$
- Dynamicists work in isolated evaluation sessions without visibility into peer ratings.
- A senior adjudicator ($R_{\text{adjudicator}}$) reviews all windows failing consensus.

### 3.2 Consensus Decision Rules
For window $w_i$ with ratings $(c_{i,1}, c_{i,2}, c_{i,3})$:

1. **Unanimous Consensus ($c_{i,1} = c_{i,2} = c_{i,3}$)**:
   - Consensus class $C_i = c_{i,1}$.
   - Confidence $\Gamma_i = \frac{1}{3}\sum_{m=1}^3 \gamma_{i,m}$.
   - Direct acceptance into ground-truth registry.
2. **Majority Consensus ($c_{i,1} = c_{i,2} \ne c_{i,3}$)**:
   - If $|c_{i,1} - c_{i,3}| \le 1$ (adjacent classes, e.g. Impeded Flow vs. Bottleneck):
     - Accepted as majority class $C_i = c_{i,1}$.
     - Flagged as `borderline_consensus = True`.
   - If $|c_{i,1} - c_{i,3}| \ge 2$ (non-adjacent divergence, e.g. Free Flow vs. Flow Breakdown):
     - Routed to Senior Adjudicator review.
3. **Complete Divergence ($c_{i,1} \ne c_{i,2} \ne c_{i,3}$)**:
   - Mandatory escalation to Senior Adjudicator.
   - Senior Adjudicator writes formal rationale into [`AdjudicationLog`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/quality.py#L59-L80).

---

## 4. Statistical Acceptance Thresholds & Quality Gates

The pilot campaign is evaluated using [`MultiAnnotatorVerifier`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/quality.py):

### 4.1 Global Inter-Rater Reliability Threshold
- **Fleiss' Multi-Rater Kappa**:
  $$\kappa = \frac{\bar{P} - \bar{P}_e}{1 - \bar{P}_e}$$
  **Acceptance Gate**: $\kappa \ge 0.65$ across the 7-class taxonomy.

### 4.2 Class-Specific Agreement Disaggregation
Aggregate kappa can conceal severe disagreement on rare safety-critical classes. The pilot requires reporting class-specific reliability:
- Free Flow (Class 0): Target $\kappa_0 \ge 0.80$
- Increasing Concentration (Class 1): Target $\kappa_1 \ge 0.65$
- Impeded Flow (Class 2): Target $\kappa_2 \ge 0.60$
- Bottleneck Formation (Class 3): Target $\kappa_3 \ge 0.65$
- Flow Breakdown (Class 4): Target $\kappa_4 \ge 0.70$
- Persistent Restriction (Class 5): Target $\kappa_5 \ge 0.70$
- Dangerous Compression (Class 6): Requires $100\%$ external incident verification.

---

## 5. Tooling Execution Instructions

The pilot workflow uses the existing tested M3 annotation modules:

```bash
# 1. Export pilot candidate windows from dataset adapters
python -m scripts.annotation.export_pilot_windows \
  --datasets mot20 pets2009 nygc \
  --total_windows 1000 \
  --output_dir data/annotation/pilot_windows/

# 2. Run Multi-Rater Verification & Quality Gate
python -c "
from crowdflow_dna.annotation.quality import MultiAnnotatorVerifier
from crowdflow_dna.annotation.schemas import AnnotationSession

sessions = AnnotationSession.load_sessions('data/annotation/completed_sessions/')
verifier = MultiAnnotatorVerifier(min_annotators=3, target_kappa=0.65)
report = verifier.verify_sessions(sessions)
print('Fleiss Kappa:', report.fleiss_kappa)
print('Gate Status:', 'PASS' if report.meets_quality_gate else 'FAIL')
"
```
