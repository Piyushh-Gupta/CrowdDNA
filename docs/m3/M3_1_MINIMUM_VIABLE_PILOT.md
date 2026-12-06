# CrowdDNA M3.1 — Minimum Viable Pilot (MVP) Specification

**Document ID:** `M3-DOC-019`  
**Classification:** Operational Pilot Protocol & Resource Optimization  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_1_FEASIBILITY_AUDIT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_FEASIBILITY_AUDIT.md)
- [`M3_ACCEPTANCE_CORRECTIONS.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ACCEPTANCE_CORRECTIONS.md)
- [`M3_EXTERNAL_DEPENDENCIES.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_EXTERNAL_DEPENDENCIES.md)

---

## 1. Executive Summary & Rationale for Downsizing

The initial M3.1 pilot plan proposed annotating **60 video sequences yielding 1,000 temporal sliding windows across 8 camera viewpoints scored by 3 independent raters** (3,000 total ratings).

The feasibility audit revealed that attempting a 1,000-window campaign at this stage is **scientifically unjustified and operationally premature**:
1. Zero raw video datasets have been downloaded or verified locally.
2. The 7-class taxonomy includes subtle granular distinctions (e.g., distinguishing Class 3 "Bottleneck Formation" from Class 4 "Flow Breakdown") that produce high inter-rater variance without extensive domain training.
3. Class 6 (*Dangerous Compression*) cannot be validated visually and must be excluded from general surveillance labeling.
4. Committing 75+ person-hours of manual labeling before confirming baseline inter-rater agreement ($> 0.65$ Fleiss' $\kappa$) risks generating hundreds of discordant, unusable annotations.

This document defines the **Minimum Viable Pilot (MVP)**: a focused, right-sized pilot designed to prove data feasibility, rater agreement, and geometric calibration at minimal cost and effort.

---

## 2. Minimum Viable Pilot (MVP) Scope vs. Full Proposal

| Dimension | Initial Proposed Pilot | Minimum Viable Pilot (MVP) | Justification |
| :--- | :---: | :---: | :--- |
| **Total Windows** | 1,000 windows | **200 windows** | Sufficient statistical power for Fleiss' $\kappa$ while cutting labeling effort by $80\%$. |
| **Video Sequences** | 60 sequences | **10–12 sequences** | Prevents sequence over-fragmentation; yields $\approx 16\text{--}20$ non-overlapping windows per sequence. |
| **Camera Viewpoints** | 8 cameras | **3 cameras** | Focuses on 3 distinct perspectives: 1 outdoor walkway, 1 high-density concourse, 1 terminal approach. |
| **Taxonomy Classes** | 7 classes | **4 operational classes** | Eliminates ambiguous sub-classes and removes unobservable Class 6. |
| **Independent Raters**| 3 raters + 1 adjudicator | **3 raters + 1 adjudicator** | Preserves multi-rater consensus requirement for Fleiss' $\kappa$. |
| **Total Ratings** | 3,000 evaluations | **600 evaluations** | Reduces rater burden from 75 hours to **$\approx 15$ hours total**. |
| **Calibration Scope** | 8 uncalibrated feeds | **1 physical surveyed camera** | Establishes true ground-truth physical metric accuracy on a real installation. |

---

## 3. Streamlined 4-Class Operational Taxonomy

To maximize inter-rater reliability and align with physical Level of Service definitions, the MVP streamlines the 7-class taxonomy into **4 distinct, visually distinguishable behavioral regimes**:

```
[Crowd Video Stream]
        │
        ├──► Class 0: Free Flow (Fruin LOS A–B)
        │      - Low density (< 0.5 ped/m²), unrestricted walking speed (v > 1.2 m/s), free passing.
        │
        ├──► Class 1: Impeded Flow (Fruin LOS C–D)
        │      - Moderate density (0.5–1.2 ped/m²), passing restricted, speed slightly reduced (0.8–1.2 m/s).
        │
        ├──► Class 2: Dense / Constrained Flow (Fruin LOS E–F)
        │      - High density (> 1.5 ped/m²), shuffle gait, involuntary pace matching (0.35–0.8 m/s).
        │
        └──► Class 3: Stagnant Queue / Bottleneck (Stationary Breakdown)
               - Flow arrested (v < 0.35 m/s), stationary waiting lines or stop-and-go stagnation.
```

> [!IMPORTANT]
> **Exclusion of Class 6 (Dangerous Compression):**  
> Physical crushing forces ($> 1,000\text{ N}$) and compressive asphyxiation cannot be detected reliably from surveillance video without official corroboration (e.g., incident casualty reports). Including it in a visual surveillance pilot invites false positive claims. It is strictly excluded from MVP annotation.

---

## 4. MVP Camera Selection & Sequence Distribution

The 200 temporal windows (each 10 frames / 1.0 second at 10 fps) are drawn equally from 3 verified camera feeds:

| Viewpoint ID | Source Target | Scene Context | Native Resolution | Camera Perspective | Windows Sampled | Target Regime Coverage |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `CAM-PETS` | PETS 2009 View 001 | Outdoor Campus Walkway | $768 \times 576$ | Medium oblique | 70 windows | Class 0 (Free Flow), Class 1 (Impeded) |
| `CAM-MOT` | MOT20-02 | Indoor Transit Concourse | $1920 \times 1080$ | High-angle oblique | 70 windows | Class 1 (Impeded), Class 2 (Dense) |
| `CAM-NYGC` | NY Grand Central | Terminal Approach Hall | $720 \times 480$ | High ceiling oblique | 60 windows | Class 0 (Free Flow), Class 3 (Queue) |

---

## 5. Execution Workflow & Rater Workload

### 5.1 Step 1: Pre-Pilot Qualification (20 Calibration Clips)
- The 3 raters annotate 20 pre-selected benchmark clips representing textbook examples of Classes 0 through 3.
- Target Gate: Minimum $80\%$ pairwise agreement with the senior adjudicator before accessing the 200-window pilot.

### 5.2 Step 2: Independent Scoring (200 Windows)
- Each rater works in an isolated session without observing other raters' choices.
- Scoring time per window: $\approx 1.5\text{ minutes}$ (including reviewing $\pm 3\text{ seconds}$ video context).
- Rater time commitment: $200\text{ windows} \times 1.5\text{ min} = 5.0\text{ hours per rater}$ (15 hours total across 3 raters).

### 5.3 Step 3: Statistical Consensus & Adjudication
- Compute pairwise Cohen's kappa and global Fleiss' $\kappa$.
- Windows with unanimous 3/3 consensus ($p_i = 1.0$) are automatically accepted.
- Windows with split votes (2/3 or 1/1/1) are routed to the Senior Adjudicator for binding arbitration.

---

## 6. Small Physical Calibration Pilot Specification

In parallel with video annotation, a small physical calibration pilot must be executed to validate real-world metric accuracy:

### 6.1 Requirements
1. **Facility:** 1 indoor hallway or outdoor plaza monitored by an accessible, fixed camera.
2. **Ground Survey:**
   - Mark 4 Ground Control Points (GCPs) forming a non-collinear quadrangle on the walking plane.
   - Measure physical inter-point distances using a calibrated laser distance meter ($\pm 2\text{ mm}$ accuracy).
   - Mark 2 independent Check Points ($C_1, C_2$) strictly inside the quadrangle, withheld from DLT estimation.
3. **Validation Metric:**
   Compute physical out-of-sample reprojection error on the check points:
   $$\text{Error} = \|(X_{\text{check}}, Y_{\text{check}}) - H^{-1} (u_{\text{check}}, v_{\text{check}}, 1)^T\|_2$$
4. **Acceptance Threshold:** Real-world reprojection error $\le 0.15\text{ m}$ ($15\text{ cm}$).

---

## 7. Pilot Acceptance Gates & Expansion Trigger

The MVP will be considered successful when:
1. **Completion:** $200 / 200$ windows scored by all 3 raters ($600$ records).
2. **Inter-Rater Reliability:** Fleiss' $\kappa \ge 0.65$ across the 4-class taxonomy.
3. **Consensus Rate:** Minimum $85\%$ of windows achieve at least 2-out-of-3 rater agreement prior to adjudication.
4. **Physical Calibration:** Demonstrated $\le 0.15\text{ m}$ physical reprojection error on the test installation.

### Expansion to Full 1,000-Window Benchmark
Only upon satisfying all 4 MVP acceptance gates should the project commit resources to scale up to the full 1,000-window / 8-camera dataset.
