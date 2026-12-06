# Milestone M3.1 — Human Ground Truth Pilot Execution Plan

**Document ID:** `M3-DOC-014`  
**Classification:** Operational Study Protocol & Field Annotation Campaign  
**Status:** READY FOR OPERATIONAL EXECUTION  
**Target Milestone:** Stage Gate M3.1 (Real-World Human Ground Truth)  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Related Documents:**
- [`M3_ANNOTATION_GUIDELINES.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ANNOTATION_GUIDELINES.md)
- [`M3_ANNOTATION_PILOT_PROTOCOL.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ANNOTATION_PILOT_PROTOCOL.md)
- [`M3_DATASET_SUITABILITY_MATRIX.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_DATASET_SUITABILITY_MATRIX.md)

---

## 1. Executive Summary & Objective

Milestone M3 established the algorithmic foundation, calibration geometry, feature engineering, and inference architecture for crowd risk analysis. However, a scientific barrier remains: **zero commercial or public datasets currently contain validated human ground-truth labels for crowd crush, turbulence, or macroscopic flow risk.**

Stage Gate M3.1 resolves this limitation through a controlled, multi-rater human annotation campaign producing the first scientifically defensible, camera-disjoint benchmark dataset for real-world crowd dynamics.

This document details the operational execution plan to recruit raters, extract video sequences, conduct multi-rater scoring, compute inter-rater reliability, and freeze the benchmark dataset.

---

## 2. Dataset Scope & Video Corpus Selection

The pilot campaign samples **60 continuous video sequences** yielding exactly **1,000 non-overlapping temporal windows** (10 frames / 1.0 second each at 10 fps) across **8 diverse camera viewpoints**:

| Viewpoint ID | Source Dataset | Scene Context | Camera Perspective | Native Resolution | Total Windows | Target Regimes |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `CAM-MOT-01` | MOT20-01 | Indoor Exhibition Hall | High-angle oblique | $1920 \times 1080$ | 125 | Free Flow, Impeded Flow |
| `CAM-MOT-02` | MOT20-02 | Indoor Transit Hub | Overhead / High oblique | $1920 \times 1080$ | 125 | Bi-directional Crossing |
| `CAM-MOT-03` | MOT20-03 | Outdoor Plaza (Night) | High oblique | $1920 \times 1080$ | 125 | Low-light Free Flow |
| `CAM-MOT-05` | MOT20-05 | Outdoor Public Square | Low oblique / Crowd level | $1654 \times 1080$ | 125 | Severe Density, Multi-directional |
| `CAM-PETS-01` | PETS 2009 S2.L1 | Outdoor Walkway (Sparse) | Medium oblique | $768 \times 576$ | 125 | Free Flow, Sparse Groups |
| `CAM-PETS-02` | PETS 2009 S2.L2 | Outdoor Walkway (Dense) | Medium oblique | $768 \times 576$ | 125 | Dense Crossing, Chokepoints |
| `CAM-NYGC-01` | NY Grand Central 01 | Main Concourse Central | High ceiling oblique | $720 \times 480$ | 125 | Multi-directional Transit Flow |
| `CAM-NYGC-02` | NY Grand Central 02 | Terminal Gate Approach | Narrow perspective | $720 \times 480$ | 125 | Bottleneck Queuing, Stationary |

---

## 3. Personnel, Recruitment & Rater Panel Structure

The annotation team comprises 4 certified individuals:

```
[Senior Adjudicator / Principal Scientist]
                   │
                   ▼ (Resolves Disagreements / Oversees Quality)
       ┌───────────┼───────────┐
       ▼           ▼           ▼
   [Rater A]   [Rater B]   [Rater C]
 (Domain Eng) (CV Analyst) (Trained Rater)
```

1. **Raters A, B, and C (3 Independent Raters):**
   - Must complete 8 hours of training on the [7-Class Crowd Behavioral Taxonomy](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ANNOTATION_GUIDELINES.md).
   - Must achieve $\ge 80\%$ agreement on a pre-qualification test of 20 benchmark clips prior to production rating.
   - Score every window independently in isolated sessions with zero cross-rater communication.
2. **Senior Adjudicator (Crowd Dynamics Research Scientist):**
   - Blind to individual rater identities during adjudication.
   - Arbitrates any window where consensus is not unanimous or where Fleiss' $\kappa < 0.65$.

---

## 4. Four-Week Operational Timeline

```
Week 1: Data Preparation & Rater Certification
├── Day 1-2: Frame extraction, sequence stabilization, downsampling to 10 fps
├── Day 3: Video clip anonymization (blurring faces/identifiers)
└── Day 4-5: Rater calibration workshop & 20-clip qualification exam

Week 2: Independent Annotation Wave 1 (500 Windows)
├── Day 6-8: Raters score Windows 001–250 (CAM-MOT-01 through 03)
├── Day 9-10: Raters score Windows 251–500 (CAM-MOT-05, CAM-PETS-01)
└── Day 10: Interim agreement check; identify systematic rater bias

Week 3: Independent Annotation Wave 2 (500 Windows)
├── Day 11-13: Raters score Windows 501–750 (CAM-PETS-02, CAM-NYGC-01)
├── Day 14-15: Raters score Windows 751–1000 (CAM-NYGC-02)
└── Day 15: Compute final Fleiss' Kappa across all 1,000 windows

Week 4: Adjudication, Harmonization & Dataset Release
├── Day 16-18: Senior Adjudicator arbitrates split-vote windows
├── Day 19: Harmonize 7-class taxonomy into 3-class operational targets
└── Day 20: Generate SHA-256 manifest and formally freeze M3.1 benchmark
```

---

## 5. Tooling & Digital Infrastructure

1. **Annotation Environment:** Web-based labeling workstation implementing video playback scrubbing, multi-speed review ($0.25\times, 0.5\times, 1.0\times$), and context viewing ($\pm 3$ seconds surrounding each window).
2. **Data Model:** Emits JSON records conforming to `crowdflow_dna/annotation/schemas.py`:
   - `window_id`: Unique identifier (e.g., `CAM-MOT-05-WIN-042`).
   - `rater_id`: Pseudonymized rater ID (`RATER_A`, `RATER_B`, `RATER_C`).
   - `primary_class`: Integer $[0..6]$ representing taxonomy class.
   - `confidence`: Subjective rater certainty $[1..5]$.
   - `visual_cues`: Multi-select tags (e.g., `["chokepoint", "counter_flow", "shuffling"]`).
   - `timestamp`: UTC ISO 8601 recording timestamp.

---

## 6. Acceptance Criteria for Milestone M3.1 Release

The M3.1 Ground-Truth Pilot will be declared complete and approved for model training when:
1. **Completion:** $1,000 / 1,000$ windows scored by all 3 independent raters ($3,000$ total records).
2. **Reliability Gate:** Global Fleiss' $\kappa \ge 0.65$ across the 7-class taxonomy.
3. **Harmonized Agreement:** Minimum 2-out-of-3 rater agreement on $\ge 90\%$ of windows prior to adjudication.
4. **Adjudication:** 100% of non-unanimous windows adjudicated and signed off by the Senior Adjudicator.
5. **Integrity:** Complete cryptographic dataset manifest signed with SHA-256 checksums.
