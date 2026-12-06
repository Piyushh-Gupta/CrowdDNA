# Milestone M3.1 — Pre-Pilot Feasibility & Pilot Readiness Report

**Document ID:** `M3-DOC-026`  
**Classification:** Milestone Readiness & Governance Sign-Off  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Starting HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Date:** 2026-11-15  
**Related Documents:** All Phase 1 through Phase 7 Milestone Documentation

---

## 1. Executive Summary & Authoritative Milestone Decision

**Formal Milestone Decision:** **`READY AFTER SPECIFIC PREREQUISITES`**

CrowdDNA has completed all software engineering, data contracts, mathematical calibration modules, and annotation workflow tooling required to execute its first empirical real-world validation pilot.

### Explicit Scientific Boundary Distinctions:
To prevent scientific inflation, we separate the project's milestones into distinct evidence tiers:
1. **Engineering Implementation:** **100% COMPLETE**. Code, adapters, workflows, and APIs are implemented.
2. **Software Tests:** **100% PASSING**. 745 Python unit/integration tests and 50 TypeScript Vitest tests pass with zero errors.
3. **Dataset Access & Sources:** **OFFICIALLY VERIFIED**. Working URLs, official publishers, licenses, and sequence details confirmed for PETS 2009, MOT20, and Oxford Town Centre.
4. **Real-World Video Acquired:** **PENDING HUMAN DOWNLOAD**. Zero raw video files exist locally in the repository (`data/raw/` is initialized but empty).
5. **Human Annotations Completed:** **PENDING PILOT LAUNCH**. Software workflow is verified; live scoring has not yet begun.
6. **Physical Calibration Measured:** **UNMEASURED IN FIELD**. Linear algebra DLT is verified; physical surveying of GCPs awaits camera access.
7. **Real-World Predictive Validation:** **NOT VALIDATED**. Supervised models currently reflect heuristic distillations of synthetic PySocialForce simulation rules; real-world predictive validation begins only after empirical ground truth is acquired.

---

## 2. Synthesis of Public Dataset Discovery

Across 12 evaluated public research datasets:
- **Zero Datasets Contain Congestion Ground Truth:** Public datasets supply 2D bounding boxes (MOT20), head-point coordinates (Mall, ShanghaiTech), or tracking splines (UCY). None supply labels for macroscopic flow breakdown, Fruin Level of Service, or crowd danger.
- **Static Image Benchmarks Rejected:** ShanghaiTech Part A/B and UCF-QNRF consist of static independent photographs; they cannot support temporal velocity or flow derivatives.
- **Staged Anomaly Datasets Rejected:** UMN Crowd Activity depicts staged acting students running on grass at $320 \times 240$; UCSD Pedestrian is low-resolution grayscale ($238 \times 158$) focused on bicycle intrusions.
- **Recommended Pilot Corpus:**
  1. **PETS 2009 (Camera View 001, S2.L1 and S2.L2):** Calibrated outdoor campus walkway; provides Free Flow (Class 0) and Dense Bottleneck Crossing (Class 2).
  2. **MOT20 (Sequence MOT20-02):** High-density indoor transit concourse ($1920 \times 1080$, 25 fps); provides Impeded Flow (Class 1) and Dense Flow (Class 2).
  3. **Oxford Town Centre (Cornmarket Street):** Calibrated HD urban street sequence; provides Free Flow (Class 0) and Stagnant Queuing (Class 3).

### Camera Scale Feasibility:
- A **two-camera pilot** (PETS 2009 + MOT20) or even a **single-camera pilot** (PETS 2009 View 001 S2.L1/S2.L2) is completely sufficient for initial feasibility.
- A three-camera pilot is supported but should not be treated as a blocking prerequisite.

---

## 3. The 30–50 Window Feasibility Batch Protocol

Before committing to a 200-window or 1,000-window annotation workload, the project will execute an initial **Feasibility Batch of 30–50 temporal windows**:

```
[Feasibility Batch Architecture]
├── Volume: 30–50 temporal windows (10 frames / 1.0s each at 10 fps)
├── Source: Extracted from PETS 2009 S2.L1 (25 windows) and S2.L2 (25 windows)
├── Taxonomy: 4-Class Pilot Rubric (Free, Impeded, Dense, Stagnant)
├── Workforce: 1–2 raters (45–60 minutes per rater)
└── Purpose: Workflow and taxonomy validation ONLY (NOT for model training)
```

### What the Feasibility Batch Evaluates:
1. **Taxonomy Comprehension:** Can raters clearly distinguish Class 0 (Free Flow) from Class 1 (Impeded Flow) based on observable passing maneuvers?
2. **Ambiguity Frequency:** What percentage of windows are flagged as `is_ambiguous = True`? If ambiguity exceeds $20\%$, the behavioral criteria must be refined before expanding.
3. **Adjudication Feasibility:** Can a senior reviewer resolve conflicts in $< 2\text{ minutes}$ per contested window?
4. **Understanding Agreement Statistics:**
   > [!NOTE]
   > On small samples ($N = 30\text{--}50$) or highly imbalanced datasets, Fleiss' $\kappa$ and Cohen's kappa are mathematically unstable. A single discordant rating in a rare class can deflate kappa substantially. Therefore, **Fleiss' $\kappa \ge 0.65$ must NOT be an unquestionable scientific veto for the initial 30-window batch.** Percentage observed agreement and qualitative feedback will take precedence during the feasibility stage.

---

## 4. Annotation Workflow Architecture & Rater Flexibility

The newly implemented and tested workflow subsystem ([`crowdflow_dna/annotation/workflow.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/workflow.py)) provides complete flexibility:
- **Single-Rater Mode:** Enables an individual researcher to annotate the 30-window feasibility batch in under an hour to verify toolchain mechanics.
- **Dual-Rater Mode:** Enables 2 raters to score windows independently, reporting Cohen's kappa and conflict locations.
- **Multi-Rater Panel (3 Raters + Adjudicator):** Activated when scaling up to the 200-window benchmark.
- **Integrity Validation:** Every export validates window completeness and signs the JSON payload with an internal SHA-256 hash.

---

## 5. Physical Field Calibration Protocol

The field calibration checklist ([`docs/m3/M3_1_CALIBRATION_CHECKLIST.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_CALIBRATION_CHECKLIST.md)) defines how a single camera installation can achieve verified physical metric calibration:
- 4 primary surveyed Ground Control Points (GCPs) measured via laser rangefinder.
- 2 independent out-of-sample Check Points withheld from DLT estimation.
- Rejection threshold: Reprojection error $> 0.25\text{ m}$.
- Monitored area calculated via the Shoelace polygon formula.
- Uncalibrated feeds automatically fall back to proxy count mode, ensuring safety.

---

## 6. Verification Summary & Test Evidence

All new and pre-existing tests were executed and passed with 100% success:

| Test Harness | Scope | Pre-Existing Tests | New Readiness Tests | Total Passed | Failed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Pytest Backend** | Annotation, Datasets, Geometry, Pipeline, Models | 737 | **8** (`test_annotation_workflow.py`) | **745** | **0** |
| **Vitest Frontend** | Banners, Breakdown, Dashboard, API Client | 50 | 0 | **50** | **0** |
| **Ruff Linter** | Entire Python codebase | Clean | Clean | Clean | **0** |
| **Oxlint Linter** | Frontend TypeScript | Clean | Clean | Clean | **0** |
| **Vite Compiler** | Production bundle | Clean | Clean | Clean | **0** |

---

## 7. Action Items for Project Owner

To proceed to live video execution of the 30–50 window feasibility batch, the project owner should provide or authorize:

1. **Approve Dataset Acquisition:** Authorize downloading sequence `S2_L1` and `S2_L2` from PETS 2009 (`http://www.cvg.rdg.ac.uk/PETS2009/a.html`, $\approx 850\text{ MB}$).
2. **Designate 1 Initial Reviewer:** Designate 1 individual (can be the project owner or developer) to score the 30 extracted windows ($\approx 45\text{ minutes}$).
3. **Review Licensing:** Confirm non-commercial academic research compliance for PETS 2009.
