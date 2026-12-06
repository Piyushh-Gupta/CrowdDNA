# Milestone M3.1 — Annotation Workflow Readiness & Human Resource Strategy

**Document ID:** `M3-DOC-023`  
**Classification:** Annotation Architecture & Workflow Verification  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_1_PUBLIC_DATASET_DISCOVERY.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_PUBLIC_DATASET_DISCOVERY.md)
- [`M3_1_MINIMUM_VIABLE_PILOT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_MINIMUM_VIABLE_PILOT.md)
- [`M3_ANNOTATION_GUIDELINES.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ANNOTATION_GUIDELINES.md)

---

## 1. Executive Summary

A core lesson from Milestone M3 is that architectural planning must not outpace operational feasibility. Setting up complex multi-rater protocols before verifying whether raters are available creates false milestones.

This document verifies the **Annotation Workflow Subsystem** implemented in [`crowdflow_dna/annotation/workflow.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/workflow.py). It demonstrates how the workflow gracefully scales from a **single exploratory rater** up to a **three-rater consensus panel with formal adjudication**, ensuring the software is immediately executable regardless of human team size.

---

## 2. Feature Implementation & Readiness Audit

The table below contrasts previously missing functionality with the verified implementation:

| Workflow Requirement | Previous State | Implemented & Verified in `workflow.py` | Unit Test Coverage |
| :--- | :---: | :---: | :--- |
| **Stable Window Identifiers** | Ad-hoc string formatting | `generate_window_id()`: Deterministic, collision-resistant identifier format | `test_window_id_stability_and_determinism` |
| **Temporal Window Slicing** | Manual script | `WindowExtractor`: Configurable frame slicing with boundary validation | `test_window_extractor_sampling_and_strides` |
| **Streamlined Taxonomy** | 7 classes (unobservable Class 6) | `PilotFlowClass`: 4 distinct operational classes with bidirectional mappings | `test_pilot_flow_class_mappings` |
| **Annotator Separation** | Shared dict structures | `AnnotatorAssignmentManager`: Isolated rater storage; zero cross-rater leakage | `test_annotator_assignment_and_rater_isolation` |
| **Revision History** | Overwrites prior entries | Auto-incrementing `revision` counter on resubmissions | `test_annotator_assignment_and_rater_isolation` |
| **Ambiguity & Cues** | Free text only | Typed boolean `is_ambiguous` and structured `behavioral_cues` tags | `test_annotator_assignment_and_rater_isolation` |
| **Adjudication Ledger** | Documented rubric | `PilotAdjudicationDecision`: Formal conflict arbitration ledger | `test_conflict_detection_and_adjudication` |
| **Export Validation** | Raw JSON dumping | `WorkflowExportValidator`: Completeness check + SHA-256 package checksum | `test_export_validation_and_checksum_integrity` |

---

## 3. The 4-Class Operational Pilot Taxonomy

To eliminate subjective boundary disputes and prevent false claims regarding fatal crush, the pilot uses a **4-class behavioral taxonomy**:

```
[4-Class Pilot Flow Taxonomy]
├── Class 0: Free Flow (Fruin LOS A–B)
│   - Density: < 0.5 ped/m²
│   - Mean Speed: > 1.2 m/s
│   - Visual Cues: Unconstrained walking, open space, free passing, zero queues.
│
├── Class 1: Impeded Flow (Fruin LOS C–D)
│   - Density: 0.5 – 1.2 ped/m²
│   - Mean Speed: 0.8 – 1.2 m/s
│   - Visual Cues: Lane formation, platooning, passing requires conscious steering.
│
├── Class 2: Dense / Constrained Flow (Fruin LOS E–F)
│   - Density: > 1.5 ped/m²
│   - Mean Speed: 0.35 – 0.8 m/s
│   - Visual Cues: Shuffle gait, involuntary pace matching, localized bottleneck wedge.
│
└── Class 3: Stagnant Queue / Bottleneck (Arrested Flow)
    - Density: Elevated or structured
    - Mean Speed: < 0.35 m/s
    - Visual Cues: Stationary lines, near-zero forward progress, stop-and-go halting.
```

> [!CAUTION]
> **Scientific Mandate on Class 6:**  
> The 7-class taxonomy's Class 6 (*Dangerous Compression*) requires physical compressive forces ($> 1,000\text{ N}$) and asphyxia. Because cameras cannot measure pressure forces, **Class 6 is strictly excluded from surveillance annotation** and rejected by `PilotFlowClass.from_7class()`.

---

## 4. Human Resource Scaling Strategy

We do not assume the project owner has immediate access to 3 trained crowd dynamicists. The workflow supports three progressive operational tiers:

```
[Tier 1: Single-Rater Feasibility Batch (30–50 Windows)]
  - Raters: 1 annotator (Project Owner or CV Engineer)
  - Effort: 45–60 minutes
  - Goal: Validate window slicing, taxonomy clarity, and feature correlation.
  - Metrics: Label distribution, confidence histogram, ambiguity rate.
            │
            ▼ (If successful, invite second rater)
[Tier 2: Dual-Rater Agreement Batch (50 Windows)]
  - Raters: 2 independent annotators
  - Effort: 1.5 hours per rater
  - Goal: Validate inter-rater reliability.
  - Metrics: Percentage agreement, Cohen's kappa.
            │
            ▼ (If agreement kappa >= 0.60, expand to full panel)
[Tier 3: Multi-Rater Consensus Panel (200 Windows)]
  - Raters: 3 independent raters + 1 senior adjudicator
  - Effort: 5 hours per rater
  - Goal: Generate published benchmark dataset.
  - Metrics: Fleiss' kappa, adjudicated consensus rate.
```

---

## 5. End-to-End Workflow Execution Trace

The entire annotation lifecycle executes via verified Python interfaces:

```python
from crowdflow_dna.annotation.workflow import (
    WindowExtractor,
    AnnotatorAssignmentManager,
    PilotAnnotation,
    PilotFlowClass,
    WorkflowExportValidator,
)

# 1. Extract non-overlapping 10-frame temporal windows from video sequence
extractor = WindowExtractor(window_size_frames=10, stride_frames=10)
windows = extractor.extract_windows(
    sequence_id="PETS2009-S2L1",
    total_frames=500,
    fps=10.0,
    camera_id="View_001",
    max_windows=50,  # 50-window feasibility batch
)

# 2. Register annotator panel (1, 2, or 3 raters)
manager = AnnotatorAssignmentManager(registered_raters=["RATER_A", "RATER_B"])
assignments = manager.assign_windows(windows)

# 3. Raters submit independent annotations in isolated sessions
manager.submit_annotation(
    PilotAnnotation(
        window_id=windows[0].window_id,
        sequence_id="PETS2009-S2L1",
        rater_id="RATER_A",
        assigned_class=PilotFlowClass.FREE_FLOW,
        confidence=0.95,
        behavioral_cues=["open_spacing"],
    )
)

# 4. Compute inter-rater agreement across common windows
agreement = manager.compute_agreement([w.window_id for w in windows])

# 5. Export versioned package with cryptographic checksum
is_valid, summary = WorkflowExportValidator.validate_and_export(
    windows=windows,
    manager=manager,
    output_path="data/annotations/pets2009_s2l1_pilot.json",
    required_raters=1,
)
```

---

## 6. Readiness Sign-Off

The software infrastructure for video annotation is **100% complete and passing all automated tests**. It is ready to accept annotations the moment the project owner reviews the initial feasibility batch.
