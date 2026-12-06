# CrowdDNA M3.1 — External Dependencies & Prerequisite Inventory

**Document ID:** `M3-DOC-020`  
**Classification:** Operational Dependency Inventory & Prerequisites Log  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_1_FEASIBILITY_AUDIT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_FEASIBILITY_AUDIT.md)
- [`M3_ACCEPTANCE_CORRECTIONS.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ACCEPTANCE_CORRECTIONS.md)
- [`M3_1_MINIMUM_VIABLE_PILOT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_MINIMUM_VIABLE_PILOT.md)

---

## 1. Executive Summary

Autonomous software agents can author code, build mathematical models, design data contracts, and execute automated regression tests. However, software agents **cannot physically survey real buildings, legally execute academic data agreements, or fabricate human subjective judgments.**

This document provides a comprehensive inventory of all external dependencies, approvals, hardware, and personnel required from the **project owner** before Stage Gate M3.1 can execute.

---

## 2. Dependency Inventory & Action Matrix

The dependencies are categorized into four operational domains:

```
[M3.1 Prerequisites]
        │
        ├──► 1. Raw Dataset Acquisition & Licensing (External Data)
        │
        ├──► 2. Human Annotation Workforce & Tooling (Personnel)
        │
        ├──► 3. Physical Calibration Site & Metrology (Hardware)
        │
        └──► 4. Legal, Privacy & Ethics Compliance (Governance)
```

### Domain 1: Raw Dataset Acquisition & Storage

| Dependency ID | Required Asset / Action | Source / Authority | Storage Quota | Owner Action Required |
| :--- | :--- | :--- | :---: | :--- |
| `DEP-DATA-01` | MOT20 Dataset Archive (`MOT20.zip`) | MOTChallenge (`motchallenge.net`) | $\approx 5\text{ GB}$ | Download raw archive; place into `data/raw/mot20/`. |
| `DEP-DATA-02` | PETS 2009 Multi-View Archive | University of Reading CVG | $\approx 3\text{ GB}$ | Register academic research permission; download sequence files. |
| `DEP-DATA-03` | NY Grand Central Concourse Archive | CUHK MMLab | $\approx 8\text{ GB}$ | Submit academic research agreement; download 33-minute video. |
| `DEP-DATA-04` | Local Staging Storage Allocation | Host Filesystem | $\ge 25\text{ GB}$ | Allocate dedicated non-volatile storage directory for unpacked frames. |

### Domain 2: Human Annotation Workforce & Infrastructure

| Dependency ID | Required Resource | Role & Responsibility | Estimated Effort | Owner Action Required |
| :--- | :--- | :--- | :---: | :--- |
| `DEP-HUM-01` | 3 Independent Annotators | Score 200 video windows against 4-class taxonomy | 5 hours each (15 hours total) | Recruit and compensate 3 annotators (graduate students / CV analysts). |
| `DEP-HUM-02` | 1 Senior Adjudicator | Crowd dynamics expert; resolves split-vote windows | 3–5 hours | Designate senior domain expert for binding arbitration. |
| `DEP-HUM-03` | Annotation Web Platform | Web interface hosting video playback and labeling UI | 1 cloud VM / server | Deploy web labeling server; configure isolated rater accounts. |

### Domain 3: Physical Field Calibration & Metrology

| Dependency ID | Required Hardware / Asset | Technical Specification | Operational Purpose | Owner Action Required |
| :--- | :--- | :--- | :--- | :--- |
| `DEP-CAL-01` | Fixed Camera Installation Access | Fixed indoor hallway or outdoor courtyard camera | Target for real physical ground calibration | Secure physical facility permission to calibrate camera. |
| `DEP-CAL-02` | Calibrated Laser Distance Meter | Accuracy $\pm 2\text{ mm}$, range $\ge 30\text{ m}$ (e.g. Bosch GLM / Leica DISTO) | Survey ground control point coordinates | Provide laser rangefinder or surveyor's tape measure. |
| `DEP-CAL-03` | Optical Floor Target Markers | High-contrast markers (checkerboard tiles / survey tape) | Visible Ground Control Points in camera FOV | Place markers on walking surface during survey calibration. |
| `DEP-CAL-04` | Camera Optical Intrinsic Specs | Focal length, sensor dimensions, lens distortion profile | Compensate barrel distortion prior to DLT | Obtain camera lens datasheet from hardware manufacturer. |

### Domain 4: Legal, Privacy & Regulatory Compliance

| Dependency ID | Governance Requirement | Regulatory Body | Operational Impact | Owner Action Required |
| :--- | :--- | :--- | :--- | :--- |
| `DEP-GOV-01` | CCTV Research Privacy Approval | Institutional Review Board (IRB) / Ethics Committee | Required for recording or processing public footage | Confirm research exemption or IRB protocol compliance. |
| `DEP-GOV-02` | Privacy Redaction Pipeline | Automated face and vehicle license plate blurring | Prevent storing personally identifiable information (PII) | Run pre-processing face-blurring script on extracted pilot windows. |
| `DEP-GOV-03` | Academic Data License Signing | University of Reading & CUHK MMLab | Prohibits commercial redistribution of raw clips | Sign non-commercial research agreements prior to publishing data. |

---

## 3. Clear Boundary: Agent Autonomous Scope vs. Human Owner Mandate

To eliminate ambiguity regarding agent capabilities:

### What the AI Agent CAN Do Autonomously:
- Author and verify dataset adapter parsers in Python.
- Compute mathematical inter-rater reliability (Cohen's kappa, Fleiss' $\kappa$).
- Implement DLT homography estimation and Shoelace polygon algorithms.
- Enforce strict temporal buffer gaps and camera-disjoint data splitting in code.
- Train supervised models on synthetic data to verify pipeline plumbing.
- Execute automated regression test suites and static linters.

### What REQUIRES Human Project Owner Action:
- Approving and executing external file downloads over the network.
- Signing academic research data licenses.
- Recruiting, hiring, and compensating human annotators.
- Visiting physical facilities to measure floor distances with laser tools.
- Operating web labeling portals involving human subjects.

---

## 4. Minimum Prerequisite Checklist for Pilot Launch

Before declaring the Minimum Viable Pilot ready for execution, the project owner must satisfy the following **four prerequisite items**:

1. [ ] **Acquire Pilot Footage:** Download 10–12 video clips across PETS 2009, MOT20, and NY Grand Central into `data/raw/`.
2. [ ] **Recruit Raters:** Appoint 3 individuals for 5 hours of labeling and 1 senior adjudicator.
3. [ ] **Survey One Camera:** Measure 4 ground control points on 1 camera installation site.
4. [ ] **Sign Agreements:** Confirm academic research terms for downloaded datasets.
