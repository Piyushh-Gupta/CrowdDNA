# CrowdDNA M3.1 Annotation Pilot Readiness and Double-Blind Feasibility Report
**Target Dataset:** PETS 2009 — S2_L1 View 001 (`PETS09-S2L1`)  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Final Status Verdict:** **`BLOCKED — ANNOTATOR AVAILABILITY`**  
*(Subsystem Status: Technical Workflow & Presentation Interface Verified; Empirical Agreement Analysis Pending Human Rater Submissions)*

---

## 1. Executive Summary

This report establishes the operational readiness, visual presentation integrity, temporal context sufficiency, and double-blind protocol configuration for the CrowdDNA M3.1 real-world crowd flow annotation feasibility pilot.

The pilot uses genuine research footage from **PETS 2009 S2_L1 View 001** (795 frames, 7.0 FPS, $768 \times 576$ resolution). The annotation ingestion and extraction pipeline (`WindowExtractor`, `AnnotatorAssignmentManager`, `WorkflowExportValidator`) has been verified against physical frames on disk. A standardized batch of **30 non-overlapping 10-frame temporal windows** ($1.43\text{ s}$ duration, spanning frames 0 through 299 / 42.71 seconds) has been prepared and assigned under double-blind isolation to two independent rater profiles (`RATER_01` and `RATER_02`).

In accordance with strict scientific safeguards, **no synthetic or simulated human annotations were fabricated**. Consequently, inter-rater statistical metrics (Cohen's kappa, Fleiss' kappa, confusion matrix) are formally documented as **pending human annotator submission**. The pilot infrastructure is fully configured to ingest human submissions and compute agreement metrics as soon as human raters complete the batch.

---

## 2. Git Safety & Worktree Baseline

Prior to and following pilot preparation, repository state and worktree integrity were strictly verified:

- **Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3` (isolated M3 worktree; original CrowdDNA and M2 worktrees untouched).
- **Branch:** `feat/m3-real-world-intelligence`
- **HEAD Commit:** `a55794114746f1366b456281db47735815a5368e` (unmodified).
- **Tracked Modifications:** All 24 modified tracked files from PR #107 preserved intact.
- **Data Isolation:** All raw media, calibration XML, and annotation batch manifests reside under `data/`, which is ignored by `.gitignore` (line 42: `data/`), ensuring zero repository pollution.
- **Operations Guard:** Zero commits, zero pushes, zero PRs, zero merges, zero rebases, and zero branch switches.

---

## 3. Annotation Presentation & Real-Frame Display Verification

### 3.1 Frame Sequence Access & Display Ordering
The presentation subsystem accesses genuine JPEG frames staged in `data/raw/pets2009/S2_L1_View_001`:

- **Chronological Verification:** All 300 frames corresponding to the 30 pilot windows (`000001.jpg` through `000300.jpg`) were verified on disk.
- **Natural Numerical Ordering:** File stems were verified to sort monotonically without zero-padding corruption or string sorting errors (`000001.jpg` < `000002.jpg` < ... < `000300.jpg`).
- **Image Integrity:** Every frame was decoded using OpenCV (`cv2.imread`). All 300 frames exhibit identical dimensions ($768 \times 576$), 3-channel BGR format, and `uint8` pixel values in $[0, 255]$ with zero corrupted headers or truncated image buffers.
- **Zero Missing Frames:** $000001\text{ to }000300$ are 100% contiguous with step $\Delta f = 1$.

### 3.2 Window Identifiers and Timestamp Alignment
The 30 pilot windows were generated using `PETS2009Adapter.extract_temporal_windows()`:
- **Identifier Pattern:** `{sequence_id}_F{start:06d}_F{end:06d}_W{idx:04d}`
- **First Window:** `PETS09-S2L1_F000000_F000009_W0000` (Frames 0–9; $t = 0.00\text{ s}$ to $1.29\text{ s}$, duration $1.43\text{ s}$)
- **Middle Window:** `PETS09-S2L1_F000140_F000149_W0014` (Frames 140–149; $t = 20.00\text{ s}$ to $21.29\text{ s}$, duration $1.43\text{ s}$)
- **Last Window:** `PETS09-S2L1_F000290_F000299_W0029` (Frames 290–299; $t = 41.43\text{ s}$ to $42.71\text{ s}$, duration $1.43\text{ s}$)

---

## 4. Temporal Context Sufficiency Assessment

### 4.1 Biomechanical Analysis of the 10-Frame Window
The current M3.1 contract specifies 10 consecutive frames per window at native frame rate (7.0 FPS), yielding an observation window of:
$$\Delta t = \frac{10}{7.0} \approx 1.4286\text{ seconds}$$

A rigorous biomechanical evaluation reveals critical limitations:
1. **Human Gait Cycle:** In standard pedestrian biomechanics (Winter 1991, Perry 1992), an unconstrained adult gait cycle (stride: heel strike to subsequent ipsilateral heel strike) spans **1.0 to 1.2 seconds** ($\approx 100\text{--}120\text{ steps/min}$).
2. **Cycle Coverage:** At 7.0 FPS, 1.43 seconds captures only **1.2 to 1.4 strides** ($\approx 2\text{ to }3\text{ footfalls}$).
3. **Behavioral Ambiguity:** In low-frame-rate surveillance, 1.43s is insufficient to distinguish:
   - A deliberate pause or navigation hesitation from an involuntary collision-avoidance maneuver.
   - An overtaking maneuver from turbulent lane-crossing.
   - Stagnant queuing from momentary standing still (e.g., tying a shoe or waiting for a companion).
4. **Macroscopic Flow Phenomena:** Macroscopic crowd behaviors (platooning, bottleneck wedge formation, shockwave dissipation) evolve over timescales of **3.0 to 10.0 seconds** (Fruin 1971, Helbing et al. 2007).

### 4.2 Recommendation on Window Duration
- **Feasibility Pilot Contract:** Retain the standardized 10-frame window ($1.43\text{ s}$) for this initial feasibility pilot to maintain baseline schema and unit test compatibility.
- **Production Annotation Recommendation:** For full-scale annotation campaigns (Phase M3.2), the observation horizon should be expanded to **21–35 frames (3.0 to 5.0 seconds at 7 FPS)**, with optional 10-frame sub-window extraction for downstream model inference.
- **Contract Stability:** No existing schemas were modified silently; schema changes are documented as formal engineering recommendations.

---

## 5. Double-Blind Annotation Protocol & Taxonomy Review

### 5.1 Protocol Requirements
The pilot protocol implements strict scientific quality standards:
1. **Independent Raters:** Two certified rater profiles (`RATER_01` and `RATER_02`).
2. **Identical Window Batch:** Both raters are assigned the identical 30-window batch generated from frames 0–299.
3. **Double-Blind Isolation:** `AnnotatorAssignmentManager` maintains strict rater partitioning. Neither rater can inspect, query, or infer peer annotations prior to formal submission.
4. **Revision Tracking:** Resubmissions increment an internal integer revision counter (`revision >= 1`), preserving audit trails without overwriting original data.
5. **Permitted Uncertainty:** Raters are explicitly instructed that uncertain windows must not be forced into arbitrary classes. The rubric provides:
   - `assigned_class = PilotFlowClass.UNCLASSIFIABLE` (Class 4).
   - Numerical confidence score: `confidence` $\in [0.0, 1.0]$.
   - Ambiguity flag: `is_ambiguous = True`.
   - Qualitative notes: free-text `notes` field for visual commentary.
6. **Zero Fabrication Policy:** Under no circumstances are automated scripts or synthetic algorithms permitted to simulate human rater decisions.

### 5.2 Critical Taxonomy Review against PETS09-S2L1
The operational pilot taxonomy consists of 5 classes:
- **Class 0 (`FREE_FLOW`):** Unconstrained walking, personal space $> 2.0\text{ m}$ ($> 2$ arm lengths).
- **Class 1 (`IMPEDED_FLOW`):** Platooning, lane-locking, passing requires steering around others ($1.0\text{--}2.0\text{ m}$).
- **Class 2 (`DENSE_CONSTRAINED_FLOW`):** Shuffle gait, involuntary pace matching, close packing ($< 1.0\text{ m}$).
- **Class 3 (`STAGNANT_QUEUE_BOTTLENECK`):** Forward movement arrested, stationary waiting lines ($v \approx 0$).
- **Class 4 (`UNCLASSIFIABLE`):** Severe occlusion, camera glare, or insufficient visual evidence.

#### Sequence-Specific Empirical Limitation
- **Sequence Reality:** `PETS 2009 S2_L1` represents a **low-density crowd monitoring scenario** on an outdoor university concourse. Bounding box tracking analysis reveals between **3 and 10 pedestrians** visible across a large area ($\approx 400\text{--}1000\text{ m}^2$).
- **Class Imbalance:** In S2_L1, pedestrians are walking freely. True physical occurrences of `DENSE_CONSTRAINED_FLOW` (Class 2) and `STAGNANT_QUEUE_BOTTLENECK` (Class 3) **do not physically occur** in this sequence.
- **Scientific Implication:** S2_L1 can validate the distinction between `FREE_FLOW` (Class 0) and brief proximity / passing (`IMPEDED_FLOW`, Class 1), but **cannot validate the full 4-class taxonomy**. Validating Classes 2 and 3 requires higher-density sequences (e.g. PETS 2009 S2_L2, S2_L3, or MOT20-02).

---

## 6. Annotator Assignment Batch Manifest

The formal assignment manifest has been serialized to `data/annotations/pilot_assignment_manifest.json` (10,207 bytes) with complete cryptographic provenance:

- **Campaign ID:** `M3_1_PILOT_PETS09_S2L1`
- **Assigned Raters:** `["RATER_01", "RATER_02"]`
- **Windows per Rater:** 30 windows (100% overlap for inter-rater agreement computation)
- **Schedule Summary:**

| Window Index | Window Identifier | Frame Range | File Range | Time Span |
|:---:|:---|:---:|:---:|:---:|
| 00 | `PETS09-S2L1_F000000_F000009_W0000` | 0 – 9 | `000001.jpg` – `000010.jpg` | 0.00s – 1.29s |
| 01 | `PETS09-S2L1_F000010_F000019_W0001` | 10 – 19 | `000011.jpg` – `000020.jpg` | 1.43s – 2.71s |
| 02 | `PETS09-S2L1_F000020_F000029_W0002` | 20 – 29 | `000021.jpg` – `000030.jpg` | 2.86s – 4.14s |
| ... | ... | ... | ... | ... |
| 14 | `PETS09-S2L1_F000140_F000149_W0014` | 140 – 149 | `000141.jpg` – `000150.jpg` | 20.00s – 21.29s |
| ... | ... | ... | ... | ... |
| 28 | `PETS09-S2L1_F000280_F000289_W0028` | 280 – 289 | `000281.jpg` – `000290.jpg` | 40.00s – 41.29s |
| 29 | `PETS09-S2L1_F000290_F000299_W0029` | 290 – 299 | `000291.jpg` – `000300.jpg` | 41.43s – 42.71s |

---

## 7. Agreement Analysis Status

In strict adherence to the master execution rules:
> *"Do not invent annotator data or agreement metrics. If actual annotators are unavailable, prepare the workflow and report that agreement testing is pending."*

### 7.1 Current Status
- **Genuine Human Annotations:** 0 submitted.
- **Cohen's Kappa ($\kappa$):** **PENDING HUMAN ANNOTATION** (Not calculable without genuine rater submissions).
- **Confusion Matrix:** **PENDING HUMAN ANNOTATION** (Not generable without genuine rater submissions).
- **Class-Wise Agreement / Disagreement Counts:** **PENDING HUMAN ANNOTATION**.

### 7.2 Agreement Engine Verification
While empirical metrics await human execution, the statistical agreement calculation engine (`crowdflow_dna/annotation/agreement.py`) has been fully verified via unit testing:
- Cohen's kappa calculation (pairwise): verified on synthetic chance, perfect, and split distributions.
- Fleiss' kappa calculation (multi-rater): verified for $m \ge 3$ raters.
- Percentage agreement: verified.
- Borderline consensus detection: verified with configurable consensus threshold ($\ge 0.60$).
- All 28 annotation workflow and agreement tests pass with zero errors in 0.22s.

---

## 8. Scientific Safeguards & Compliance

1. **Tracking Annotations $\ne$ Congestion Ground Truth:**  
   MOT15 ground-truth tracking data (`gt.txt`) provides 2D person bounding boxes for detection and tracking benchmarks. It does **not** provide macroscopic crowd density, Level of Service (LOS), or flow breakdown labels.
2. **Zero Synthetic Annotations:**  
   No heuristic script, LLM prompt, or automated rule was used to fabricate human rater labels.
3. **Zero Model Training:**  
   No machine learning models were trained or fine-tuned during this task.
4. **Risk Prediction Claims Withheld:**  
   No claim of validated real-world crowd risk prediction is made. Scientific validation requires empirical inter-rater consensus on genuine ground-truth data.
5. **Physical Calibration Separation:**  
   Parsing the Tsai calibration XML (`View_001.xml`) provides sensor intrinsics ($f = 5.55\text{ mm}$, optical center) and camera extrinsics. However, physical ground homography accuracy is separate from XML parsing and requires physical ground control point (GCP) validation.
6. **Licensing & Attribution:**  
   All PETS 2009 and MOT15 benchmark assets are used under non-commercial academic research terms with mandatory attribution to Ferryman & Shah (2009) and Leal-Taixé et al. (2015).

---

## 9. Final Verdict & Next Steps

```
========================================================================
FINAL VERDICT: BLOCKED — ANNOTATOR AVAILABILITY
========================================================================
```

### Justification
- **Annotation Interface & Ingestion:** `READY` (Extraction, frame loading, presentation order, and schema validation fully operational).
- **Media Preparation:** `READY` (795 frames decoded, 30 pilot windows staged).
- **Agreement Engine:** `READY` (Cohen's kappa, Fleiss' kappa, and adjudication logic unit-tested).
- **Human Annotator Submissions:** `BLOCKED` (Genuine human raters have not yet submitted labels for the 30-window batch).

### Explicit Next-Step Action Plan
1. **Onboard Human Annotators:** Distribute `data/annotations/pilot_assignment_manifest.json` and the 300 sequential frames to two human annotators.
2. **Execute Independent Labeling:** Have both annotators independently review the 30 windows using the 5-class rubric without peer consultation.
3. **Ingest Submissions:** Ingest the completed JSON annotation records using `AnnotatorAssignmentManager.submit_annotation()`.
4. **Execute Statistical Agreement Analysis:** Compute Cohen's kappa, generate the empirical confusion matrix, and identify ambiguous class boundaries.
5. **Adjudicate Disagreements:** Convene an expert crowd dynamicist to adjudicate divergent windows using `PilotAdjudicationDecision`.
6. **Upgrade Window Horizon (M3.2):** Expand temporal window length from 10 frames ($1.43\text{ s}$) to 21–35 frames ($3.0\text{--}5.0\text{ s}$) for subsequent higher-density sequences (PETS09-S2L2 / MOT20-02).
