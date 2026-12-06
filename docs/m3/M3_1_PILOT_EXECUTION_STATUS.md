# CrowdDNA M3.1 — Human Annotation Pilot Execution Status Report

**Document:** `docs/m3/M3_1_PILOT_EXECUTION_STATUS.md`  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e` (Verified, read-only audit)  
**Execution Phase:** M3.1 Feasibility Pilot Hand-off → External Human Annotation

---

## 1. Verified Technical Readiness

A forensic read-only verification of the M3.1 development state was conducted. The underlying annotation and validation infrastructure is 100% technically ready, fail-closed, and operational.

### Verification Summary
- **Git Branch & HEAD:** Strictly aligned on `feat/m3-real-world-intelligence` at commit `a55794114746f1366b456281db47735815a5368e`.
- **Git Working Tree Safety:** 24 tracked modified/deleted files and untracked files from earlier milestone work are intact. Zero commits, zero pushes, and zero file deletions occurred.
- **Fail-Closed Validation Gating:**
  - Mandatory `--manifest` enforcement for completed submissions: **Verified** (omission fails immediately with exit code `1`).
  - Mandatory `--expected-rater` enforcement: **Verified** (omission, mismatch, or foreign rater fails immediately with exit code `1`).
  - Cross-rater window protection in partitioned assignments: **Verified**.
  - Blank template structural gating: **Verified** (passes with `--allow-blank`; fails completed submission acceptance without it).
- **Automated Test Results:**
  - Submission Validator Suite (`tests/test_submission_validator.py`): **19/19 PASSED** (0.16s).
  - Annotation Workflow Suite (`tests/test_annotation_workflow.py`): **9/9 PASSED**.
  - Annotation Agreement Suite (`tests/test_annotation_agreement.py`): **7/7 PASSED**.
  - Dataset Adapter Suite (`tests/datasets/test_dataset_adapters.py`): **12/12 PASSED**.
  - **Total Targeted Tests:** **47/47 PASSED** (0.24s).
- **Code Quality:** `ruff check scripts/ tests/` completed with **0 errors, 0 warnings**.

---

## 2. Exact Paths to Pilot Materials

All physical assets, manifests, templates, and scripts reside under the following canonical paths:

| Asset Name | Canonical Path | Status / Checksum |
|:---|:---|:---|
| **Assignment Manifest** | [data/annotations/pilot_assignment_manifest.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/data/annotations/pilot_assignment_manifest.json) | 30 non-overlapping windows (F0–F299), native 7.0 FPS |
| **RATER_01 Template** | [data/annotations/submission_template_RATER_01.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/data/annotations/submission_template_RATER_01.json) | 30 assigned windows, 100% unpopulated |
| **RATER_02 Template** | [data/annotations/submission_template_RATER_02.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/data/annotations/submission_template_RATER_02.json) | 30 assigned windows, 100% unpopulated |
| **Raw Video Frames** | `data/raw/pets2009/S2_L1_View_001/` | 795 JPEGs (`000001.jpg`–`000795.jpg`); 1–300 for pilot |
| **Camera Calibration** | `data/raw/pets2009/calibration/View_001.xml` | Authentic Tsai 11-parameter XML calibration |
| **Submission Validator** | [scripts/validate_annotation_submission.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/scripts/validate_annotation_submission.py) | Fail-closed CLI validator |
| **Operational Handoff Guide** | [docs/m3/M3_1_HUMAN_ANNOTATION_HANDOFF.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_HUMAN_ANNOTATION_HANDOFF.md) | Official annotator rubric and protocol |
| **RATER_01 Staging Target** | `data/annotations/raters/rater_01/submission_RATER_01.json` | Awaiting completed human submission |
| **RATER_02 Staging Target** | `data/annotations/raters/rater_02/submission_RATER_02.json` | Awaiting completed human submission |

---

## 3. Both Administrator Validation Commands

Before ingesting any completed submission into the consensus or inter-rater agreement pipeline, the project administrator must independently execute the following fail-closed validation commands:

### For RATER_01:
```powershell
python scripts/validate_annotation_submission.py `
    data/annotations/raters/rater_01/submission_RATER_01.json `
    --manifest data/annotations/pilot_assignment_manifest.json `
    --expected-rater RATER_01
```

### For RATER_02:
```powershell
python scripts/validate_annotation_submission.py `
    data/annotations/raters/rater_02/submission_RATER_02.json `
    --manifest data/annotations/pilot_assignment_manifest.json `
    --expected-rater RATER_02
```

### Command Behavior & Expected Exit Codes:
- **Exit Code 0 (Success):**
  - Confirms all 30 submitted window IDs match the exact assigned window IDs in the manifest.
  - Confirms top-level and record-level `rater_id` match the `--expected-rater` argument.
  - Confirms all `assigned_class` values are integers in range $0\text{--}4$.
  - Confirms all `confidence` values are valid floats in $[0.0, 1.0]$.
  - Confirms zero unpopulated records.
  - Outputs: `[SUCCESS] Submission file is 100% valid and ready for ingestion.`
- **Exit Code 1 (Failure - Fail-Closed):**
  - Omitted `--manifest` or missing manifest file.
  - Omitted `--expected-rater` or rater identity mismatch.
  - Any missing window ID (e.g. 29/30 records).
  - Any foreign or substituted window ID (e.g. 30 unique records, but 1 unassigned).
  - Any window ID assigned to another rater.
  - Any duplicate window ID.
  - Any out-of-range class or confidence value.
  - Any unpopulated fields.

---

## 4. External Actions Required from the Project Owner

The software system cannot ethically or scientifically substitute for human participation. The project owner must execute the following physical steps outside the codebase:

- [ ] **Step 1: Recruit Two Independent Human Observers**  
  Designate two individuals as `RATER_01` and `RATER_02` who have normal or corrected-to-normal vision and have read the rubric.
- [ ] **Step 2: Distribute Materials in Strict Isolation**  
  - Provide `RATER_01` with:
    - [docs/m3/M3_1_HUMAN_ANNOTATION_HANDOFF.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_HUMAN_ANNOTATION_HANDOFF.md)
    - `submission_template_RATER_01.json`
    - Frame directory: `data/raw/pets2009/S2_L1_View_001/` (frames `000001.jpg` to `000300.jpg`)
  - Provide `RATER_02` with:
    - [docs/m3/M3_1_HUMAN_ANNOTATION_HANDOFF.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_HUMAN_ANNOTATION_HANDOFF.md)
    - `submission_template_RATER_02.json`
    - Frame directory: `data/raw/pets2009/S2_L1_View_001/` (frames `000001.jpg` to `000300.jpg`)
- [ ] **Step 3: Enforce Double-Blind Physical Separation**  
  Ensure raters do not share workstations, draft files, notes, or verbal assessments during the labeling period.
- [ ] **Step 4: Receive Completed Submission Files**  
  Save the completed JSON files into their respective isolated directories:
  - `data/annotations/raters/rater_01/submission_RATER_01.json`
  - `data/annotations/raters/rater_02/submission_RATER_02.json`
- [ ] **Step 5: Run the Administrator Validation Commands**  
  Execute both validation commands (Section 3 above). Confirm both exit with code `0`.
- [ ] **Step 6: Notify the ML Engineering Lead**  
  Once both files pass validation, notify the engineering lead to run the inter-rater agreement and consensus pipeline.

---

## 5. Annotator Instructions & Behavioral Rubric

Annotators must classify each 10-frame window ($1.43\text{ s}$) based exclusively on **observable pedestrian behavior** (gait dynamics, passing freedom, heading adjustments, and speed synchronization). Annotators must **never attempt to estimate metric distances (meters) by eye**.

### 5.1 Permitted Annotation Taxonomy ($0\text{--}4$)

| Class Code | Class Name | Observable Behavioral Characteristics | Primary Visual Cues |
|:---:|:---|:---|:---|
| `0` | **FREE_FLOW** | Pedestrians walk at natural preferred velocity; unimpeded passing; open personal space; direct paths. | `free_walk`, `overtaking`, `unimpeded` |
| `1` | **IMPEDED_FLOW** | Pedestrians must steer or adjust heading to bypass others; platooning in pairs/trios; reduced passing freedom. | `steering_detour`, `platooning`, `minor_deceleration` |
| `2` | **DENSE_CONSTRAINED_FLOW** | Involuntary speed matching; shuffle gait; tight body grouping; passing is difficult or blocked. | `shuffle_gait`, `involuntary_pace_matching`, `compressed_spacing` |
| `3` | **STAGNANT_QUEUE_BOTTLENECK** | Forward progression arrested; static or near-zero velocity; standing queues waiting to clear a choke point. | `arrested_forward_motion`, `standing_line`, `bottleneck_hold` |
| `4` | **UNCLASSIFIABLE** | Severe visual occlusion, heavy camera glare, out-of-frame subjects, or ambiguous visual evidence. | `visual_occlusion`, `lens_glare`, `ambiguous_context` |

### 5.2 Strict Exclusion of Class 6
> [!WARNING]
> **Class 6 (Dangerous Physical Compression / Crowd Crush Hazard) is strictly prohibited from visual surveillance annotation.**
> Physical compressive forces ($>1000\text{ N/m}$), compressive asphyxiation, and crowd shockwaves cannot be reliably diagnosed from surveillance video alone without synchronized medical or incident records. Class 6 has been intentionally removed from the surveillance annotation taxonomy.

### 5.3 Recording Confidence and Ambiguity
- `confidence`: Record subjective certainty as a float in $[0.0, 1.0]$:
  - `0.80 - 1.00`: Clear, unambiguous behavior observed across the entire window.
  - `0.50 - 0.79`: Subtle or mixed behaviors (e.g., transition between free walking and minor steering).
  - `< 0.50`: Significant uncertainty (must also set `is_ambiguous: true`).
- `is_ambiguous`: Boolean flag (`true` / `false`). Mark `true` whenever a window exhibits characteristics of multiple classes simultaneously.
- `behavioral_cues`: List of visual cue strings (e.g. `["free_walk", "overtaking"]`).
- `notes`: Optional qualitative remarks explaining rater rationale.

---

## 6. Data Privacy and Double-Blind Handling Precautions

To preserve the scientific integrity of the double-blind trial:

1. **In-Memory vs. Filesystem Security Distinction**:
   - The Python `AnnotatorAssignmentManager` enforces **in-memory rater isolation**: it stores annotations in memory segregated by `(window_id, rater_id)`.
   - In-memory isolation **does not prevent filesystem inspection**. If both annotators have access to the same local repository directory, one annotator could view the other's draft JSON file.
2. **Operational Separation Protocol**:
   - The project administrator must distribute files via separate channels (e.g., separate email/chat handoffs, separate user directories, or separate workstations).
   - Annotators must work in isolated directories and must not commit drafts to Git.
   - Submissions must be deposited into distinct subfolders:
     - `data/annotations/raters/rater_01/`
     - `data/annotations/raters/rater_02/`
3. **Double-Blind Integrity Rule**:
   - Annotators must remain unaware of each other's ratings until both files have been validated and the formal blind period is concluded.
   - Any discussion or comparison of specific window IDs prior to submission invalidates the trial.

---

## 7. Scientific Limitations of PETS09-S2L1

All downstream analyses and documentation must explicitly state the following limitations:

1. **Low-Density Bias (Sparse Concourse)**:
   - PETS 2009 S2_L1 View 001 is an outdoor university campus sequence with low pedestrian density ($\approx 3\text{--}10$ pedestrians at any moment).
   - Walking is predominantly unconstrained. **This sequence provides virtually no natural occurrences of dense constrained flow (Class 2) or stagnant queue bottlenecks (Class 3).**
   - High agreement on Class 0 in S2_L1 does **not** demonstrate model or rubric accuracy in crowded urban, festival, or transit bottleneck environments.
2. **Short Window Duration ($1.43\text{ s}$)**:
   - At 7.0 FPS, a 10-frame window spans only $1.4286\text{ seconds}$, corresponding to roughly $1.2\text{--}1.4$ human walking strides ($2\text{--}3$ footfalls).
   - Differentiating natural hesitation or momentary conversational pauses from crowd-induced decelerations is challenging in under 1.5 seconds.
   - **Phase M3.2 Proposal:** A follow-up experiment using 21–35 frames ($3.0\text{--}5.0\text{ seconds}$) is proposed for Phase M3.2 to allow observation of multi-stride pedestrian interactions and platooning stability.
3. **Small Sample Size ($N = 30$)**:
   - 30 temporal windows ($42.86\text{ seconds}$ total) constitutes a **feasibility pilot**, not a statistically representative training or evaluation benchmark.

---

## 8. Explicit Status of Human Annotations

> [!IMPORTANT]
> **Current Empirical Ground-Truth Status: PENDING EXTERNAL HUMAN ANNOTATION.**
> 
> - **Human Annotations Gathered to Date:** **0**
> - **Completed Submissions in Staging:** **0**
> - **Cohen's Kappa ($\kappa$):** **UNAVAILABLE** (cannot be computed prior to receiving genuine human labels).
> - **Confusion Matrices:** **UNAVAILABLE**.
> - **Empirical Consensus Ground Truth:** **DOES NOT EXIST**.
> 
> In accordance with CrowdDNA scientific principles, zero synthetic annotations, zero simulated raters, and zero automated model predictions have been or will be substituted for human judgment.

---

## 9. Criteria for Closing Phase M3.1

Phase M3.1 will be declared complete and ready for transition to Phase M3.2 when and only when the following criteria are satisfied:

1. [ ] **Dual Validated Submissions**: Both `RATER_01` and `RATER_02` completed submission files exist and pass the hardened validator with exit code `0` (`--manifest` and `--expected-rater` enforced).
2. [ ] **Inter-Annotator Agreement Computed**:
   - Percentage observed agreement ($P_o$) calculated.
   - Cohen's kappa ($\kappa$) calculated with standard error and 95% confidence interval.
   - Confusion matrix generated across Classes $0\text{--}4$.
3. [ ] **Documented Adjudication**:
   - All discrepant windows adjudicated through a documented consensus protocol.
   - Adjudication log preserved with specific behavioural reasons for each resolution.
4. [ ] **Factual Pilot Findings Report Published**:
   - `docs/m3/M3_1_PILOT_EXECUTION_REPORT.md` authored, reporting actual completion time, class distribution, ambiguous window frequency, and inter-rater agreement.
   - Clear identification of classes lacking support in PETS09-S2L1.
   - Recommendations for taxonomy refinement and the 3–5-second window extension in M3.2.
