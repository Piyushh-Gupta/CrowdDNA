# CrowdDNA M3.1 Human Annotation Pilot Handoff Guide
**Target Sequence:** PETS 2009 — S2_L1 View 001 (`PETS09-S2L1`)  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Document Status:** **OFFICIAL PILOT OPERATIONAL HANDOFF (HARDENED VALIDATION)**

---

## 1. Pilot Objective & Scope Boundaries

### 1.1 Objective
The purpose of this pilot is to evaluate **human annotation feasibility, rubric clarity, and preliminary inter-annotator agreement** on authentic video surveillance footage from the PETS 2009 benchmark. 

This is a controlled pre-pilot campaign involving **two independent human annotators** across a standardized batch of **30 non-overlapping temporal windows** (10 frames each, $1.43\text{ s}$ duration, spanning frames 0 to 299).

### 1.2 Non-Negotiable Scope Boundaries
- **Feasibility Testing, NOT Model Validation:** This pilot tests whether the annotation workflow, data schemas, and behavioral rubrics function consistently under human operation. It does **not** constitute validation of downstream crowd risk prediction models.
- **Sparse Crowd Reality:** PETS 2009 S2_L1 is an outdoor low-density sequence ($\approx 3\text{--}10$ pedestrians across a large campus concourse). It predominantly exhibits unconstrained walking. **This pilot cannot and does not validate high-density crowd regimes (Classes 2 and 3)**. Higher-density sequences (PETS 2009 S2_L2, S2_L3, or MOT20-02) will be required for congested flow validation in M3.2.
- **Zero Fabrication Policy:** All annotations must be produced by genuine human observers reviewing actual video frames. Automated scripts, LLMs, or mock ratings must never be substituted for human judgment.

---

## 2. Dataset & Temporal Window Inventory

### 2.1 Video Media Specifications
- **Sequence Identifier:** `PETS09-S2L1` (View 001)
- **Source Repository:** MOTChallenge 2D MOT 2015 (`MOT15.zip`), Technical University of Munich
- **Camera Resolution:** $768 \times 576$ pixels
- **Framerate:** 7.0 FPS (native capture rate; $1\text{ frame} \approx 0.1429\text{ s}$)
- **Staging Location:** `data/raw/pets2009/S2_L1_View_001/`
- **Total Sequence Length:** 795 frames (`000001.jpg` to `000795.jpg`; $113.57\text{ s}$)
- **Pilot Window Span:** Frames 1 through 300 (zero-indexed frames 0 to 299; $42.71\text{ s}$)

### 2.2 Standardized 30-Window Batch Schedule
Each window comprises **10 consecutive frames** ($1.43\text{ s}$ observation horizon) with zero temporal overlap ($\text{stride} = 10\text{ frames}$):

| Window ID | Frame Indices | Image Files | Timestamp Interval |
|:---|:---:|:---:|:---:|
| `PETS09-S2L1_F000000_F000009_W0000` | 0 – 9 | `000001.jpg` – `000010.jpg` | 0.00s – 1.29s |
| `PETS09-S2L1_F000010_F000019_W0001` | 10 – 19 | `000011.jpg` – `000020.jpg` | 1.43s – 2.71s |
| `PETS09-S2L1_F000020_F000029_W0002` | 20 – 29 | `000021.jpg` – `000030.jpg` | 2.86s – 4.14s |
| `PETS09-S2L1_F000030_F000039_W0003` | 30 – 39 | `000031.jpg` – `000040.jpg` | 4.29s – 5.57s |
| `PETS09-S2L1_F000040_F000049_W0004` | 40 – 49 | `000041.jpg` – `000050.jpg` | 5.71s – 7.00s |
| `PETS09-S2L1_F000050_F000059_W0005` | 50 – 59 | `000051.jpg` – `000060.jpg` | 7.14s – 8.43s |
| `PETS09-S2L1_F000060_F000069_W0006` | 60 – 69 | `000061.jpg` – `000070.jpg` | 8.57s – 9.86s |
| `PETS09-S2L1_F000070_F000079_W0007` | 70 – 79 | `000071.jpg` – `000080.jpg` | 10.00s – 11.29s |
| `PETS09-S2L1_F000080_F000089_W0008` | 80 – 89 | `000081.jpg` – `000090.jpg` | 11.43s – 12.71s |
| `PETS09-S2L1_F000090_F000099_W0009` | 90 – 99 | `000091.jpg` – `000100.jpg` | 12.86s – 14.14s |
| `PETS09-S2L1_F000100_F000109_W0010` | 100 – 109 | `000101.jpg` – `000110.jpg` | 14.29s – 15.57s |
| `PETS09-S2L1_F000110_F000119_W0011` | 110 – 119 | `000111.jpg` – `000120.jpg` | 15.71s – 17.00s |
| `PETS09-S2L1_F000120_F000129_W0012` | 120 – 129 | `000121.jpg` – `000130.jpg` | 17.14s – 18.43s |
| `PETS09-S2L1_F000130_F000139_W0013` | 130 – 139 | `000131.jpg` – `000140.jpg` | 18.57s – 19.86s |
| `PETS09-S2L1_F000140_F000149_W0014` | 140 – 149 | `000141.jpg` – `000150.jpg` | 20.00s – 21.29s |
| `PETS09-S2L1_F000150_F000159_W0015` | 150 – 159 | `000151.jpg` – `000160.jpg` | 21.43s – 22.71s |
| `PETS09-S2L1_F000160_F000169_W0016` | 160 – 169 | `000161.jpg` – `000170.jpg` | 22.86s – 24.14s |
| `PETS09-S2L1_F000170_F000179_W0017` | 170 – 179 | `000171.jpg` – `000180.jpg` | 24.29s – 25.57s |
| `PETS09-S2L1_F000180_F000189_W0018` | 180 – 189 | `000181.jpg` – `000190.jpg` | 25.71s – 27.00s |
| `PETS09-S2L1_F000190_F000199_W0019` | 190 – 199 | `000191.jpg` – `000200.jpg` | 27.14s – 28.43s |
| `PETS09-S2L1_F000200_F000209_W0020` | 200 – 209 | `000201.jpg` – `000210.jpg` | 28.57s – 29.86s |
| `PETS09-S2L1_F000210_F000219_W0021` | 210 – 219 | `000211.jpg` – `000220.jpg` | 30.00s – 31.29s |
| `PETS09-S2L1_F000220_F000229_W0022` | 220 – 229 | `000221.jpg` – `000230.jpg` | 31.43s – 32.71s |
| `PETS09-S2L1_F000230_F000239_W0023` | 230 – 239 | `000231.jpg` – `000240.jpg` | 32.86s – 34.14s |
| `PETS09-S2L1_F000240_F000249_W0024` | 240 – 249 | `000241.jpg` – `000250.jpg` | 34.29s – 35.57s |
| `PETS09-S2L1_F000250_F000259_W0025` | 250 – 259 | `000251.jpg` – `000260.jpg` | 35.71s – 37.00s |
| `PETS09-S2L1_F000260_F000269_W0026` | 260 – 269 | `000261.jpg` – `000270.jpg` | 37.14s – 38.43s |
| `PETS09-S2L1_F000270_F000279_W0027` | 270 – 279 | `000271.jpg` – `000280.jpg` | 38.57s – 39.86s |
| `PETS09-S2L1_F000280_F000289_W0028` | 280 – 289 | `000281.jpg` – `000290.jpg` | 40.00s – 41.29s |
| `PETS09-S2L1_F000290_F000299_W0029` | 290 – 299 | `000291.jpg` – `000300.jpg` | 41.43s – 42.71s |

---

## 3. Critical Temporal Context Assessment & Proposed Experiment

### 3.1 Limitation of the 10-Frame Window ($1.43\text{ s}$)
The current pilot contract enforces 10 frames per window at 7.0 FPS:
$$\Delta t = \frac{10}{7.0} \approx 1.4286\text{ seconds}$$

Human gait biomechanics dictates:
- An unconstrained adult walking cycle (heel strike to ipsilateral heel strike) spans **1.0 to 1.2 seconds**.
- At 7.0 FPS, 1.43 seconds captures only **1.2 to 1.4 strides** ($\approx 2\text{ to }3\text{ individual footfalls}$).
- Consequently, 10 frames provides very limited temporal context. Distinguishing intentional pauses or conversational grouping from crowd-induced decelerations is challenging in under 1.5 seconds.
- **Contract Preservation:** The existing 30 10-frame pilot windows are **preserved exactly as scheduled** to maintain contract and test stability.

### 3.2 Proposed 3–5-Second Window Experiment (Phase M3.2)
To resolve the temporal context bottleneck scientifically, a separate experiment is formally proposed for Phase M3.2:
- **Observation Horizon:** 21 to 35 frames ($3.0\text{--}5.0\text{ seconds}$ at 7.0 FPS).
- **Stride:** 21 to 35 frames (non-overlapping).
- **Scientific Rationale:** Macroscopic crowd dynamics (platooning stability, shockwave propagation, bottleneck queue emergence) evolve across **3.0 to 10.0 seconds** (Fruin 1971, Helbing et al. 2007). Expanding the human observation clip to 3.0–5.0 seconds allows human annotators to observe full gait cycles and multi-pedestrian interactions reliably, while sub-windowing into 10-frame strides can still be executed downstream for high-frequency model inference.

---

## 4. Double-Blind Protocol: In-Memory vs. Operational / Filesystem Isolation

### 4.1 In-Memory Isolation vs. Operational Access Control
> [!IMPORTANT]
> **Architectural Distinction:**
> The Python class `AnnotatorAssignmentManager` provides **in-memory rater isolation**: it stores annotations in segregated dictionaries keyed by `(window_id, rater_id)` and prevents one rater's session from querying peer submissions.
> 
> However, **in-memory isolation is NOT equivalent to filesystem security or operational access control**. If both annotators work on the same workstation or have read access to the same shared directory (`data/annotations/`), an annotator could inspect the other's JSON submission file.

### 4.2 Required Operational & Filesystem Isolation Procedure
To ensure genuine double-blind integrity, the project owner must enforce physical and filesystem separation:
1. **Segregated Directory Paths:**
   - Annotator 1 file path: `data/annotations/raters/rater_01/submission_template_RATER_01.json`
   - Annotator 2 file path: `data/annotations/raters/rater_02/submission_template_RATER_02.json`
2. **Access Control:** Each annotator must only receive their assigned file and the raw video frames. Neither annotator may have read or write access to the peer's directory.
3. **Independent Delivery:** Submissions must be delivered independently to the Project Administrator (e.g. via separate secure uploads or personal direct transfer).
4. **Post-Review Ingestion:** The Project Administrator ingests both completed files into the repository only after both raters have formally signed off and concluded their blind review.

---

## 5. Revised Annotation Protocol & Rubric

### 5.1 Primary Basis: Observable Pedestrian Behaviour (Not Metric Guessing)
> [!NOTE]
> **Protocol Correction on Metric Distances:**
> In elevated surveillance footage, **perspective foreshortening** distorts visual distances severely: 10 pixels in the foreground may equal 0.2 meters, whereas 10 pixels in the background equals 3.0 meters.
> 
> Therefore, **annotators must NOT estimate metric distances (meters) by eye**.
> - **Primary Classification Basis:** Observable pedestrian interaction, gait kinematics, trajectory adjustments, and collision avoidance maneuvers.
> - **Metric Spacing Values ($>2\text{m}, 1\text{--}2\text{m}, <1\text{m}$):** Retained strictly as supplementary theoretical reference values when calibrated DLT / homography overlays are computationally rendered. Human visual annotators must classify based purely on behavioural indicators.

### 5.2 The 5 Operational Flow Classes
Annotators must assign exactly one primary class integer (`0`, `1`, `2`, `3`, or `4`) to each window:

```
+-------+-----------------------------+-----------------------------------------------------------+
| Class | Name                        | Observable Visual Behavioral Indicators (Primary Basis)   |
+-------+-----------------------------+-----------------------------------------------------------+
|   0   | FREE_FLOW                   | Free walking gait; uninhibited stride; open buffer space; |
|       |                             | unimpeded passing; independent trajectory choices.        |
+-------+-----------------------------+-----------------------------------------------------------+
|   1   | IMPEDED_FLOW                | Platooning; lane formation; passing requires steering or  |
|       |                             | pace deceleration; walking path constrained by others.    |
+-------+-----------------------------+-----------------------------------------------------------+
|   2   | DENSE_CONSTRAINED_FLOW      | Involuntary pace matching; shuffling gait; physical space |
|       |                             | restricted; unable to pass or change direction freely.    |
+-------+-----------------------------+-----------------------------------------------------------+
|   3   | STAGNANT_QUEUE_BOTTLENECK   | Forward movement arrested; stationary waiting lines or    |
|       |                             | compression wedge; near-zero forward egress velocity.     |
+-------+-----------------------------+-----------------------------------------------------------+
|   4   | UNCLASSIFIABLE              | Severe occlusion, camera glare, or visual ambiguity where |
|       |                             | available evidence does not permit confident classification|
+-------+-----------------------------+-----------------------------------------------------------+
```

### 5.3 When to Use UNCLASSIFIABLE (Class 4)
Assign `UNCLASSIFIABLE` (Class 4) whenever:
- The camera view is obstructed or blurred during the window.
- Pedestrians are heavily clipped by the image boundary.
- The visual motion is ambiguous (e.g. someone standing still by personal choice vs. arrested flow).
- *Do not guess.* A recorded `UNCLASSIFIABLE` label preserves scientific integrity.

### 5.4 Recording Confidence, Ambiguity, and Notes
For every window, annotators must record:
1. `confidence` (float between `0.0` and `1.0`):
   - `1.0`: Absolute certainty based on clear visual cues.
   - `0.8`: High certainty; minor ambiguity in distant background.
   - `0.5`: Moderate certainty; borderline case.
   - `<0.5`: Highly uncertain (consider flagging `is_ambiguous = true` or `UNCLASSIFIABLE`).
2. `is_ambiguous` (boolean: `true` or `false`):
   - Set to `true` whenever the window sits on the boundary between two classes.
3. `behavioral_cues` (list of strings):
   - Add concise behavioral tags, e.g.: `["unconstrained_walk"]`, `["passing_maneuver"]`, `["lane_locking"]`, `["standing_still"]`.
4. `notes` (string or `null`):
   - Optional qualitative commentary explaining subtle cues or reasons for ambiguity.

### 5.5 Prohibition of Class 6 (Dangerous Compression)
> [!WARNING]
> **Class 6 (Dangerous Physical Compression / Crush Hazard) is strictly prohibited from surveillance video annotation.**
> High physical crowd pressure, compressive asphyxiation risk, and shockwave forces cannot be reliably diagnosed from ordinary surveillance cameras without synchronous external medical or civil protection incident records. Class 6 has been intentionally removed from the surveillance annotation rubric.

---

## 6. Submission Validation Tool & Hardened Assignment Matching

### 6.1 Fail-Closed Assignment Conformance & Verification Policy
> [!IMPORTANT]
> **Fail-Closed Verification Policy Enforced:**
> Completed submissions represent formal ground-truth candidate datasets. Completed submissions **cannot pass validation without exact assignment-manifest verification and explicit expected-rater identity matching**.
> 1. `--manifest` is strictly mandatory for completed submissions (`allow_blank=False`). Schema-only validation is rejected.
> 2. `--expected-rater` is strictly mandatory for completed submissions. Missing rater identity, unregistered raters, or identity mismatches are rejected immediately.
> 3. Merely submitting 30 records is **insufficient**. The validator verifies that the submitted window IDs match the **exact set of window IDs assigned to that specific rater in the manifest**.
> 4. If even a single window ID is missing, substituted, duplicated, unassigned, or belongs to another rater, the submission is strictly rejected.
> 5. Blank templates remain structurally valid **only** with `--allow-blank` and cannot enter completed-submission acceptance.

The validator script [scripts/validate_annotation_submission.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/scripts/validate_annotation_submission.py) verifies:
1. **Mandatory Manifest & Fail-Closed Gating:** Rejects completed submissions missing `--manifest` (`manifest_required`).
2. **Mandatory Expected Rater Gating:** Rejects completed submissions missing `--expected-rater` (`expected_rater_required`).
3. **Manifest File Integrity:** Fails safely if the manifest path is missing, malformed, or invalid JSON.
4. **Rater Registration & Ownership Match:** Verifies that both `expected-rater` and `rater_id` are registered in manifest `assigned_raters` or `assignments`.
5. **Exact Window ID Set Equality:** Compares $\text{Set}(\text{submitted}) == \text{Set}(\text{assigned})$. Rejects missing, extra, or substituted IDs.
6. **Cross-Rater Assignment Protection:** Rejects any submission containing windows assigned to another rater in partitioned assignments.
7. **Duplicate Window Detection:** Rejects duplicate occurrences of any window ID.
8. **Provenance Alignment:** Verifies that `campaign_id`, `dataset`, and `sequence_id` match manifest metadata.
9. **Schema Validity:** Validates enum bounds ($0\text{--}4$) and confidence bounds ($[0.0, 1.0]$).
10. **Completed Submission vs Template State:** Blank templates fail completed submission acceptance unless verified with `--allow-blank`.

### 6.2 Exact Validation Commands

#### A. Formal Administrator Submission Verification

The project administrator must independently validate each rater's completed submission file using the respective commands below:

**For RATER_01:**
```powershell
python scripts/validate_annotation_submission.py `
    data/annotations/raters/rater_01/submission_RATER_01.json `
    --manifest data/annotations/pilot_assignment_manifest.json `
    --expected-rater RATER_01
```

**For RATER_02:**
```powershell
python scripts/validate_annotation_submission.py `
    data/annotations/raters/rater_02/submission_RATER_02.json `
    --manifest data/annotations/pilot_assignment_manifest.json `
    --expected-rater RATER_02
```

- **Arguments Enforced:**
  - `file`: Path to the rater's completed JSON submission.
  - `--manifest`: Mandatory path to `data/annotations/pilot_assignment_manifest.json`.
  - `--expected-rater`: Mandatory rater identifier (`RATER_01` or `RATER_02`).
- **Expected Success Behaviour (Exit Code 0):**
  - All 30 window IDs match the exact assigned window IDs in the manifest for that rater.
  - All classes are valid ($0\text{--}4$) and all confidences are in $[0.0, 1.0]$.
  - Rater identity matches top-level and item-level records.
  - Diagnostic output prints class distribution and declares:  
    `[SUCCESS] Submission file is 100% valid and ready for ingestion.`
- **Expected Failure Behaviour (Exit Code 1):**
  - If `--manifest` is omitted:  
    `[FAIL] Completed submissions require an assignment manifest (--manifest). Schema-only validation is prohibited.`
  - If `--expected-rater` is omitted:  
    `[FAIL] Completed submissions require an explicit expected rater identity (--expected-rater).`
  - If 30 unique records are submitted, but 1 window is foreign (e.g. substituted), the validator reports:  
    `[FAIL] Missing 1 assigned window ID(s) from manifest: ['...']`  
    `[FAIL] Found 1 unassigned or foreign window ID(s) not in manifest: ['...']`
  - If rater ID does not match expected rater or manifest assignment, validator reports:  
    `[FAIL] Mismatched rater ownership: expected '...', found '...'` or `Rater is not in manifest assigned_raters`.
  - If a submission contains windows assigned to another rater:  
    `[FAIL] Window ...: Window is assigned to another rater ('...') in manifest assignments.`
  - Exits with code `1`.

#### B. Blank Template Structure Verification
To verify the structural integrity of a blank template before sending to annotators:
```powershell
python scripts/validate_annotation_submission.py `
    data/annotations/submission_template_RATER_01.json `
    --manifest data/annotations/pilot_assignment_manifest.json `
    --allow-blank
```
- **Expected Behaviour with `--allow-blank` (Exit Code 0):** Confirms that the blank template contains the exact 30 assigned window IDs from the manifest while permitting unpopulated `assigned_class: null` and `confidence: null`.
- **Without `--allow-blank` (Exit Code 1):** Unpopulated template strictly fails with `Unpopulated blank template detected. Completed submissions require all windows to be labeled.`, preventing accidental empty submissions into consensus ingestion.

### 6.3 Test Evidence ([tests/test_submission_validator.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_submission_validator.py))
All 19 fail-closed validator unit tests pass in 0.16s:
1. `test_completed_submission_without_manifest_fails`: PASSED *(Completed submission without `--manifest` strictly fails)*
2. `test_completed_submission_without_expected_rater_fails`: PASSED *(Completed submission without `--expected-rater` strictly fails)*
3. `test_valid_rater_01_submission_passes`: PASSED *(Valid RATER_01 submission passes with manifest & expected rater)*
4. `test_valid_rater_02_submission_passes`: PASSED *(Valid RATER_02 submission passes with manifest & expected rater)*
5. `test_rater_01_submission_validated_as_rater_02_fails`: PASSED *(Mismatched rater identity strictly fails)*
6. `test_both_raters_must_match_exact_assigned_window_sets`: PASSED *(Both raters match exact assigned windows; cross-rater submissions rejected)*
7. `test_blank_templates_structurally_valid_only_with_allow_blank`: PASSED *(Blank template structurally valid only with `--allow-blank`)*
8. `test_blank_templates_cannot_enter_completed_submission_acceptance`: PASSED *(Blank template cannot enter completed-submission acceptance)*
9. `test_populated_submission_rejected_in_allow_blank_mode`: PASSED *(Populated submission rejected in template mode)*
10. `test_missing_expected_window_from_manifest`: PASSED *(Missing assigned window strictly fails)*
11. `test_extra_unassigned_window_not_in_manifest`: PASSED *(Extra unassigned window strictly fails)*
12. `test_substituted_window_retaining_30_records`: PASSED *(Substituted window retaining 30 unique records strictly fails)*
13. `test_duplicate_window_ids`: PASSED *(Duplicate window IDs strictly fail)*
14. `test_unregistered_rater_identity`: PASSED *(Unregistered rater ID strictly fails)*
15. `test_incorrect_dataset_or_assignment_provenance`: PASSED *(Provenance mismatch strictly fails)*
16. `test_missing_or_malformed_manifest`: PASSED *(Missing/malformed manifest fails safely)*
17. `test_invalid_classes`: PASSED *(Out-of-range class labels strictly fail)*
18. `test_invalid_confidence`: PASSED *(Out-of-bounds confidence values strictly fail)*
19. `test_malformed_json_submission`: PASSED *(Malformed JSON submission strictly fails)*

---

## 7. Actionable Checklist for Project Owner and Annotators

This checklist specifies all required physical actions outside the codebase:

### For the Project Owner:
- [ ] **Step 1:** Recruit or designate two independent observers (`RATER_01` and `RATER_02`).
- [ ] **Step 2:** Provide each annotator access to:
  - This handoff document (`docs/m3/M3_1_HUMAN_ANNOTATION_HANDOFF.md`).
  - Their respective submission template: `data/annotations/submission_template_RATER_01.json` or `submission_template_RATER_02.json`.
  - The frame directory: `data/raw/pets2009/S2_L1_View_001/` (frames `000001.jpg` through `000300.jpg`).
- [ ] **Step 3:** Enforce operational and filesystem rater isolation (separate folders/workstations; no sharing of drafts).
- [ ] **Step 4:** Collect both completed submission files once both raters have finished.
- [ ] **Step 5:** Run exact manifest validation on both completed files:
  ```powershell
  # Administrator validation for RATER_01
  python scripts/validate_annotation_submission.py data/annotations/raters/rater_01/submission_RATER_01.json --manifest data/annotations/pilot_assignment_manifest.json --expected-rater RATER_01

  # Administrator validation for RATER_02
  python scripts/validate_annotation_submission.py data/annotations/raters/rater_02/submission_RATER_02.json --manifest data/annotations/pilot_assignment_manifest.json --expected-rater RATER_02
  ```
- [ ] **Step 6:** Ingest verified files into `AnnotatorAssignmentManager` to compute Cohen's kappa and produce the final consensus dataset.

### For Annotator 1 (`RATER_01`):
- [ ] **Step 1:** Open `data/annotations/submission_template_RATER_01.json` (or copy to local workspace).
- [ ] **Step 2:** Review each 10-frame window (`000001.jpg`–`000010.jpg`, etc.) using an image viewer.
- [ ] **Step 3:** Fill in `assigned_class` ($0\text{--}4$), `confidence` ($0.0\text{--}1.0$), `is_ambiguous`, tags, and notes based on **observable behaviour**.
- [ ] **Step 4:** Validate against the manifest before delivery:
  ```powershell
  python scripts/validate_annotation_submission.py path/to/my_completed_submission_RATER_01.json --manifest data/annotations/pilot_assignment_manifest.json --expected-rater RATER_01
  ```
- [ ] **Step 5:** Deliver completed file to project owner without sharing with Rater 2.

### For Annotator 2 (`RATER_02`):
- [ ] **Step 1:** Open `data/annotations/submission_template_RATER_02.json` (or copy to local workspace).
- [ ] **Step 2:** Review each 10-frame window independently.
- [ ] **Step 3:** Fill in `assigned_class` ($0\text{--}4$), `confidence` ($0.0\text{--}1.0$), `is_ambiguous`, tags, and notes based on **observable behaviour**.
- [ ] **Step 4:** Validate against the manifest before delivery:
  ```powershell
  python scripts/validate_annotation_submission.py path/to/my_completed_submission_RATER_02.json --manifest data/annotations/pilot_assignment_manifest.json --expected-rater RATER_02
  ```
- [ ] **Step 5:** Deliver completed file to project owner without sharing with Rater 1.
