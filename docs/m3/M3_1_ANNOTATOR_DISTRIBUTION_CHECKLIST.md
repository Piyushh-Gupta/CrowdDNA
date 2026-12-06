# CrowdDNA M3.1 Annotator Distribution & Collection Checklist

**Document:** `docs/m3/M3_1_ANNOTATOR_DISTRIBUTION_CHECKLIST.md`  
**Campaign:** M3.1 PETS09-S2L1 Human Annotation Feasibility Pilot  
**Target Sequence:** PETS 2009 — S2_L1 View 001 (`PETS09-S2L1`)  
**Assignment Manifest:** `data/annotations/pilot_assignment_manifest.json`  
**Assigned Window Count:** 30 non-overlapping temporal windows (10 frames each, $1.43\text{ s}$ per window)  

---

## 1. Operational Administrative Metadata

Fill out the operational metadata fields upon distribution. Do not invent details beforehand:

- **Project Administrator Name:** `__________________________________________________`
- **Distribution Date:** `____________________` (YYYY-MM-DD)
- **Target Collection Deadline:** `____________________` (YYYY-MM-DD)
- **RATER_01 Designated Observer:** `__________________________________________________`
- **RATER_02 Designated Observer:** `__________________________________________________`

---

## 2. Canonical Package Checksums & Inventory

Record and verify the SHA-256 cryptographic digests of all distributed template assets prior to handoff:

| Item | Canonical Path | Verified SHA-256 Checksum | Verification Status |
|:---|:---|:---|:---:|
| **Assignment Manifest** | `data/annotations/pilot_assignment_manifest.json` | `7360fa3e322a63e5ef018649990a1a496887d35d8fdfc2000dfc42c6233de8b4` | [ ] Verified |
| **RATER_01 Template** | `data/annotations/raters/rater_01/submission_RATER_01.json` | `9dfe425c7229e2872e4d21b92428ecbe8237687d29614ef0ce76f33dd7903fe4` | [ ] Verified |
| **RATER_01 Instructions** | `data/annotations/raters/rater_01/INSTRUCTIONS_RATER_01.md` | `d720c2420993952f4eb47bb61c776059b02008064d4b294e09559c5d1fa2f0f4` | [ ] Verified |
| **RATER_02 Template** | `data/annotations/raters/rater_02/submission_RATER_02.json` | `5cb04f64118cca973edcda7734673baa11f7e402e284125277420857b5efacc9` | [ ] Verified |
| **RATER_02 Instructions** | `data/annotations/raters/rater_02/INSTRUCTIONS_RATER_02.md` | `a195be759247c43d93bfb120fdb8107ef4d73289069d6718cfd14fb060b24016` | [ ] Verified |
| **Video Frames (1–300)** | `data/raw/pets2009/S2_L1_View_001/` | 300 JPEG images (`000001.jpg`–`000300.jpg`) | [ ] Verified |

---

## 3. Pre-Distribution Package Verification

Verify each rater's distribution package independently before sending:

### Package for RATER_01:
- [ ] Confirmed that `submission_RATER_01.json` contains exactly 30 assigned window records.
- [ ] Confirmed that all 30 records have `assigned_class: null` and `confidence: null` (100% unpopulated).
- [ ] Confirmed that `INSTRUCTIONS_RATER_01.md` identifies `RATER_01` and points to `submission_RATER_01.json`.
- [ ] Confirmed that frames `000001.jpg` through `000300.jpg` are accessible to `RATER_01`.
- [ ] Confirmed structural validity via `--allow-blank`:
  ```powershell
  python scripts/validate_annotation_submission.py data/annotations/raters/rater_01/submission_RATER_01.json --manifest data/annotations/pilot_assignment_manifest.json --allow-blank --expected-rater RATER_01
  ```

### Package for RATER_02:
- [ ] Confirmed that `submission_RATER_02.json` contains exactly 30 assigned window records.
- [ ] Confirmed that all 30 records have `assigned_class: null` and `confidence: null` (100% unpopulated).
- [ ] Confirmed that `INSTRUCTIONS_RATER_02.md` identifies `RATER_02` and points to `submission_RATER_02.json`.
- [ ] Confirmed that frames `000001.jpg` through `000300.jpg` are accessible to `RATER_02`.
- [ ] Confirmed structural validity via `--allow-blank`:
  ```powershell
  python scripts/validate_annotation_submission.py data/annotations/raters/rater_02/submission_RATER_02.json --manifest data/annotations/pilot_assignment_manifest.json --allow-blank --expected-rater RATER_02
  ```

---

## 4. Double-Blind & Physical Separation Confirmation

> [!IMPORTANT]
> **Operational Isolation Requirement:**
> Separate directory structures in Git/filesystem do **not** enforce operating-system access control. The project administrator must manually enforce physical and operational separation between raters.

- [ ] **Channel Isolation:** Materials distributed via distinct, unshared channels (e.g. separate emails, separate USB drives, or isolated local workstations).
- [ ] **No Cross-Rater Access:** `RATER_01` has no read or write access to `data/annotations/raters/rater_02/` and vice versa.
- [ ] **No Draft Sharing:** Both raters explicitly instructed not to share draft JSON files, notes, or verbal impressions during the labeling period.
- [ ] **Independent Execution:** Both raters understand they are performing independent observation and that discrepancies are expected and scientifically valuable.

---

## 5. Independent Submission Collection & Archival

Upon receiving completed annotations:

- [ ] **Receipt Timestamp Recorded:**
  - `submission_RATER_01.json` received at: `____________________` (Timestamp)
  - `submission_RATER_02.json` received at: `____________________` (Timestamp)
- [ ] **Physical Deposition:**
  - `submission_RATER_01.json` placed at: `data/annotations/raters/rater_01/submission_RATER_01.json`
  - `submission_RATER_02.json` placed at: `data/annotations/raters/rater_02/submission_RATER_02.json`
- [ ] **Immutable Archival Backup:**
  - Create a read-only, timestamped copy of each raw submission before running any script:
    - `data/annotations/archive/raw_submission_RATER_01_<TIMESTAMP>.json`
    - `data/annotations/archive/raw_submission_RATER_02_<TIMESTAMP>.json`
  - Compute and record raw submission SHA-256 digests.

---

## 6. Final Manifest Validation Commands

Both completed submissions must pass exact fail-closed manifest validation before entering the consensus or agreement pipeline:

### Validation Command for RATER_01:
```powershell
python scripts/validate_annotation_submission.py `
    data/annotations/raters/rater_01/submission_RATER_01.json `
    --manifest data/annotations/pilot_assignment_manifest.json `
    --expected-rater RATER_01
```
- [ ] **Exit Code 0 Confirmed for RATER_01.** Diagnostic reports `[SUCCESS] Submission file is 100% valid and ready for ingestion.`

### Validation Command for RATER_02:
```powershell
python scripts/validate_annotation_submission.py `
    data/annotations/raters/rater_02/submission_RATER_02.json `
    --manifest data/annotations/pilot_assignment_manifest.json `
    --expected-rater RATER_02
```
- [ ] **Exit Code 0 Confirmed for RATER_02.** Diagnostic reports `[SUCCESS] Submission file is 100% valid and ready for ingestion.`

---

## 7. Agreement Analysis Prerequisites

The inter-rater agreement pipeline may be initiated **only** after all of the following conditions are satisfied:

- [ ] Both validation commands executed and exited with code `0`.
- [ ] Zero missing, extra, duplicated, or foreign window IDs.
- [ ] Zero unpopulated annotations in either submission file.
- [ ] Zero occurrences of prohibited Class 6 (Dangerous Compression).
- [ ] Immutable archival copies secured.
- [ ] Project administrator confirms that both submissions were completed independently under blind protocol.
