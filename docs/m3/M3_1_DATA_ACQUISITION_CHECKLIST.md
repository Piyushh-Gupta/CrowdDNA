# Milestone M3.1 — Public Dataset Acquisition Readiness & Checklist

**Document ID:** `M3-DOC-022`  
**Classification:** Operational Acquisition Protocol  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_1_PUBLIC_DATASET_DISCOVERY.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_PUBLIC_DATASET_DISCOVERY.md)
- [`M3_1_DATA_MANAGEMENT_SPEC.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_DATA_MANAGEMENT_SPEC.md)
- [`M3_1_ANNOTATION_WORKFLOW_READINESS.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_ANNOTATION_WORKFLOW_READINESS.md)

---

## 1. Executive Summary & Policy Constraints

This document provides actionable, step-by-step acquisition instructions for the recommended public video datasets. 

> [!WARNING]
> **Strict Operational Safeguards:**
> - Software agents must **never** automatically accept legal terms or download large video archives without human project owner authorization.
> - All downloaded files must reside strictly outside Git tracking within `data/raw/`.
> - Prior to annotation or model inference, all external video sequences must undergo cryptographic SHA-256 verification.

---

## 2. Target Dataset Specifications & Acquisition Steps

### 2.1 Candidate A: PETS 2009 Benchmark (Camera View 001)

#### Profile & Pilot Sequences:
- **Target Sequences:**
  - `S2_L1` (Time 12-34): Sparse flow (Free Flow / Class 0).
  - `S2_L2` (Time 14-55): Dense flow through pedestrian corridor (Dense Flow / Class 2).
- **Camera View:** View 001 (high oblique perspective with published ground calibration).
- **Estimated Size:** $\approx 850\text{ MB}$ (JPEG frame sequence archives).
- **License / Terms:** University of Reading Academic & Industrial Research Permission. Non-commercial research only. Source citation required.
- **Institutional Approval Needed:** None. Direct HTTP download from Reading CVG server.

#### Acquisition Steps:
1. Access CVG portal: `http://www.cvg.rdg.ac.uk/PETS2009/a.html`
2. Download sequence archives:
   - `http://www.cvg.rdg.ac.uk/PETS2009/Crowd_PETS09/S2/L1/Time_12-34/View_001.tar.bz2`
   - `http://www.cvg.rdg.ac.uk/PETS2009/Crowd_PETS09/S2/L2/Time_14-55/View_001.tar.bz2`
3. Download published calibration XML:
   - `http://www.cvg.rdg.ac.uk/PETS2009/Crowd_PETS09/Calibration/View_001.xml`
4. Stage into CrowdDNA data hierarchy:
   ```bash
   data/raw/pets2009/
   ├── S2_L1_View_001/
   ├── S2_L2_View_001/
   └── View_001.xml
   ```
5. **Adapter Readiness:** Handled natively by [`crowdflow_dna/dataset/adapters/pets2009.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/pets2009.py).

---

### 2.2 Candidate B: MOT20 Benchmark (Sequence MOT20-02)

#### Profile & Pilot Sequence:
- **Target Sequence:** `MOT20-02` (Indoor exhibition / transit terminal approach).
- **Resolution & Framerate:** $1920 \times 1080$, 25 fps, 2,782 frames ($\approx 111\text{ seconds}$).
- **Estimated Size:** $\approx 4.8\text{ GB}$ (full `MOT20.zip` archive) or $\approx 950\text{ MB}$ (extracted `MOT20-02` folder).
- **License / Terms:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 (CC BY-NC-SA 3.0). Strictly non-commercial research use.
- **Institutional Approval Needed:** None. Direct download from MOTChallenge server.

#### Acquisition Steps:
1. Download official archive:
   ```bash
   # URL: https://motchallenge.net/data/MOT20.zip
   curl -O https://motchallenge.net/data/MOT20.zip
   ```
2. Unpack target sequence `train/MOT20-02/`:
   ```bash
   data/raw/mot20/
   └── train/
       └── MOT20-02/
           ├── gt/gt.txt
           ├── img1/ (000001.jpg .. 002782.jpg)
           └── seqinfo.ini
   ```
3. **Adapter Readiness:** Handled natively by [`crowdflow_dna/dataset/adapters/mot20.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/mot20.py).

---

### 2.3 Candidate C: Oxford Town Centre Dataset

#### Profile & Pilot Sequence:
- **Target Sequence:** `TownCentreX.avi` (Cornmarket Street, Oxford).
- **Resolution & Framerate:** $1920 \times 1080$, 25 fps, 4,500 frames ($\approx 3\text{ minutes}$).
- **Estimated Size:** $\approx 1.2\text{ GB}$ (compressed video + tracking CSV).
- **License / Terms:** Free for academic research use (Benfold & Reid, CVPR 2011).
- **Institutional Approval Needed:** None. Available via academic mirrors (TU Clausthal / OpenTraj / Kaggle).

#### Acquisition Steps:
1. Download video and calibration files from academic mirror:
   - Video: `TownCentreX.avi`
   - Ground truth: `TownCentre-groundtruth-top.txt`
   - Calibration: `TownCentre-calibration-ci.txt`
2. Stage into CrowdDNA data hierarchy:
   ```bash
   data/raw/oxford_town_centre/
   ├── TownCentreX.avi
   ├── TownCentre-groundtruth-top.txt
   └── TownCentre-calibration-ci.txt
   ```
3. **Adapter Readiness:** Requires adding a lightweight CSV parser mapping `.top` format (`personNumber, frame, headLeft, headTop, headRight, headBottom`) to CrowdDNA `FrameDetectionsDTO`.

---

## 3. Preprocessing & Quality Verification Protocol

Once raw archives are placed into `data/raw/`, the following automated preparation pipeline must execute:

```
[Raw Compressed Video / Frame Tarballs]
                │
                ▼
[1. Checksum Verification]
  - Compare SHA-256 hash against manifest in data/manifests/
                │
                ▼
[2. Frame Extraction & Codec Normalization]
  - Extract frames at native resolution (or downsample to 10 fps via ffmpeg)
  - Verify zero dropped or duplicate frames
                │
                ▼
[3. Privacy & Anonymization Check]
  - Confirm facial features and vehicle license plates are blurred
                │
                ▼
[4. Window Slicing]
  - Slice continuous sequence into 10-frame non-overlapping temporal windows
  - Generate deterministic window IDs via crowdflow_dna.annotation.workflow
```

---

## 4. Human Project Owner Action Checklist

| Phase | Task Description | Target File / URL | Status |
| :--- | :--- | :--- | :---: |
| **Step 1** | Confirm research usage terms for MOT20 (CC BY-NC-SA 3.0) and PETS 2009 | Academic license review | [ ] Pending Owner |
| **Step 2** | Download PETS 2009 View 001 `S2_L1` and `S2_L2` | `http://www.cvg.rdg.ac.uk/PETS2009/a.html` | [ ] Pending Owner |
| **Step 3** | Download MOT20 `MOT20-02` sequence | `https://motchallenge.net/data/MOT20.zip` | [ ] Pending Owner |
| **Step 4** | Allocate $\ge 15\text{ GB}$ free disk space under `data/raw/` | Local storage | [ ] Pending Owner |
| **Step 5** | Verify extracted sequences via `scripts/datasets/verify_dataset_integrity.py` | Command line verification | [ ] Ready to Run |
