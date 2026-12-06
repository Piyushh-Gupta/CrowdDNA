# Milestone M3.1 — Public Dataset Discovery & Scientific Feasibility Report

**Document ID:** `M3-DOC-021`  
**Classification:** Research Data Discovery & Feasibility Assessment  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_1_DATA_ACQUISITION_CHECKLIST.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_DATA_ACQUISITION_CHECKLIST.md)
- [`M3_1_ANNOTATION_WORKFLOW_READINESS.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_ANNOTATION_WORKFLOW_READINESS.md)
- [`M3_1_CALIBRATION_CHECKLIST.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_CALIBRATION_CHECKLIST.md)
- [`M3_DATASET_SUITABILITY_MATRIX.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_DATASET_SUITABILITY_MATRIX.md)

---

## 1. Executive Summary & The Core Scientific Boundary

This report delivers a comprehensive investigation of publicly accessible research datasets to establish a credible, reproducible real-world validation foundation for CrowdDNA without relying on private CCTV access or unverified third-party promises.

### The Fundamental Empirical Finding:
> [!IMPORTANT]
> **Video Availability $\neq$ Congestion Ground Truth**  
> Every investigated public crowd dataset was created for **pedestrian detection, bounding-box tracking, crowd counting, or anomaly detection.**  
> **ZERO public research datasets contain pre-existing ground truth for macroscopic crowd flow states, Fruin Level of Service (LOS) breakdown, or crowd crush risk.**  
> Bounding boxes supply bounding coordinates; point annotations supply count head counts; tracks supply pixel displacement vectors. None of these provide independent ground-truth labels for flow congestion or danger. Any claim that a model is "trained on real crowd risk labels" from public datasets is scientifically false unless independent human annotations have been created.

---

## 2. Comprehensive Survey of Candidate Public Datasets

We investigated 12 primary public research datasets across university archives, benchmark platforms (MOTChallenge), Kaggle, and Hugging Face:

### 2.1 Existing M3 Candidates

#### 1. PETS 2009 (Performance Evaluation of Tracking and Surveillance)
- **Original Publisher:** University of Reading, Computational Vision Group (CVG), Prof. James Ferryman.
- **Official Landing Page:** `http://www.cvg.rdg.ac.uk/PETS2009/a.html`
- **Direct Access:** Sequence archives available via CVG repository (e.g. `S2_L1`, `S2_L2`).
- **Data Modality:** Multi-view synchronized video sequences (Cameras 001–008) at $768 \times 576$ resolution, recorded at 7 fps (JPEG frame sequences) and 25 fps.
- **Native Annotations:** XML CVML format containing 2D bounding boxes and 3D world bounding extents for active pedestrians.
- **Physical Calibration:** **Officially Verified**. Published camera calibration parameters, intrinsic matrices, and ground-plane homography matrices.
- **License / Terms:** Free for non-commercial academic research. Source citation mandatory.
- **CrowdDNA Adapter:** [`crowdflow_dna/dataset/adapters/pets2009.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/pets2009.py) (Implemented and unit-tested).
- **Suitability Verdict:** **PRIMARY PILOT CANDIDATE**. S2.L1 provides clean Free Flow (Class 0); S2.L2 provides dense bottleneck crossing (Class 2).

#### 2. MOT20 (Multi-Object Tracking Benchmark 2020)
- **Original Publisher:** MOTChallenge (Dendorfer et al., 2020), TU Munich / University of Adelaide.
- **Official Download URL:** `https://motchallenge.net/data/MOT20.zip` (4.8 GB).
- **Data Modality:** 8 high-density crowd video sequences ($1920 \times 1080$, 25 fps). 4 train sequences (`MOT20-01`, `MOT20-02`, `MOT20-03`, `MOT20-05`) with ground truth; 4 test sequences without published labels.
- **Native Annotations:** CSV `gt.txt` (`frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility`).
- **Physical Calibration:** **None**. Pixel coordinate bounding boxes only. Uncalibrated oblique CCTV viewpoints.
- **License / Terms:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 (CC BY-NC-SA 3.0). Strictly non-commercial.
- **CrowdDNA Adapter:** [`crowdflow_dna/dataset/adapters/mot20.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/mot20.py) (Implemented and unit-tested).
- **Suitability Verdict:** **PRIMARY PILOT CANDIDATE**. `MOT20-02` (indoor transit terminal concourse) provides exceptional density, counter-flow, and lane-locking dynamics for Impeded and Dense Flow (Classes 1 and 2).

#### 3. CUHK Grand Central Station (New York Grand Central)
- **Original Publisher:** Chinese University of Hong Kong (CUHK) MMLab (Zhou, Wang, & Tang, CVPR 2012).
- **Official Download URL:** `https://www.ee.cuhk.edu.hk/~xgwang/grandcentral.html` (1.1 GB AVI).
- **Data Modality:** Single continuous 33-minute 20-second video ($50,010$ frames at 25 fps, $720 \times 480$ resolution).
- **Native Annotations:** KLT feature point trajectories (`.mat` files), tracking long-range pedestrian pathways across the terminal concourse.
- **Physical Calibration:** **None**. Uncalibrated high-ceiling oblique viewpoint.
- **License / Terms:** Academic research agreement (free download from CUHK EE server).
- **CrowdDNA Adapter:** [`crowdflow_dna/dataset/adapters/nygc.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/nygc.py) (Implemented and unit-tested).
- **Suitability Verdict:** **SECONDARY CANDIDATE**. Excellent for continuous terminal flow and stationary queuing (Class 3), but resolution is low ($720 \times 480$) and metric calibration is missing.

---

### 2.2 Additional Candidate Datasets

#### 4. Oxford Town Centre Dataset
- **Original Publisher:** University of Oxford (Benfold & Reid, CVPR 2011).
- **Official / Mirror Source:** Mirrored via OpenTraj and academic repositories (e.g. TU Clausthal, Kaggle `oxford-town-centre`).
- **Data Modality:** Single continuous 5-minute high-definition CCTV video ($1920 \times 1080$, 25 fps, $\approx 4,500$ frames) of Cornmarket Street, Oxford.
- **Native Annotations:** `.top` CSV tracking file containing person numbers, head/body bounding boxes, and ground-plane positions.
- **Physical Calibration:** **Officially Verified**. Published camera calibration matrix (`TownCentre-calibration-ci.txt`).
- **License / Terms:** Free for academic research use.
- **CrowdDNA Adapter:** Missing (can be readily parsed via a generic MOT/CSV adapter).
- **Suitability Verdict:** **STRONG ALTERNATIVE CANDIDATE**. High-resolution, calibrated, realistic urban pedestrian flow. Ideal for Free Flow and Impeded Flow.

#### 5. UCSD Pedestrian Dataset (Anomaly Detection)
- **Original Publisher:** Statistical Visual Computing Lab (SVCL), UC San Diego (Mahadevan et al., 2010).
- **Official Source URL:** `http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm` (~707 MB `tar.gz`).
- **Data Modality:** Grayscale video clips: `Peds1` ($238 \times 158$, 34 train / 36 test clips) and `Peds2` ($360 \times 240$, 16 train / 12 test clips).
- **Native Annotations:** Frame-level binary anomaly labels and pixel-level spatial masks (bicycles, skateboards, wheelchairs).
- **Physical Calibration:** None.
- **Suitability Verdict:** **REJECTED FOR CROWD CONGESTION**. Resolution is severely degraded ($238 \times 158$); annotations target vehicle intrusion rather than pedestrian crowd dynamics.

#### 6. ShanghaiTech Campus Dataset (Video Anomaly Detection)
- **Original Publisher:** ShanghaiTech University, SVIP Lab (Liu et al., CVPR 2018).
- **Official Source URL:** `https://svip-lab.github.io/dataset/campus_dataset.html`
- **Data Modality:** 13 camera scenes across campus, 270,000+ frames, $856 \times 480$ resolution.
- **Native Annotations:** Pixel-level binary masks for 130 abnormal events (chasing, brawling, vehicles).
- **Physical Calibration:** None.
- **Suitability Verdict:** **REJECTED FOR CONGESTION PILOT**. Designed for security incident detection (fights, vehicles); scenes are sparse walkways lacking sustained crowd density.

#### 7. ShanghaiTech Crowd Counting (Part A & Part B)
- **Original Publisher:** ShanghaiTech University (Zhang et al., CVPR 2016).
- **Data Modality:** 1,198 static images downloaded from Flickr and Shanghai streets.
- **Native Annotations:** Point coordinates at the center of each pedestrian head (`.mat`).
- **Physical Calibration:** None.
- **Suitability Verdict:** **REJECTED**. Static independent photographic images. Zero video continuity; impossible to extract temporal velocities or flow derivatives.

#### 8. UCF-QNRF (Crowd Counting)
- **Original Publisher:** Center for Research in Computer Vision (CRCV), University of Central Florida (Idrees et al., ECCV 2018).
- **Data Modality:** 1,535 static web images containing 1.25 million head annotations.
- **Suitability Verdict:** **REJECTED**. High-density static images without temporal sequences.

#### 9. UMN Unusual Crowd Activity Dataset
- **Original Publisher:** University of Minnesota, AI & Robotics Lab.
- **Official Source URL:** `http://mha.cs.umn.edu/Movies/Crowd-Activity-All.avi`
- **Data Modality:** 11 video sequences across 3 scenes (1 indoor mall, 2 outdoor lawns) at $320 \times 240$ resolution.
- **Native Annotations:** Temporal intervals marking the onset of staged "panic running".
- **Suitability Verdict:** **REJECTED**. Sequences depict staged acting students running on grass, recorded at low resolution ($320 \times 240$) without natural congestion or real physical bottlenecks.

#### 10. Mall Dataset (Crowd Counting & Profiling)
- **Original Publisher:** Queen Mary University of London (Chen et al., 2012).
- **Official Source URL:** `https://homepages.inf.ed.ac.uk/rbf/CCAL/`
- **Data Modality:** 2,000 video frames ($640 \times 480$, 30 fps) from an indoor shopping mall surveillance camera.
- **Native Annotations:** 62,325 head-point annotations.
- **Physical Calibration:** Perspective map provided (approximate scale).
- **Suitability Verdict:** **MARGINAL / BACKUP**. Low crowd density ($avg \approx 31$ pedestrians per frame); lacks severe congestion or shockwave transitions.

#### 11. ETH Pedestrian Dataset (EWAP)
- **Original Publisher:** ETH Zurich, Computer Vision Laboratory (Pellegrini et al., ICCV 2009).
- **Official Source URL:** `https://data.vision.ee.ethz.ch/cvl/aem/ewap_dataset_full.tgz`
- **Data Modality:** 2 video sequences (`ETH-Linthescher` and `ETH-Hotel`), $640 \times 480$ resolution.
- **Native Annotations:** World-coordinate pedestrian trajectories $(X, Y, Z)$ on ground plane.
- **Physical Calibration:** Intrinsic and extrinsic camera matrices provided.
- **Suitability Verdict:** **ACCEPTABLE FOR TRAJECTORY BENCHMARKING**. Metric coordinates verified, but scenes are sparse college streets with few multi-pedestrian interactions.

#### 12. UCY (Crowds-by-Example Dataset)
- **Original Publisher:** University of Cyprus, Computer Graphics Group (Lerner et al., 2007).
- **Official Source URL:** `https://graphics.cs.ucy.ac.cy/research/downloads/crowd-data`
- **Data Modality:** 3 video sequences (`Zara01`, `Zara02`, `Students001`) from outdoor shopping street.
- **Native Annotations:** 2D spline trajectories in `.vsp` format.
- **Physical Calibration:** None (pixel space).
- **Suitability Verdict:** **ACCEPTABLE FOR KINEMATICS**. Good multi-agent interaction, but lacks high-density congestion.

---

## 3. Dataset Suitability & Capability Classification

| Dataset Candidate | Pedestrian Detection | Multi-Object Tracking | Crowd Counting | Pedestrian Dynamics | Anomaly Detection | Congestion Annotation | Physical Calibration | Overall Feasibility Rating |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PETS 2009** | **YES** | **YES** | **YES** | **YES** | Partial | **PENDING ANNOTATION** | **YES (Verified)** | **Tier 1 (Recommended)** |
| **MOT20** | **YES** | **YES** | **YES** | **YES** | No | **PENDING ANNOTATION** | No | **Tier 1 (Recommended)** |
| **Oxford Town Centre** | **YES** | **YES** | **YES** | **YES** | No | **PENDING ANNOTATION** | **YES (Verified)** | **Tier 1 (Recommended)** |
| **CUHK Grand Central** | No (points) | **YES** (KLT) | Partial | **YES** | No | **PENDING ANNOTATION** | No | **Tier 2 (Secondary)** |
| **ETH (EWAP)** | **YES** | **YES** | Partial | **YES** | No | **PENDING ANNOTATION** | **YES (Verified)** | **Tier 2 (Secondary)** |
| **Mall Dataset** | No (heads) | No | **YES** | Partial | No | **PENDING ANNOTATION** | Approximate | **Tier 3 (Marginal)** |
| **UCY Dataset** | No (splines)| **YES** | Partial | **YES** | No | **PENDING ANNOTATION** | No | **Tier 3 (Marginal)** |
| **ShanghaiTech Campus**| Partial | Partial | No | Partial | **YES** | No | No | **Rejected (Anomaly only)** |
| **UCSD Pedestrian** | Partial | Partial | No | Partial | **YES** | No | No | **Rejected (Low-res/vehicles)** |
| **ShanghaiTech A/B** | No | No | **YES** | No | No | No | No | **Rejected (Static images)** |
| **UCF-QNRF** | No | No | **YES** | No | No | No | No | **Rejected (Static images)** |
| **UMN Crowd** | No | No | No | Partial | **YES** (staged) | No | No | **Rejected (Staged actors)** |

---

## 4. Recommended Dataset Combination for Real-World Validation

To eliminate unverified dependencies and maintain complete scientific rigor, we recommend a **right-sized, two-to-three camera dataset combination**:

```
[M3.1 Public Video Validation Corpus]
                  │
                  ├──► 1. PETS 2009 (Camera View 001, Sequences S2.L1 & S2.L2)
                  │      - Role: Calibrated metric validation (Shoelace area, physical speed, density)
                  │      - Regimes: Class 0 (Free Flow) and Class 2 (Dense Bottleneck Crossing)
                  │
                  ├──► 2. MOT20 (Sequence MOT20-02)
                  │      - Role: High-density uncalibrated tracking stress test
                  │      - Regimes: Class 1 (Impeded Flow) and Class 2 (Dense / Constrained Flow)
                  │
                  └──► 3. Oxford Town Centre (Cornmarket Street HD Sequence)
                         - Role: Calibrated urban street pedestrian dynamics
                         - Regimes: Class 0 (Free Flow) and Class 3 (Stagnant Queuing / Waiting Lines)
```

### Is a Three-Camera Pilot Feasible?
- **Yes**, a 3-camera pilot using **PETS 2009 (Cam 1)**, **MOT20 (Cam 2)**, and **Oxford Town Centre (Cam 3)** is technically and legally feasible using public academic archives.
- **However, a 3-camera pilot must NOT be forced.**
- If storage or download bandwidth is constrained, a **two-camera pilot** (PETS 2009 + MOT20) or even a **single-camera pilot** (PETS 2009 View 001 S2.L1 and S2.L2) is fully capable of validating the end-to-end annotation workflow, rater reliability, and pipeline inference.

---

## 5. Unresolved External Dependencies & Acquisition Prerequisite

The following external steps require **project owner approval**:
1. Approving the download of the selected raw video clips ($\approx 6\text{ GB}$ total for PETS 2009 + MOT20-02 + Town Centre).
2. Confirming compliance with the non-commercial research licensing terms for each dataset.
