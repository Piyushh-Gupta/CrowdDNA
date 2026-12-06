# Milestone M3 — Real-World Crowd & Pedestrian Dataset Research

## 1. Executive Summary & Scientific Purpose

Milestone M2 established an empirical baseline (`ConventionalCrowdClassifier`, Random Forest) trained and validated strictly on synthetic multi-agent simulations generated via PySocialForce. While synthetic data enables controlled exploration of density-velocity regimes, **synthetic simulation is not a substitute for real-world empirical validation**. Real human crowds exhibit non-planar locomotion, variable lighting, shadow artifacts, sensor optical distortion, severe multi-body occlusion, group interactions, and spontaneous non-compliant behaviors that rule-based synthetic models cannot reproduce.

The objective of this research is to rigorously evaluate public, accessible, and scientifically recognized pedestrian and crowd datasets for Milestone M3.

> [!IMPORTANT]
> **Task Specialization & Non-Equivalence Principle**:
> In computer vision and crowd dynamics research, distinct tasks require fundamentally different annotation modalities:
> - A **crowd-counting dataset** (head point annotations on static stills) **cannot** evaluate temporal tracking, velocity, or flow regimes.
> - A **pedestrian-tracking dataset** (bounding boxes in sparse transit corridors) **cannot** evaluate high-density flow breakdown without severe crowding.
> - An **anomaly-detection dataset** (scripted actors running or riding bicycles) **cannot** evaluate continuous crowd density or Fruin Level of Service flow regimes.
> - **Zero Off-the-Shelf Congestion Labels**: None of the surveyed public datasets contain pre-existing ground-truth annotations for "congestion", "Fruin Level of Service", or "dangerous crowd compression". Any crowd state classifications applied in M3 must be established through documented human annotation protocols.

---

## 2. Scientific Crowd Dataset Taxonomy

To prevent architectural conflation, datasets are categorized into distinct functional classes:

```mermaid
flowchart TD
    RawData["Real-World Video / Imagery"] --> Cat1["1. Pedestrian Detection & Tracking (BBoxes + IDs)"]
    RawData --> Cat2["2. Crowd Counting & Density Estimation (Point Dots / Density Maps)"]
    RawData --> Cat3["3. Macroscopic Flow & Trajectory Dynamics (Continuous Trajectories)"]
    RawData --> Cat4["4. Video Anomaly Detection (Sparse Behavioral Outliers)"]
    RawData --> Cat5["5. Congestion & Level of Service (Fruin Regimes A-F)"]
    RawData --> Cat6["6. Extreme Crowd Disasters (Non-Calibrated Historical Footage)"]
```

1. **Category 1: Multi-Object Tracking (MOT)**: Provides continuous 2D bounding boxes $(x_1, y_1, x_2, y_2)$ with persistent track IDs across frames. Evaluates detection and ByteTrack data association under visual occlusion.
2. **Category 2: Static Crowd Counting**: Provides isolated $(x, y)$ head coordinate points on still photographic images. Suitable for spatial density regression, but **incapable of evaluating velocities, temporal continuity, or flow state transitions**.
3. **Category 3: Macroscopic Flow & Trajectory Dynamics**: Video sequences with continuous multi-frame trajectories or calibrated ground-plane coordinates. Evaluates sliding window buffering, velocity divergence, and flow alignment.
4. **Category 4: Video Anomaly Detection**: Staged sequences depicting localized behavioral anomalies (e.g., running, vehicles). Typically features low pedestrian packing ($\le 0.15\text{ ped/m}^2$) and does not represent dense crowd flow breakdown.
5. **Category 5: Congestion & Level of Service (LOS)**: Real video capturing transitions from free-flow walking (LOS A–C) to impeded flow (LOS D–E) and bottleneck flow breakdown (LOS F). **Must be manually annotated for M3**.
6. **Category 6: Extreme Crowd Disasters**: Media of fatal crushes or stampedes. Such footage lacks camera calibration, features severe camera shake/compression, and carries ethical and legal restrictions. **Infeasible for monocular metric training**.

---

## 3. Deep-Dive Dataset Evaluations

### 3.1 MOT20: Multi-Object Tracking in Extreme Crowds
- **Official Source**: Multiple Object Tracking Benchmark (MOTChallenge / TU Munich / Monash Univ.)
  - Primary URL: [https://motchallenge.net/data/MOT20/](https://motchallenge.net/data/MOT20/)
  - Primary Reference: *Dendorfer, P., Rezatofighi, H., Milan, A., Shi, J., Cremers, D., Reid, I., Roth, S., Schindler, K., & Leal-Taixé, L. "MOT20: A benchmark for multi object tracking in crowded scenes." arXiv:2003.09003 (2020).*
- **License & Terms of Use**:
  - Governed by **Creative Commons Attribution-NonCommercial-ShareAlike 3.0 (CC BY-NC-SA 3.0)**.
  - Requires explicit attribution to Dendorfer et al. (2020).
  - Non-commercial research use only.
- **Volume & Characteristics**:
  - 8 video sequences total: 4 training sequences (MOT20-01, 02, 03, 05) and 4 test sequences (MOT20-04, 06, 07, 08).
  - 13,414 frames total, recorded at 25 FPS in high-density indoor/outdoor pedestrian environments.
  - Over 2.1 million annotated bounding boxes across training and testing splits. Peak density reaches up to 246 pedestrians in a single frame.
- **Sensor Geometry & Viewpoints**: Fixed elevated and semi-elevated oblique surveillance perspectives. Day and night lighting; complex indoor commercial lighting and outdoor shadowing.
- **Available Annotation Types**: Full body bounding boxes with persistent pedestrian IDs, visibility ratio flags, and truncation flags.
- **Access Restrictions**: Free download for training sequences upon registration at motchallenge.net. **Test sequence ground truth is withheld** on the MOTChallenge evaluation server for competitive benchmarking.
- **Ground Truth Grounding**: Contains tracking IDs and bounding boxes. **Contains NO flow regime, density ($\text{ped/m}^2$), or congestion labels**.
- **Limitations**: Camera intrinsic and extrinsic calibration parameters are **not provided**. Perspective homography must be estimated manually from architectural cues or vanishing lines.
- **Appropriate M3 Role**: **Primary Tracking & Occlusion Benchmark**. Evaluates YOLOv8 detection recall, ByteTrack identity preservation under heavy occlusion, and relative spatial graph connectivity.

---

### 3.2 PETS 2009: Multi-Sensor Tracking & Flow Benchmark
- **Official Source**: Computational Vision Group, University of Reading
  - Primary URL: [http://www.cvg.reading.ac.uk/PETS2009/a.html](http://www.cvg.reading.ac.uk/PETS2009/a.html)
  - Primary Reference: *Ferryman, J., & Shahrokni, A. "PETS2009: Dataset and challenge." Twelfth IEEE International Workshop on Performance Evaluation of Tracking and Surveillance (2009).*
- **License & Terms of Use**:
  - Copyright University of Reading.
  - **Permission Grant**: Explicitly granted for free download for the PETS 2009 workshop and academic/industrial research, provided the source is acknowledged.
  - **Not an open-source or Creative Commons license**. Commercial redistribution or sub-licensing is prohibited.
- **Volume & Characteristics**:
  - Multi-camera synchronous video sequences filmed simultaneously across up to 8 viewpoints.
  - Partitioned into subsets:
    - S1: Person Count and Density Estimation (sparse to high density, up to 40 actors).
    - S2: People Tracking (walking, crossing, inter-mingling).
    - S3: Flow Analysis and Event Recognition.
  - Video resolution: $768 \times 576$ at 7 to 25 FPS.
- **Sensor Geometry & Viewpoints**: Multi-view fixed outdoor surveillance cameras at elevated angles ($\approx 3\text{--}5\text{ m}$ mounting height).
- **Physical Metrics & Calibration**: **Fully Calibrated (Primary Source)**. Official camera calibration files provide camera intrinsic matrix $\mathbf{K}$, rotation matrix $\mathbf{R}$, translation vector $\mathbf{t}$, lens distortion coefficients, and surveyed 3D world coordinate ground markers in meters.
- **Available Annotation Types**: 2D bounding boxes, 3D ground-plane trajectories $(X_w, Y_w)$, head counts, and flow direction vectors.
- **Access Restrictions**: Public download via HTTP from University of Reading CVG archive.
- **Ground Truth Grounding**: Provides ground-truth 3D world coordinates and counts. **Contains NO Fruin Level of Service, flow breakdown, or congestion labels**. Density never exceeds $\approx 1.2\text{ ped/m}^2$.
- **Limitations**: Staged scenarios performed by student actors following choreographies; crowd density never reaches genuine involuntary flow breakdown.
- **Appropriate M3 Role**: **Primary Physical Metric & Calibration Benchmark**. Indispensable for validating the `MetricCalibrator` homography pipeline, verifying pixel-to-meter velocity extraction, and evaluating re-projection accuracy against surveyed 3D world coordinates.

---

### 3.3 Grand Central Pedestrian Dataset (NYGC)
- **Official Source**: The Chinese University of Hong Kong (CUHK MMLab)
  - Primary URL: [http://mmlab.ie.cuhk.edu.hk/projects/grandcentral.html](http://mmlab.ie.cuhk.edu.hk/projects/grandcentral.html)
  - Primary References:
    1. *Zhou, B., Wang, X., & Tang, X. "Understanding collective behaviors of crowds in videos." IEEE CVPR (2012).*
    2. *Yi, S., Li, H., & Wang, X. "Understanding pedestrian behaviors from stationary crowd groups." IEEE CVPR (2015).*
- **License & Terms of Use**:
  - Academic research use only. Requires explicit agreement and registration with CUHK MMLab. Redistribution prohibited.
- **Disambiguation of Frame Counts & Annotations**:
  - **Raw Video Source** *(Zhou et al., 2012)*: A continuous 33-minute and 20-second video stream recorded at 25 FPS, totaling **50,010 frames** at $720 \times 480$ resolution.
  - **Automated Feature Tracks** *(Zhou et al., 2012)*: Contains over 40,000 Kanade-Lucas-Tomasi (KLT) keypoint feature tracks, **not** full pedestrian body bounding boxes.
  - **Curated Trajectory Dataset** *(Yi et al., 2015)*: A subsequent study curated and annotated **~12,600 pedestrian trajectories** over approximately 1 hour of concourse surveillance video, tracking individuals through continuous walking corridors and stationary waiting clusters.
- **Sensor Geometry & Viewpoints**: High elevated balcony looking down across the concourse. Oblique angle with significant perspective depth from foreground to background.
- **Physical Metrics & Calibration**: Uncalibrated in original release. Concourse physical dimensions ($84\text{ m} \times 37\text{ m}$) are documented in public architectural records, allowing approximate planar homography estimation.
- **Access Restrictions**: Access requires submitting an academic agreement form to CUHK MMLab. Third-party GitHub mirrors exist but may lack official trajectory metadata.
- **Ground Truth Grounding**: Provides trajectory coordinates and stationary group labels. **Contains NO Fruin Level of Service, flow breakdown, or emergency congestion ground truth**.
- **Limitations**: Standard-definition resolution ($720 \times 480$); severe perspective compression in upper background; long-distance trajectories subject to tracker fragmentation.
- **Appropriate M3 Role**: **Primary Macroscopic Flow & Velocity Benchmark**. Evaluates sliding window buffering ($W=10\text{--}30$), velocity divergence, flow order parameter ($\Phi$), and distinguishing stationary waiting groups from moving streams.

---

### 3.4 Mall Dataset: Continuous Density & Counting
- **Official Source**: Queen Mary University of London (QMUL)
  - Primary URL: [https://homepages.inf.ed.ac.uk/rbf/CCAL/](https://homepages.inf.ed.ac.uk/rbf/CCAL/)
  - Primary Reference: *Chen, K., Gong, S., Xiang, T., & Loy, C. C. "Cumulative attribute space for age and crowd estimation." IEEE CVPR (2013) / BMVC (2012).*
- **License & Terms of Use**: Publicly available for non-commercial academic research.
- **Volume & Characteristics**:
  - 2,000 continuous video frames at $640 \times 480$ resolution recorded from an indoor shopping mall surveillance camera.
  - Over 62,000 annotated head points; pedestrian count ranges continuously from 13 to 53 individuals per frame.
- **Sensor Geometry & Viewpoints**: Fixed indoor retail CCTV camera mounted at $\approx 4\text{ m}$ height with oblique downward view.
- **Available Annotation Types**: 2D head center coordinates $(u, v)$ for every pedestrian. Perspective scale map provided (relative head size variations).
- **Physical Metrics & Calibration**: Perspective scale map is provided, but absolute metric world coordinates (meters) are **absent**.
- **Ground Truth Grounding**: Head counts only. **Contains NO tracking IDs, metric velocities, or congestion labels**.
- **Limitations**: Low density ($\le 0.8\text{ ped/m}^2$); commercial walking and browsing; no flow breakdown.
- **Appropriate M3 Role**: **Secondary Temporal Counting Baseline**. Validates continuous count stability across successive frames and tests feature extractor invariance over changing commercial densities.

---

### 3.5 ShanghaiTech Crowd Dataset (Parts A & B)
- **Official Source**: ShanghaiTech University
  - Primary URL: [https://github.com/desenzhou/ShanghaiTechDataset](https://github.com/desenzhou/ShanghaiTechDataset)
  - Primary Reference: *Zhang, Y., Zhou, D., Chen, S., Gao, S., & Ma, Y. "Single-image crowd counting via multi-column convolutional neural network." IEEE CVPR (2016).*
- **License & Terms of Use**: Academic research use only.
- **Volume & Characteristics**:
  - Part A: 482 static images crawled from the web (densities 33 to 3,139 heads/image).
  - Part B: 716 static surveillance images from Shanghai metropolitan streets (densities 9 to 578 heads/image).
- **Available Annotation Types**: Static 2D head point coordinates only.
- **Critical Limitations**: **STATIC IMAGES ONLY**. Contains zero video streams, zero temporal continuity, zero velocities, and zero tracking IDs.
- **Appropriate M3 Role**: **UNSUITABLE FOR M3 VIDEO PIPELINE**. Cannot evaluate `ByteTrack`, `SequenceBuffer`, velocity extraction, or temporal flow models.

---

### 3.6 UCF-QNRF Dataset
- **Official Source**: Center for Research in Computer Vision, University of Central Florida
  - Primary URL: [https://www.crcv.ucf.edu/data/ucf-qnrf/](https://www.crcv.ucf.edu/data/ucf-qnrf/)
  - Primary Reference: *Idrees, H., et al. "Composition loss for counting, density map estimation and localization in ultra-dense crowds." IEEE ECCV (2018).*
- **License & Terms of Use**: Non-commercial academic research.
- **Volume**: 1,535 high-resolution static images (1.25 million head points).
- **Critical Limitations**: **Static images only**. Zero video sequences, zero temporal tracking, zero flow velocities.
- **Appropriate M3 Role**: **UNSUITABLE FOR M3 VIDEO PIPELINE**.

---

### 3.7 UMN Unusual Crowd Activity Dataset
- **Official Source**: University of Minnesota Digital Technology Center
  - Primary URL: [http://mha.cs.umn.edu/proj_events.shtml](http://mha.cs.umn.edu/proj_events.shtml)
  - Primary Reference: *Mehran, R., Oyama, A., & Shah, M. "Abnormal crowd behavior detection using social force model." IEEE CVPR (2009).*
- **License & Terms of Use**: Academic research use.
- **Volume**: 11 short video sequences across 3 scenes (total duration $\approx 10\text{ minutes}$, $320 \times 240$ at 30 FPS).
- **Critical Limitations**: Extremely staged scenario where 10–18 student actors walk casually and suddenly run outward upon cue. Peak density never exceeds $0.15\text{ ped/m}^2$.
- **Appropriate M3 Role**: **UNSUITABLE FOR CONGESTION / FLOW BREAKDOWN**. Models sparse escape dispersion, not dense crowd compression or flow breakdown.

---

### 3.8 WorldExpo'10 Dataset
- **Official Source**: Chinese University of Hong Kong / Shanghai Jiao Tong University
  - Primary URL: [http://mmlab.ie.cuhk.edu.hk/datasets/worldexpo.html](http://mmlab.ie.cuhk.edu.hk/datasets/worldexpo.html)
  - Primary Reference: *Zhang, C., et al. "Cross-scene crowd counting via deep convolutional neural networks." IEEE CVPR (2015).*
- **License & Terms of Use**: Academic research use only.
- **Volume**: 1,132 video clips from 108 CCTV cameras at the 2010 Shanghai World Expo (3,980 annotated frames).
- **Critical Limitations**: Annotations are provided only on discrete, non-contiguous keyframes (every 50–100 frames), preventing continuous tracking or sliding-window buffering.
- **Appropriate M3 Role**: **AUXILIARY REFERENCE ONLY**. Infeasible for temporal sliding window inference.

---

## 4. Comprehensive Dataset Comparative Matrix

| Dataset | Modality | Volume / Scale | License / Terms | Tracking IDs? | Calibrated Physical Homography? | Continuous Video? | Fruin Regimes Present | Recommended M3 Role |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **MOT20** | Video (CCTV) | 13,414 frames / 8 scenes | **CC BY-NC-SA 3.0** | **Yes** (2.1M boxes) | Uncalibrated (Manual survey required) | **Yes** (25 FPS) | LOS C–E | **Primary Tracking & Occlusion Stress Benchmark** |
| **PETS 2009** | Video (Multi-cam) | ~10,000 frames / 8 views | **Academic Research (U. Reading)** | **Yes** (3D World) | **Yes (Full Camera Intrinsics/Extrinsics in Meters)** | **Yes** (7–25 FPS) | LOS A–C | **Primary Metric Calibration & Velocity Benchmark** |
| **Grand Central (NYGC)** | Video (Concourse) | 50,010 frames / 1 scene | **Academic Agreement (CUHK)** | **Yes** (~12.6k tracks) | Semi-calibrated (Concourse dimensions known) | **Yes** (25 FPS) | LOS A–D | **Primary Macroscopic Flow & Velocity Benchmark** |
| **Mall Dataset** | Video (Indoor) | 2,000 frames / 1 scene | Academic Research | Heads only | Perspective scale weights | **Yes** (Continuous) | LOS A–B | **Secondary Temporal Counting Baseline** |
| **ShanghaiTech (A/B)** | Static Images | 1,198 images | Academic Research | **No** (Heads only) | No | **No (Stills)** | LOS A–F | *Unsuitable for temporal video pipeline* |
| **UCF-QNRF** | Static Images | 1,535 images | Academic Research | **No** (Heads only) | No | **No (Stills)** | LOS E–F | *Unsuitable for temporal video pipeline* |
| **UMN** | Video (Staged) | 11 clips (~10 min) | Academic Research | No (Binary label) | No | **Yes** (30 FPS) | LOS A only | *Unsuitable (Sparse staged dispersion)* |
| **WorldExpo'10** | Keyframe Video | 1,132 clips / 108 cams | Academic Research | No (Sampled heads) | Perspective weight map | **No (Sampled)** | LOS C–E | *Auxiliary perspective reference only* |

---

## 5. Summary of Recommended M3 Datasets

```mermaid
flowchart TD
    subgraph Primary_M3_Corpus["Recommended Primary M3 Datasets"]
        D1["PETS 2009 (Univ. of Reading)
        Role: Ground-Truth Physical Metric Validation
        Target: MetricCalibrator Homography & Velocity Extraction (m/s)"]
        D2["MOT20 (MOTChallenge, CC BY-NC-SA 3.0)
        Role: Extreme Density Tracking & Bounding Box Stress Test
        Target: ByteTracker & Proximity Graph Construction (r <= 2.0m)"]
        D3["Grand Central Pedestrian Dataset (CUHK MMLab)
        Role: Macroscopic Flow Dynamics & Long-Horizon Sequence Buffering
        Target: Flow Order Parameter, Velocity Divergence, Stop-and-Go Waves"]
    end
```

### Data Handling Protocol
1. **Zero Raw Media in Git**: Dataset archives shall **never** be checked into the Git repository.
2. **Automated Verification**: Dedicated ingestion scripts (`scripts/download_*.py`) must verify archive integrity via SHA-256 checksums before extracting to local caches (`~/.crowddna/datasets/`).
3. **Legal Compliance**: Non-commercial academic terms must be strictly observed.
