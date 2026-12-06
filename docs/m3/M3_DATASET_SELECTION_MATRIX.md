# CrowdDNA M3 — Public Dataset Selection & Capability Matrix

**Document ID:** `M3-MATRIX-001`  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e` (Verified read-only audit)  
**Date:** 2026-11-15  
**Auditor:** Senior Computer Vision Research Engineer & Dataset Quality Auditor  

---

## 1. Executive Purpose

This document provides an objective, scientifically rigorous evaluation matrix of public crowd and pedestrian datasets for CrowdDNA. 

The primary objective is to transition CrowdDNA from a manual-annotation-dependent pilot to a **reproducible, public-benchmark-driven validation strategy**. Each candidate dataset is systematically analyzed across its imaging modality, ground-truth granularity, geometric calibration, density regime, licensing restrictions, and exact functional role within the CrowdDNA architecture.

---

## 2. Comprehensive Dataset Evaluation Matrix

| Benchmark Dataset | Media Format | Total Volume | Resolution & Framerate | Native Ground-Truth Type | Temporal Continuity | Density Regime | Geometric Calibration | Tracking Suitability | Counting Suitability | Congestion Suitability | Licensing Terms | Recommended Role |
|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|:---|
| **MOT20** (MOTChallenge 2020) | Video (JPEG streams) | 8 sequences (8,849 train frames) | $1920 \times 1080$, 25 FPS | 2D Bounding Boxes, Person IDs, Visibility flags | **Yes** ($\Delta t = 0.04\text{ s}$) | **Extreme** (Up to 246 persons/frame) | None (Uncalibrated CCTV pixels) | **PRIMARY (Tier 1)** | **HIGH** ($N_{pred}$ vs $N_{gt}$) | **DERIVED ONLY** (Proxy via flow divergence & occupancy) | CC BY-NC-SA 3.0 (Non-commercial) | **Primary Benchmark for Dense Tracking & Flow Dynamics** |
| **PETS 2009** (Univ. of Reading) | Multi-view Video | 3+ sequences (1,500+ frames) | $768 \times 576$, 7.0 FPS | 2D/3D Boxes, Bottom-center feet, IDs | **Yes** ($\Delta t = 0.14\text{ s}$) | **Low to Medium** (3 to 45 persons/frame) | **Tsai 11-parameter XML (Metric meters)** | **PRIMARY (Tier 1)** | **HIGH** (Exact frame counts) | **CALIBRATED PROXY** (True Fruin LOS in $N/m^2$) | Academic Non-commercial (Citation required) | **Primary Benchmark for Calibrated Metric Flow & Fruin LOS** |
| **UCF-QNRF** (CRCV UCF) | Static Stills | 1,535 web images | $400 \times 400$ to $6000 \times 9000$ | Point coordinates $(x, y)$ of human heads | **None** (Disjoint photos) | **Extreme** (49 to 12,865 heads/image) | None | **UNSUITABLE** (Zero temporal continuity) | **PRIMARY (Tier 2)** (MAE, RMSE) | **UNSUITABLE** (No motion, speed, or queues) | Non-commercial research | **Secondary Benchmark for Standalone Density Regressors** |
| **ShanghaiTech Part B** | Static Stills | 716 urban surveillance stills | $768 \times 1024$ | Point coordinates $(x, y)$ of human heads | **None** (Disjoint photos) | **Medium** (9 to 578 heads/image) | None | **UNSUITABLE** (Zero temporal continuity) | **PRIMARY (Tier 2)** (MAE, RMSE) | **UNSUITABLE** (No motion or flow dynamics) | Non-commercial research | **Secondary Benchmark for Surveillance Head Counting** |
| **ShanghaiTech Part A** | Static Stills | 482 dense web images | Variable resolution | Point coordinates $(x, y)$ of human heads | **None** (Disjoint photos) | **Extreme** (33 to 3,139 heads/image) | None | **UNSUITABLE** (Zero temporal continuity) | **SECONDARY** (MAE, RMSE) | **UNSUITABLE** (No motion or flow dynamics) | Non-commercial research | **Tertiary Benchmark for Extreme Density Counting** |
| **Oxford Town Centre** | Single-view Video | 1 sequence (4,500 frames) | $1920 \times 1080$, 25 FPS | 2D Bounding Boxes, Head Points, Track IDs | **Yes** ($\Delta t = 0.04\text{ s}$) | **Low-Medium** (Up to 35 persons/frame) | Approximated ground plane | **SUPPORTING** | **HIGH** | **DERIVED ONLY** | Academic Research Only | **Supporting Benchmark for Pedestrian Tracking** |
| **CUHK / NYGC** (Grand Central) | Surveillance Video | 1 sequence (33,360 frames) | $720 \times 480$, 25 FPS | Trajectory point tracks (KLT interest points) | **Yes** ($\Delta t = 0.04\text{ s}$) | **Medium-High** (Up to 100 persons/frame) | None | **SUPPORTING** | **MODERATE** (Point trajectories) | **DERIVED ONLY** (Dominant path divergence) | Academic Research Only | **Supporting Benchmark for Macroscopic Trajectory Clust.** |

---

## 3. Disambiguation of Five Ground-Truth Targets

CrowdDNA strictly maintains scientific separation between five distinct targets. Conflating these targets introduces epistemological invalidity:

```
+----------------------------------------------------------------------------------------------------+
|                                    FIVE GROUND-TRUTH TARGETS                                      |
+------------------------------------+---------------------------------------------------------------+
| Target Type                        | Ground Truth Reality                                          |
+------------------------------------+---------------------------------------------------------------+
| 1. Pedestrian Detection            | Bounding boxes (MOT20, PETS) or head points (UCF, Shanghai).  |
| 2. Multi-Object Tracking           | Persistent identity trajectories over time (MOT20, PETS).     |
| 3. Crowd Counting & Density        | Total head count per image/frame (All datasets).              |
| 4. Video Anomaly Detection         | Outlier event bounding boxes (e.g. ShanghaiTech Campus).      |
| 5. Congestion / Fruin LOS Risk     | High density + low velocity + restricted passing.             |
|                                    | (DERIVED MEASUREMENT, NOT NATIVE GROUND TRUTH).               |
+------------------------------------+---------------------------------------------------------------+
```

### Target 1: Pedestrian Detection Ground Truth
- **Definition:** Exact spatial boundaries (bounding boxes or head points) enclosing individual humans in single frames.
- **Evaluation Metrics:** Precision, Recall, Average Precision (AP@0.50, AP@0.50:0.95), Log-Average Miss Rate (LAMR).
- **Available In:** MOT20 (bounding boxes), PETS 2009 (bounding boxes), UCF-QNRF (head points), ShanghaiTech (head points).

### Target 2: Multi-Object Tracking Ground Truth
- **Definition:** Temporal association of detections across successive video frames maintaining unique identity labels ($\text{TrackID}$).
- **Evaluation Metrics:** Multi-Object Tracking Accuracy (MOTA), Identification F1-Score (IDF1), Higher Order Tracking Accuracy (HOTA), Identity Switches (IDSW), Fragmentation (Frag).
- **Available In:** MOT20 (training sequences), PETS 2009 (`S2_L1`, `S2_L2`).
- **Completely Absent From:** UCF-QNRF, ShanghaiTech Part A/B (static photos have no temporal tracking).

### Target 3: Crowd Counting & Density Ground Truth
- **Definition:** Total integer count of active pedestrians within an image or calibrated physical region.
- **Evaluation Metrics:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Mean Absolute Percentage Error (MAPE).
- **Available In:** All candidate datasets.
- **Calibrated vs. Pixel-Area Density:**
  - In PETS 2009: Physical density $\rho = \frac{N}{\text{Area}_{m^2}}$ (true $\text{pedestrians}/m^2$).
  - In MOT20 / UCF-QNRF: Pixel density $\rho_{px} = \frac{N}{\text{Area}_{pixels}}$ (perspective-distorted proxy).

### Target 4: Video Anomaly Detection Ground Truth
- **Definition:** Spatial-temporal bounding boxes denoting unauthorized or illegal events (e.g., ShanghaiTech Campus dataset, UCSD Ped1/Ped2).
- **Key Scientific Rule:** Anomaly detection is **not** crowd congestion. A lone cyclist on a pedestrian sidewalk is an anomaly, but represents zero crowd density or congestion hazard. CrowdDNA explicitly rejects anomaly datasets as congestion benchmarks.

### Target 5: Congestion Classification & Fruin LOS (Derived Target)
- **Definition:** Macroscopic crowd state characterized by high density, reduced walking velocity, and involuntary pace matching (Fruin Levels of Service A through F).
- **Foundational Scientific Fact:** **No legitimate public dataset provides native congestion ground truth.**
- **CrowdDNA Implementation Strategy:** Congestion risk cannot be trained as a black-box supervised classification task without ground truth. Instead, it must be formulated as an **interpretable, deterministic physical indicator** computed directly from verified detection, tracking, and calibration measurements:
  $$\text{Fruin LOS} = f\left(\rho_{\text{metric}}, v_{\text{metric}}, \text{OrderParameter}\right)$$

---

## 4. Recommended Dataset Staging & Priority Strategy

To ensure efficient, structured execution, candidate datasets are assigned to three strategic tiers:

```
+----------------------------------------------------------------------------------------------------+
|                                    STRATEGIC DATASET TIERS                                         |
+------------------------------------+---------------------------------------------------------------+
| Tier                               | Benchmarks & Focus                                            |
+------------------------------------+---------------------------------------------------------------+
| TIER 1: Core Video Tracking        | - MOT20 (MOT20-02, MOT20-05, MOT20-03)                        |
|         & Motion Intelligence      | - PETS 2009 (S2_L1 already local, S2_L2 to be acquired)       |
|                                    | Focus: Detection, tracking, velocity, divergence, queues.     |
+------------------------------------+---------------------------------------------------------------+
| TIER 2: Static Crowd Counting      | - ShanghaiTech Part B (Surveillance camera counting)          |
|         & Density Estimation       | - UCF-QNRF (Extreme density head localization)                |
|                                    | Focus: Standalone density map regression (MAE, RMSE).         |
+------------------------------------+---------------------------------------------------------------+
| TIER 3: Supplementary Reference    | - Oxford Town Centre (Medium density video tracking)          |
|         (Deferred)                 | - CUHK / NYGC Grand Central (Macroscopic trajectory flow)    |
|                                    | Focus: Cross-camera generalizability testing.                |
+------------------------------------+---------------------------------------------------------------+
```

### Tier 1: Core Video Tracking & Motion Intelligence (Immediate Priority)
1. **MOT20 (`MOT20-02`, `MOT20-05`):**
   - Unrivaled density ($>200\text{ persons/frame}$).
   - Direct validation of YOLOv8 detector and IoU/ByteTrack tracker.
   - Evaluation of directional entropy, lane-locking, and velocity divergence under extreme occlusion.
2. **PETS 2009 (`S2_L1`, `S2_L2`):**
   - `S2_L1` (View 001) is already local (`data/raw/pets2009/S2_L1_View_001/`).
   - `S2_L2` (View 001) will be ingested for medium-density crossing flow.
   - Evaluates true metric speed ($m/s$), metric nearest-neighbor distance ($m$), and calibrated Fruin Level of Service.

### Tier 2: Static Crowd Counting Benchmarks (Secondary Priority)
1. **ShanghaiTech Part B:** Evaluates density estimation architectures on fixed surveillance perspectives.
2. **UCF-QNRF:** Evaluates counting robustness under extreme density ($>10,000$ heads).

### Tier 3: Supplementary Reference Datasets (Deferred)
- **Oxford Town Centre & CUHK/NYGC:** Retained as secondary cross-domain evaluation benchmarks once Tier 1 pipelines are stabilized.

---

## 5. Storage, Ingestion, and Governance Specifications

| Dataset Component | Source Archive | Archive Size | Local Staging Directory | Pre-Configured Adapter |
|:---|:---|:---:|:---|:---|
| **MOT20 Train Set** | `MOT20.zip` | 4.8 GB | `data/raw/mot20/train/` | [crowdflow_dna/dataset/adapters/mot20.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/mot20.py) |
| **PETS 2009 S2_L1** | Local Extracted | ~150 MB | `data/raw/pets2009/S2_L1_View_001/` | [crowdflow_dna/dataset/adapters/pets2009.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/pets2009.py) |
| **PETS 2009 S2_L2** | `S2_L2_View_001.tar.bz2` | ~85 MB | `data/raw/pets2009/S2_L2_View_001/` | [crowdflow_dna/dataset/adapters/pets2009.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/pets2009.py) |
| **ShanghaiTech Part B** | `ShanghaiTech.zip` | ~200 MB | `data/raw/shanghaitech/part_B/` | Adapter to be registered in M3.3 |
| **UCF-QNRF** | `UCF-QNRF_ECCV18.zip` | ~3.2 GB | `data/raw/ucf_qnrf/` | Adapter to be registered in M3.3 |

### Governance Rules:
1. **Git Exemption:** All raw images, frames, and video archives must reside in `data/raw/` (strictly excluded by `.gitignore`).
2. **Checksum Tracking:** All downloaded archives must have their SHA-256 digests computed and registered in `crowdflow_dna/dataset/registry.py` prior to extraction.
3. **Download Approval:** In accordance with the execution protocol, **no large archives will be downloaded without explicit project owner approval**.
