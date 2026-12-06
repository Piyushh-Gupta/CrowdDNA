# CrowdDNA M3 — Public Dataset Migration Research Audit

**Document ID:** `M3-AUDIT-004`  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e` (Verified read-only audit)  
**Date:** 2026-11-15  
**Auditor:** Senior Computer Vision Research Engineer, ML Architect & Dataset Quality Auditor  

---

## 1. Executive Summary & Strategic Pivot

### 1.1 Strategic Pivot Away from Manual Annotation
In Milestone M3.1, CrowdDNA established a formal double-blind annotation pilot framework designed for two independent human observers (`RATER_01` and `RATER_02`). The operational audit performed on 2026-11-15 confirmed that while the infrastructure (manifest, schemas, fail-closed validator, and isolated staging directories) is 100% technically operational, **no genuine human annotations have been gathered**. 

The project owner has made the strategic decision to **discontinue the manual annotation pilot**. The rationale for this transition is clear:
1. **Resource Feasibility:** A two-person manual pilot on 30 short windows ($1.43\text{ s}$) in a sparse concourse (PETS09-S2L1) cannot provide sufficient statistical volume, class diversity, or high-density crowd regimes necessary to advance the project.
2. **Scientific Integrity Protection:** Synthetic labels, heuristic rules, and automated model labels must never be substituted for human annotations or presented as empirical ground truth. Waiting indefinitely for external annotators stalls progress.
3. **Public Benchmark Availability:** Legitimate, peer-reviewed public research datasets already provide millions of rigorously annotated pedestrian bounding boxes, persistent track identities, optical calibration parameters, and head counts across varied crowd density regimes.

### 1.2 Non-Negotiable Scientific Guardrails
Throughout this public dataset migration, CrowdDNA adheres strictly to the following non-negotiable principles:
- **Zero Fabrication:** No synthetic labels or simulated raters will ever be created or conflated with empirical ground truth.
- **Epistemological Honesty:** Pedestrian bounding boxes provide detection and tracking ground truth; they do **not** constitute congestion, Fruin Level of Service (LOS), or crowd-crush ground truth.
- **Disjoint Splitting:** Video benchmarks must be split by sequence or physical camera, never randomly by adjacent frames, preventing catastrophic temporal leakage.
- **Physical Boundaries:** Optical surveillance video cannot measure internal crowd pressures ($>1000\text{ N/m}$) or compressive asphyxiation. Physical crush claims are permanently excluded.

---

## 2. In-Depth Dataset Investigations

Four major public research benchmarks were evaluated against CrowdDNA requirements.

```
+----------------------------------------------------------------------------------------------------+
|                                    CROWDDNA DATASET LANDSCAPE                                     |
+------------------------------------+----------------------------------+----------------------------+
|        VIDEO TRACKING & FLOW       |      METRIC WORLD GEOMETRY       |    STATIC CROWD COUNTING   |
|         (Temporal Sequences)       |     (Camera-Calibrated Plane)    |    (Static Disjoint Images)|
+------------------------------------+----------------------------------+----------------------------+
| - MOT20 (Ultra-dense tracking)     | - PETS 2009 (Tsai 11-param XML)  | - UCF-QNRF (1.25M heads)   |
|   * MOT20-02 (Transit terminal)    |   * S2_L1 (Low density, View001) | - ShanghaiTech (Part A/B)  |
|   * MOT20-03 (Night market)        |   * S2_L2 (Medium-high density)  |                            |
|   * MOT20-05 (Public square)       |                                  |                            |
+------------------------------------+----------------------------------+----------------------------+
```

---

### 2.1 MOT20 — Primary Dense Pedestrian Tracking Benchmark

- **Official Source:** MOTChallenge Benchmark (`https://motchallenge.net/data/MOT20/`)
- **Primary Publication:** Dendorfer et al., *"MOT20: A benchmark for multi object tracking in ultra-dense crowds"*, arXiv:2003.09003, 2020.
- **Licensing & Terms:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 (CC BY-NC-SA 3.0). Free for academic and non-commercial research use with citation.
- **Download Mechanism:** Direct official download archive `https://motchallenge.net/data/MOT20.zip` (4.8 GB). No restricted institutional gating or formal approval required.

#### A. Sequence Structure and Training/Test Split
The benchmark contains 8 high-resolution video sequences recorded at 25 FPS ($1920 \times 1080$):
- **Training Sequences (Ground Truth Publicly Distributed):**
  - `MOT20-01`: CVG concourse / pedestrian crossing, 429 frames ($17.16\text{ s}$).
  - `MOT20-02`: Indoor transit terminal concourse, 2,782 frames ($111.28\text{ s}$).
  - `MOT20-03`: Outdoor night market / festival street, 2,323 frames ($92.92\text{ s}$).
  - `MOT20-05`: Outdoor day public square, 3,315 frames ($132.60\text{ s}$).
  - *Total Training Frames:* 8,849 video frames.
  - *Total Training Annotations:* Over 1.4 million pedestrian bounding boxes.
- **Test Sequences (Ground Truth Withheld):**
  - `MOT20-04`, `MOT20-06`, `MOT20-07`, `MOT20-08`.
  - Ground truth is strictly withheld by the MOTChallenge evaluation server for competitive benchmark ranking.
  - **Scientific Guardrail:** Test sequences cannot be used for offline model supervision or local evaluation. CrowdDNA will evaluate strictly on the 4 official training sequences using sequence-disjoint splits.

#### B. Priority Sequences for CrowdDNA
1. **`MOT20-02` (Highest Priority — High-Density Transit Flow):**
   - *Setting:* Indoor concourse of a major transit terminal.
   - *Density:* Extreme. Average density $>130$ persons/frame; peak instantaneous count reaches **246 pedestrians in a single frame**. Over 171,940 total annotated bounding boxes.
   - *Flow Characteristics:* Symmetrical bidirectional counter-flows, intense platooning, local lane-locking, high visual occlusion ($>70\%$ occluded boxes), and dynamic bottleneck formation near platform exits.
   - *CrowdDNA Value:* Serves as the ultimate real-world testbed for dense tracking, velocity divergence, and local spatial occupancy under heavy congestion.
2. **`MOT20-05` (High Priority — Medium-to-High Day Outdoor Square):**
   - *Setting:* Daytime open public square.
   - *Density:* Up to 180 persons/frame across 3,315 frames.
   - *Flow Characteristics:* Omnidirectional flow, crossing streams, conversational clusters, varied trajectories, natural outdoor illumination.
3. **`MOT20-03` (Secondary Priority — Dynamic Low-Light Street):**
   - *Setting:* High-density festival street at night.
   - *Density:* Peak 240 persons/frame across 2,323 frames.
   - *Flow Characteristics:* Severe lighting variation, glare, reflections, and shadowing.

#### C. Annotation Schema and Quality
- **Format:** Plaintext CSV `gt/gt.txt` following standard MOTChallenge syntax:
  $$\langle\text{frame}\rangle, \langle\text{id}\rangle, \langle\text{bb\_left}\rangle, \langle\text{bb\_top}\rangle, \langle\text{bb\_width}\rangle, \langle\text{bb\_height}\rangle, \langle\text{conf}\rangle, \langle\text{class}\rangle, \langle\text{visibility}\rangle$$
- **Class Filtering:** Class `1` designates active pedestrians. Class `2` (person on vehicle), `7` (static person), `8` (distractor), and `12` (reflection) are explicitly flagged for standardized filtering.
- **Visibility:** Ground truth provides an exact visibility fraction in $[0.0, 1.0]$.

#### D. What MOT20 Does and Does NOT Provide
- **DOES PROVIDE:**
  - High-precision 2D pedestrian bounding boxes.
  - Persistent, identity-preserving trajectory track IDs across time.
  - Extreme crowd density ($>200$ persons/frame).
  - Standardized detection and tracking evaluation benchmarks (MOTA, IDF1, HOTA).
- **DOES NOT PROVIDE:**
  - Metric world-plane calibration (pixel space only).
  - Objective ground-truth congestion or Fruin LOS classifications.
  - Crowd-crush or physical pressure ground truth.

#### E. CrowdDNA Implementation Status
- The adapter [crowdflow_dna/dataset/adapters/mot20.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/mot20.py) is already implemented and verified with automated unit tests in `tests/datasets/test_dataset_adapters.py`.

---

### 2.2 PETS 2009 — Metric Calibration & Multi-Sensor Extension

- **Official Source:** University of Reading, Computational Vision Group (CVG), Prof. James Ferryman (`http://www.cvg.rdg.ac.uk/PETS2009/a.html`).
- **Licensing & Terms:** Free for non-commercial academic research. Source citation mandatory.
- **Primary Value:** Authentic, surveyed metric camera calibration connecting image pixels to ground-plane coordinates in meters.

#### A. Sequence Structure and Status
- **`S2_L1` (View 001) — ALREADY ACQUIRED & VERIFIED:**
  - Location: `data/raw/pets2009/S2_L1_View_001/` (795 frames, $768 \times 576$, 7.0 FPS).
  - Character: Low density concourse ($\approx 3\text{--}10$ pedestrians). Serves as unconstrained Free Flow baseline.
- **`S2_L2` (View 001) — TARGET FOR EXPANSION:**
  - Extent: 436 frames ($62.29\text{ s}$), 7.0 FPS.
  - Density: Medium-high density concourse ($\approx 15\text{--}40$ pedestrians).
  - Flow Dynamics: Bidirectional crossing streams, pair grouping, clear bottleneck formation, and localized deceleration. Provides natural transition from Free Flow to Impeded Flow.
- **`S2_L3` — HIGH DENSITY:**
  - Up to 45 pedestrians exhibiting dense bottleneck transit.
- **`S1` (Person Count and Density Estimation):**
  - Designed specifically for multi-view density estimation across Views 001 through 008.

#### B. Geometric Calibration Metadata
- Authentic Tsai 11-parameter camera model files (`View_001.xml` through `View_008.xml`) are already archived in `data/raw/pets2009/calibration/View_001.xml`.
- Metadata provides:
  - Intrinsic camera matrix: focal length $f$, optical center $(C_x, C_y)$, pixel aspect ratio, radial distortion coefficient $\kappa_1$.
  - Extrinsic camera pose: 3D rotation matrix $\mathbf{R}$, 3D translation vector $\mathbf{T}$, physical camera height ($z \approx 4.8\text{ m}$).
  - Ground-plane homography $\mathbf{H}$ mapping image pixel coordinates $(u, v)$ to real-world ground coordinates $(X_w, Y_w)$ in meters.
- **CrowdDNA Value:** Enables computing true physical density ($\text{pedestrians}/m^2$), real metric walking speeds ($m/s$), and genuine nearest-neighbor physical spacing ($m$).

#### C. What PETS 2009 Does and Does NOT Provide
- **DOES PROVIDE:**
  - Metric world-coordinate trajectories in meters.
  - Multi-camera synchronized views of the same physical scene.
  - True metric crowd density for calibrated Fruin Level of Service analysis.
- **DOES NOT PROVIDE:**
  - Extreme dense crowd crush regimes.
  - Pre-packaged subjective congestion labels.

#### D. CrowdDNA Implementation Status
- The adapter [crowdflow_dna/dataset/adapters/pets2009.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/pets2009.py) is implemented, supporting XML CVML ground truth, CSV tracking data, Tsai XML calibration parsing, and natural chronological image sequence streaming. Fully verified in `tests/datasets/test_dataset_adapters.py`.

---

### 2.3 UCF-QNRF — Static Extreme Crowd Counting Benchmark

- **Official Source:** Center for Research in Computer Vision (CRCV), University of Central Florida (`https://www.crcv.ucf.edu/data/ucf-qnrf/`).
- **Primary Publication:** Idrees et al., *"Composition Loss for Counting, Density Map Estimation and Localization in Dense Crowds"*, ECCV 2018.
- **Licensing & Terms:** Non-commercial academic research use only; standard academic citation terms.

#### A. Dataset Characteristics and Scale
- **Composition:** 1,535 static, high-resolution photographic images.
  - Training Set: 1,201 images.
  - Test Set: 334 images.
- **Annotation Volume:** 1,251,642 total annotated head locations (the largest static crowd counting benchmark).
- **Count Range:** From 49 to 12,865 pedestrians per image (mean: 815 persons/image; median: 425).
- **Image Resolution:** Highly variable, ranging from $400 \times 400$ to $6000 \times 9000$ pixels (mean resolution $\approx 2900 \times 2010$).

#### B. Native Ground Truth
- Annotated as single 2D point coordinates $(x, y)$ marking the center of each visible human head, stored in MATLAB `.mat` files.
- No bounding box width/height; no body extent; no temporal association.

#### C. Scientific Boundary for CrowdDNA
- **CRITICAL EVALUATION VERDICT:**
  - **SUITABLE FOR:** Benchmarking static crowd counting architectures (evaluating density map regressors via Mean Absolute Error [MAE] and Root Mean Squared Error [RMSE]).
  - **UNSUITABLE FOR:** Video tracking, velocity computation, directional divergence, temporal risk accumulation, or crowd-flow analysis. There is zero temporal continuity between images.
- **Recommended Role:** Deferred to secondary evaluation in Milestone M3.3 for standalone density-count calibration.

---

### 2.4 ShanghaiTech — Crowd Counting Benchmark (Part A & Part B)

- **Official Source:** ShanghaiTech University.
- **Primary Publication:** Zhang et al., *"Single-Image Crowd Counting via Multi-Column Convolutional Neural Network"*, CVPR 2016.
- **Licensing & Terms:** Non-commercial academic research use only.

#### A. Dataset Structure
Divided into two distinct parts:
1. **Part A (Dense Web Images):**
   - 482 images randomly downloaded from Flickr depicting dense rallies, concerts, and stadium crowds.
   - Split: 300 training images, 182 testing images.
   - Annotations: 241,677 total annotated heads.
   - Count Range: 33 to 3,139 persons per image (mean count: 501.4).
2. **Part B (Urban Surveillance Viewpoints):**
   - 716 images captured from fixed street-level surveillance cameras across commercial districts in Shanghai.
   - Split: 400 training images, 316 testing images.
   - Annotations: 88,488 total annotated heads.
   - Resolution: Fixed at $768 \times 1024$ pixels.
   - Count Range: 9 to 578 persons per image (mean count: 123.6).

#### B. Crucial Disambiguation: ShanghaiTech Part A/B vs. ShanghaiTech Campus
- **ShanghaiTech Part A/B:** Static image crowd counting benchmark (head point annotations only).
- **ShanghaiTech Campus Dataset:** Video anomaly detection dataset (13 scene cameras, 437 video clips). Annotations represent bounding boxes around abnormal events (e.g. bicyclists on footpaths, fighting, chasing). **Neither dataset provides crowd congestion ground truth.**

#### C. Scientific Boundary for CrowdDNA
- **Part B** is useful for testing head-count regressors on surveillance-perspective imagery.
- Like UCF-QNRF, it lacks video continuity and cannot support temporal tracking or velocity feature extraction.

---

## 3. Comprehensive Dataset Comparison Matrix

| Evaluation Dimension | MOT20 (Primary Video) | PETS 2009 (Calibrated Video) | UCF-QNRF (Static Count) | ShanghaiTech Part B (Static Count) |
|:---|:---|:---|:---|:---|
| **Media Format** | Synchronous 25 FPS Video | Synchronous 7 FPS Video | Static Still Images | Static Still Images |
| **Available Training Scale** | 4 sequences (8,849 frames) | 3+ sequences (1,500+ frames) | 1,201 images | 400 images |
| **Crowd Density Regime** | Extreme ($>200\text{ persons/frame}$) | Low-to-Medium ($3\text{--}45\text{ persons}$) | Extreme ($50\text{--}12,000\text{ persons}$) | Medium ($10\text{--}500\text{ persons}$) |
| **Native Ground Truth** | 2D Bounding Boxes + Track IDs | 2D/3D Boxes + Foot Points | 2D Head Points ($x, y$) | 2D Head Points ($x, y$) |
| **Temporal Continuity** | **Yes** ($\Delta t = 0.04\text{ s}$) | **Yes** ($\Delta t = 0.14\text{ s}$) | **None** (Independent stills) | **None** (Independent stills) |
| **Camera Calibration** | None (Pixel coordinate space) | **Tsai 11-param XML (Meters)** | None | None |
| **Detection Evaluation** | Precision, Recall, AP | Precision, Recall | Localization F1 only | Localization F1 only |
| **Tracking Evaluation** | MOTA, IDF1, HOTA, ID Switches | MOTA, IDF1, Trajectory Error | **Not Applicable** | **Not Applicable** |
| **Counting Evaluation** | Direct Count ($N_{pred}$ vs $N_{gt}$) | Direct Count ($N_{pred}$ vs $N_{gt}$) | MAE, RMSE | MAE, RMSE |
| **Physical Density ($N/m^2$)** | Approximated via pixel area | **Exact Ground-Plane Metric** | Approximated | Approximated |
| **Velocity & Flow Dynamics** | **Yes** (Pixel speed, divergence) | **Yes** (Metric $m/s$, heading) | **Impossible** | **Impossible** |
| **Congestion Target** | Derived empirical indicator | Calibrated Fruin LOS indicator | Density count only | Density count only |
| **Recommended Role** | **Core Tracking & Dense Flow** | **Calibrated Metric Reference** | **Secondary Static Baseline** | **Secondary Surveillance Baseline** |

---

## 4. Epistemological Disambiguation of Ground-Truth Targets

CrowdDNA strictly enforces clear separation between five distinct ground-truth targets. Conflating these targets compromises scientific validity:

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

1. **Detection Ground Truth:** Verifies whether a vision model locates pedestrians.
2. **Tracking Ground Truth:** Verifies whether identities are preserved without ID switches.
3. **Crowd-Count Ground Truth:** Verifies scalar head count estimation.
4. **Anomaly Ground Truth:** Identifies rule violations (e.g. unauthorized vehicles). Anomalies are **not** crowd congestion.
5. **Congestion Ground Truth:** Congestion is a macroscopic state defined by density, velocity, and freedom to maneuver (Fruin 1971). **No public dataset provides subjective congestion labels.** Congestion risk must be computed as a **transparent, derived physical indicator** from verified detection, tracking, and calibration measurements, never fabricated as artificial supervised labels.

---

## 5. Existing CrowdDNA Architecture Audit

The CrowdDNA codebase was audited to determine which components can be directly reused, which require adaptation, and which should be preserved for reference:

| Architectural Component | Source Location | Audit Verdict & Reusability |
|:---|:---|:---|
| **MOT20 Adapter** | `crowdflow_dna/dataset/adapters/mot20.py` | **100% REUSABLE**. Parses `gt.txt`, extracts frame images, handles track IDs and visibility flags. Verified by tests. |
| **PETS 2009 Adapter** | `crowdflow_dna/dataset/adapters/pets2009.py` | **100% REUSABLE**. Parses XML/CSV tracking, extracts JPEGs, parses Tsai XML calibration. Verified by tests. |
| **Dataset Schemas & Registry** | `crowdflow_dna/dataset/schemas.py`, `registry.py` | **100% REUSABLE**. Provides standardized `BoundingBox`, `FrameAnnotationDTO`, `DatasetManifest`, and SHA-256 integrity hashing. |
| **YOLOv8 Pedestrian Detector** | `crowdflow_dna/detection/detector.py` | **100% REUSABLE**. YOLOv8 wrapper producing standardized bounding boxes. Ready for MOT20 detection benchmark. |
| **IoU/ByteTrack Tracker** | `crowdflow_dna/tracking/tracker.py` | **100% REUSABLE**. Pure numpy/scipy linear sum assignment tracker. Ready for MOT20 MOTA/IDF1 benchmarking. |
| **Macroscopic Feature Extractor** | `crowdflow_dna/features/m3_feature_extractor.py` | **100% REUSABLE**. Extracts 12D temporal window features (count, density, speed, variance, order parameter, divergence). |
| **Geometric Calibration Subsystem** | `crowdflow_dna/calibration/` | **100% REUSABLE**. Homography, vanishing point geometry, height priors, and Tsai XML camera models. |
| **Data Leakage Prevention** | `crowdflow_dna/evaluation/leakage.py` | **100% REUSABLE**. Enforces sequence-level disjoint splits and temporal buffer gaps. |
| **Statistical Testing Subsystem** | `crowdflow_dna/evaluation/statistical_tests.py` | **100% REUSABLE**. BlockBootstrapper, Expected Calibration Error (ECE), and Subsampled McNemar tests. |
| **End-to-End Pipeline** | `crowdflow_dna/pipeline.py` | **100% REUSABLE**. Ingestion $\rightarrow$ Detection $\rightarrow$ Tracking $\rightarrow$ Feature Extraction $\rightarrow$ Rendering. |
| **REST API & Frontend Dashboard** | `crowdflow_dna/api/`, `frontend/` | **100% REUSABLE**. Asynchronous job execution, timeline visualization, and region risk breakdown. |
| **M3.1 Annotation Workflow** | `crowdflow_dna/annotation/`, `scripts/` | **PRESERVED AS ARCHIVAL INFRASTRUCTURE**. Intact and verified, but bypassed in favor of public datasets. |

---

## 6. Scientific Safeguards & Data Leakage Prevention

To ensure all future public dataset evaluations are scientifically defensible:
1. **Sequence-Disjoint Splits:** Training and evaluation will never be split randomly across frames. Evaluation will occur on held-out physical sequences (e.g. train on `MOT20-01` and `MOT20-05`; evaluate on `MOT20-02`).
2. **Temporal Buffer Isolation:** When evaluating within a sequence, minimum $30\text{ s}$ temporal isolation buffers are enforced by `crowdflow_dna/evaluation/leakage.py`.
3. **No Withheld Test Set Evaluation:** Official test sequences (`MOT20-04`, etc.) will not be used for local evaluation because ground truth is withheld.
4. **Calibration Transparency:** All spatial measurements will explicitly state whether they are pixel-derived (uncalibrated MOT20) or ground-plane metric (calibrated PETS 2009).
5. **Clear Indicator Taxonomy:** All outputs will be labeled as:
   - `MEASURED`: Bounding boxes, track IDs, raw counts.
   - `DERIVED_INDICATOR`: Calibrated speed, velocity divergence, Fruin LOS density proxy.
   - `PREDICTIVE_MODEL`: Machine learning outputs (only when ground-truth targets exist).
