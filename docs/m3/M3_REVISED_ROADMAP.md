# CrowdDNA M3 — Revised Engineering & Scientific Roadmap
## Public-Dataset-Driven Research, Tracking & Movement Intelligence

**Document ID:** `M3-ROADMAP-002`  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e` (Verified read-only audit)  
**Date:** 2026-11-15  
**Author:** Senior ML Research Engineer & Technical Project Manager  

---

## 1. Scientific Principles & Transition Strategy

### 1.1 From Manual Pilot to Peer-Reviewed Public Benchmarks
Milestone M3.1 established a rigorous double-blind manual annotation infrastructure. However, following the project owner's decision to discontinue the two-person manual annotation campaign, CrowdDNA pivots to **public research benchmark datasets** (MOT20 and PETS 2009).

This transition replaces a small-scale, unvalidated manual pilot ($N=30$ sparse windows) with **standardized, reproducible, peer-reviewed datasets** containing:
- Millions of pedestrian detection bounding boxes.
- Thousands of continuous ground-truth identity trajectories across varying crowd densities.
- Surveyed 3D camera calibration parameters linking video pixels to physical ground-plane meters.

### 1.2 Non-Negotiable Methodological Safeguards
1. **Never Manufacture Missing Target Labels:** Congestion labels do not exist in public tracking datasets. CrowdDNA will not invent synthetic pseudo-labels or claim supervised congestion classification without legitimate independent ground truth.
2. **Disjoint Sequence-Level Splits:** Training and evaluation will occur on distinct physical sequences (e.g. train on `MOT20-01` and `MOT20-05`; evaluate on `MOT20-02`), preventing temporal autocorrelation leakage.
3. **No Inference of Internal Crowd Crush Pressure:** Optical video cameras cannot measure physical crowd pressure ($>1000\text{ N/m}$) or compressive asphyxiation. Such claims are permanently excluded.
4. **Transparent Indication Hierarchy:** All outputs are strictly demarcated:
   - `MEASURED`: Bounding boxes, persistent track IDs, head counts.
   - `DERIVED_INDICATOR`: Calibrated walking velocity, velocity divergence, Fruin LOS density proxy.
   - `PREDICTIVE_MODEL`: Machine learning predictions (only deployed if genuine target labels exist).

---

## 2. Revised Multi-Stage Execution Roadmap

```
+----------------------------------------------------------------------------------------------------+
|                                    M3 REVISED EXECUTION PHASES                                     |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  [ M3.1: Public Dataset Foundation ]                                                               |
|    - Acquire MOT20 & PETS 2009 (S2_L2)                                                             |
|    - Verify licenses, SHA-256 integrity, and adapter ingestion                                     |
|    - Establish sequence-disjoint splits                                                            |
|                                     |                                                              |
|                                     v                                                              |
|  [ M3.2: Detection & Tracking Evaluation ]                                                         |
|    - Benchmark YOLOv8 detector (Precision, Recall, AP@0.50)                                       |
|    - Benchmark IoU/ByteTracker (MOTA, IDF1, HOTA, ID Switches)                                     |
|    - Disjoint sequence evaluation on MOT20-02 & PETS 2009                                          |
|                                     |                                                              |
|                                     v                                                              |
|  [ M3.3: Crowd Counting & Movement Intelligence ]                                                  |
|    - Evaluate crowd counting (MAE, RMSE)                                                           |
|    - Calibrated physical density (N/m²) on PETS 2009                                               |
|    - Trajectory extraction, velocity fields, and flow divergence                                   |
|                                     |                                                              |
|                                     v                                                              |
|  [ M3.4: Interpretable Risk & Flow Indicators ]                                                    |
|    - Calibrated Fruin Level of Service (LOS A through F)                                           |
|    - Directional conflict & lane-locking divergence index                                          |
|    - Bottleneck queue formation & dwell-time indicators                                            |
|                                     |                                                              |
|                                     v                                                              |
|  [ M3.5: Predictive Modelling (CONDITIONAL GATE) ]                                                 |
|    - Proceed ONLY if defensible, independently labeled ground truth is established                 |
|    - Otherwise, declare M3.4 interpretable indicators as the production baseline                   |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

---

### Phase M3.1 — Public Dataset Foundation (Immediate Milestone)

**Objective:** Secure, verify, and ingest official public research datasets into CrowdDNA's standardized dataset registry.

**Scope of Work:**
1. **Target Datasets for Ingestion:**
   - **MOT20 (Train Set):** Download official `MOT20.zip` (4.8 GB), verify SHA-256 digest, extract training sequences (`MOT20-01`, `MOT20-02`, `MOT20-03`, `MOT20-05`) to `data/raw/mot20/train/`.
   - **PETS 2009 Extension:** Acquire `S2_L2` View 001 (medium-high density crossing), verify SHA-256 digest, extract to `data/raw/pets2009/S2_L2_View_001/`. Retain existing `S2_L1` and Tsai calibration XML.
2. **Adapter & Ingestion Verification:**
   - Execute [crowdflow_dna/dataset/adapters/mot20.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/mot20.py) across all 4 training sequences.
   - Execute [crowdflow_dna/dataset/adapters/pets2009.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/dataset/adapters/pets2009.py) across `S2_L1` and `S2_L2`.
   - Verify that natural frame sorting, bounding box coordinate normalization, track ID extraction, and Tsai calibration metadata map into standardized `FrameAnnotationDTO` and `DatasetManifest`.
3. **Sequence-Disjoint Split Configuration:**
   - Formalize split manifests:
     - `Train / Tuning Set`: `MOT20-01`, `MOT20-05` (5,744 frames total).
     - `Primary Evaluation Benchmark`: `MOT20-02` (2,782 frames, extreme transit concourse).
     - `Secondary Low-Light Benchmark`: `MOT20-03` (2,323 frames, night market).
     - `Calibrated Metric Ground-Plane Benchmark`: PETS 2009 `S2_L1` and `S2_L2`.
4. **Preservation:** Preserve M3.1 manual annotation files (`pilot_assignment_manifest.json`, templates, instructions) as historical reference artifacts.

**Deliverables:**
- Dataset acquisition and integrity verification report (`docs/m3/M3_1_PUBLIC_DATASET_ACQUISITION_REPORT.md`).
- Automated tests verifying multi-sequence MOT20 and PETS 2009 ingestion.

---

### Phase M3.2 — Pedestrian Detection & Tracking Evaluation

**Objective:** Benchmark CrowdDNA's existing computer vision perception layer (YOLOv8 detector and IoU/ByteTrack tracker) against genuine public ground-truth annotations.

**Scope of Work:**
1. **Detection Performance Benchmarking:**
   - Evaluate `crowdflow_dna/detection/detector.py` against `MOT20-02` and `PETS 2009` ground-truth bounding boxes.
   - Standardized Metrics:
     - Precision, Recall, and F1-Score at $\text{IoU} \ge 0.50$.
     - Average Precision ($\text{AP}@0.50$ and $\text{AP}@[0.50:0.95]$).
     - False Positives per Image (FPPI) and Miss Rate.
   - Breakdown by occlusion level (using MOT20 visibility scores $[0.0\text{--}0.3]$, $[0.3\text{--}0.7]$, $[0.7\text{--}1.0]$).
2. **Multi-Object Tracking Benchmarking:**
   - Evaluate `crowdflow_dna/tracking/tracker.py` against `MOT20-02` ground-truth tracks.
   - Standardized Metrics:
     - Multi-Object Tracking Accuracy ($\text{MOTA}$).
     - Identification F1-Score ($\text{IDF1}$).
     - Higher Order Tracking Accuracy ($\text{HOTA}$).
     - Identity Switches ($\text{IDSW}$) and Trajectory Fragmentation ($\text{Frag}$).
     - Mostly Tracked ($\text{MT}$) and Mostly Lost ($\text{ML}$) trajectory percentages.
3. **Disjoint Cross-Camera Evaluation:**
   - Evaluate tracking stability on `MOT20-02` using detector configurations tuned strictly on `MOT20-05` and `MOT20-01`, ensuring zero data leakage.

**Deliverables:**
- Detection and tracking benchmark report (`docs/m3/M3_2_PERCEPTION_BENCHMARK_REPORT.md`).
- Standardized evaluation script compatible with MOTChallenge evaluation protocols.

---

### Phase M3.3 — Crowd Counting & Movement Intelligence

**Objective:** Evaluate macroscopic crowd counting accuracy and extract empirical movement features supported by genuine trajectory annotations.

**Scope of Work:**
1. **Crowd Counting Evaluation:**
   - Compare tracker instantaneous count ($N_{pred}$) against ground-truth active count ($N_{gt}$) frame-by-frame across `MOT20-02` (counts from 100 to 246) and `PETS 2009` (counts from 3 to 45).
   - Standardized Metrics:
     $$\text{MAE} = \frac{1}{T} \sum_{t=1}^{T} |N_{pred, t} - N_{gt, t}|, \quad \text{RMSE} = \sqrt{\frac{1}{T} \sum_{t=1}^{T} (N_{pred, t} - N_{gt, t})^2}$$
2. **Calibrated Physical Density ($N/m^2$):**
   - On calibrated PETS 2009 (`S2_L1` and `S2_L2`), apply the Tsai homography to project pedestrian foot points onto the physical ground plane.
   - Compute true physical crowd density $\rho_{\text{metric}} = \frac{N}{\text{Concourse Area } (m^2)}$ and localized Voronoi density.
3. **Movement Feature Extraction:**
   - Execute `crowdflow_dna/features/m3_feature_extractor.py` to extract 12D temporal sliding window vectors:
     - Pedestrian speed ($m/s$ on PETS; $px/s$ on MOT20).
     - Velocity variance and acceleration.
     - Flow order parameter (directional polarization): $\Phi = \frac{1}{N} \left|\sum_{i=1}^{N} \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|}\right|$.
     - Velocity divergence and spatial occupancy heatmaps.

**Deliverables:**
- Crowd counting and movement intelligence report (`docs/m3/M3_3_MOVEMENT_INTELLIGENCE_REPORT.md`).
- Validated feature extraction pipeline producing versioned tabular features.

---

### Phase M3.4 — Interpretable Risk & Flow Indicators

**Objective:** Formulate transparent, deterministic crowd-flow and congestion indicators derived from verified physical measurements, eliminating black-box opacity.

**Scope of Work:**
1. **Calibrated Fruin Level of Service (LOS):**
   - On calibrated video (PETS 2009), map physical density and walking velocity directly into established Fruin pedestrian engineering standards (Fruin 1971):
     - **LOS A–B (Free Flow):** $\rho < 0.43\text{ p/m}^2$, $v \ge 1.30\text{ m/s}$.
     - **LOS C–D (Impeded Flow):** $0.43 \le \rho < 1.08\text{ p/m}^2$, $v \approx 0.8\text{--}1.2\text{ m/s}$. Passing requires steering detours.
     - **LOS E (Dense Constrained Flow):** $1.08 \le \rho < 2.17\text{ p/m}^2$, $v \approx 0.4\text{--}0.8\text{ m/s}$. Involuntary pace matching, shuffle gait.
     - **LOS F (Queue / Bottleneck Breakdown):** $\rho \ge 2.17\text{ p/m}^2$, $v \approx 0.0\text{--}0.3\text{ m/s}$. Stationary waiting lines, stop-and-go waves.
2. **Directional Conflict & Counter-Flow Index:**
   - In uncalibrated high-density video (MOT20-02), compute the counter-flow divergence index measuring bidirectional friction between opposing streams.
3. **Bottleneck Queue Dwell-Time:**
   - Measure persistent low-velocity cluster dwell times to flag emerging choke points.
4. **API and Frontend Dashboard Integration:**
   - Update `crowdflow_dna/api/` and `frontend/` to display:
     - Verified instantaneous pedestrian count with confidence intervals.
     - Dominant flow state (Fruin LOS proxy) with explicit "DERIVED INDICATOR" attribution.
     - Spatial density heatmap and velocity vector overlays.
     - Strict display rules: zero false confidence scores; zero claims of crush pressure.

**Deliverables:**
- Interpretable risk indicator specification (`docs/m3/M3_4_INTERPRETABLE_RISK_INDICATORS.md`).
- Production-ready pipeline and frontend integration.

---

### Phase M3.5 — Predictive Modelling (CONDITIONAL SCIENTIFIC GATE)

> [!CAUTION]
> **CONDITIONAL GATE REQUIREMENT:**
> Supervised machine learning models (e.g. TCN, Graph Neural Networks, XGBoost) require **legitimate, independent target ground truth**. 
> - If an independent benchmark with validated crowd congestion labels becomes available, proceed with Phase M3.5 supervised training.
> - If no independent ground truth exists, **Phase M3.5 supervised model training will NOT be executed**. Instead, the deterministic, calibrated physical indicators from M3.4 will be declared the definitive production solution.
> - Under no circumstances will CrowdDNA train a model on synthetic or heuristic pseudo-labels and claim real-world predictive validity.

---

## 3. Remaining Technical & Scientific Blockers

1. **Dataset Download Approval Required:** MOT20 (4.8 GB) and PETS 2009 S2_L2 (~85 MB) must be approved for acquisition by the project owner.
2. **GPU Memory for Dense Batching:** `MOT20-02` contains up to 246 persons per frame. Running high-resolution ($1920 \times 1080$) batched inference with YOLOv8 requires at least 6 GB of VRAM or careful CPU batch tiling.
3. **Absence of Native Congestion Ground Truth:** Acknowledged and resolved by pivoting to interpretable physical indicators (Fruin LOS) rather than unsupportable black-box classification.

---

## 4. Key Decisions Requiring Project Owner Approval

The project owner is requested to review and approve the following operational decisions:

- [ ] **Decision 1: Formally Approve M3 Public Dataset Strategy**  
  Confirm discontinuation of manual rater pilot and approve transition to MOT20 and PETS 2009.
- [ ] **Decision 2: Authorize MOT20 and PETS 2009 S2_L2 Download**  
  Grant permission to download official archives (`MOT20.zip` [4.8 GB] and `S2_L2` [~85 MB]) into gitignored `data/raw/`.
- [ ] **Decision 3: Endorse Phase M3.2 Perception Evaluation Plan**  
  Authorize benchmarking the existing YOLOv8 detector and tracker against MOT20-02 using official MOTA/IDF1 metrics.
