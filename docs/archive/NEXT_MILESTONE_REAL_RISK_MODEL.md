# Milestone M2 — Real Risk Intelligence & Model Validation Architecture Specification

> **Historical record:** this document describes a previous project baseline. For current project status and plans, see [project status](../project/PROJECT_STATUS.md) and [roadmap](../project/ROADMAP.md). Do not use historic deployment or validation statements as current release claims.

## Document Metadata
- **Document Version**: 2.0.0 (Evidence-Based Architecture Review)
- **Status**: Authoritative Milestone Specification
- **Repository**: `Piyushh-Gupta/CrowdDNA`
- **Target Branch**: `research/m2-risk-model-planning` (Base: `develop` at `a557941`)
- **Author**: Lead Software Architect & Machine Learning Systems Lead

---

## 1. Executive Summary

- `[Verified repository fact]` CrowdDNA has successfully implemented and verified its end-to-end vision, asynchronous processing, and UI pipeline across PR #106 (Core API & Python SDK) and PR #107 (Frontend Dashboard & Video Streaming Backend), with 604 backend tests passing, 9 skipped, and 44 frontend tests passing.
- `[Verified repository fact]` In the current production branch, `CrowdFlowPipeline` operates in **dummy mode** when `CROWDDNA_MODEL_PATH` is unset. Bounding boxes and Kalman tracks are rendered, but no risk predictions are generated (`predictions: []`), causing the frontend dashboard to default to an unverified "100% Safe" state.
- `[Engineering recommendation]` **Milestone M2** is the machine learning transition milestone designed to replace dummy outputs with genuine, validated crowd flow and congestion risk intelligence.
- `[Engineering recommendation]` **Crucial Scientific Distinction**: Crowd congestion detection is **not** equivalent to crowd-crush prediction. Public surveillance video from single camera angles processed via bounding-box detectors (YOLOv8) cannot measure physical compressive forces, internal crowd pressure, or biomechanical asphyxiation risk. Milestone M2 explicitly scopes its target to **macroscopic crowd congestion, flow disruption, and short-term density escalation**, rejecting speculative claims regarding lethal crush forecasting.
- `[Engineering recommendation]` Milestone M2 adopts a **Baseline-First** engineering strategy:
  1. A physics-grounded, zero-training **Fruin Level of Service (LOS) Rule-Based Baseline** is established first.
  2. A **Feature-Engineered ML Baseline (Random Forest / LightGBM)** is developed to benchmark spatial-temporal summary statistics.
  3. The complex deep learning architecture (**GATv2 + GRU**) is deployed only if it demonstrates statistically significant superiority over the simpler baselines on held-out real-world crowd video clips.

---

## 2. Verified Current Architecture & Pipeline Dataflow

Every stage of the CrowdDNA pipeline was inspected in repository code:

```mermaid
flowchart TD
    VideoInput["Input Video File (.mp4/.avi)"] --> VideoIngestor["VideoIngestor (FFmpeg streaming pipe)"]
    VideoIngestor --> Detector["Yolov8Detector (Ultralytics yolov8n.pt)"]
    Detector --> Tracker["ByteTracker (Kalman Filter + Hungarian Matching)"]
    Tracker --> Calibrator{"Metric Ground-Plane Calibrated?"}
    Calibrator -- "Yes" --> MetricTrans["MetricCalibrator (Homography H: meters, m/s)"]
    Calibrator -- "No" --> NormTrans["Normalized Pixels (x/W, y/H)"]
    MetricTrans --> GraphBuilder["GraphBuilder (Proximity Radius: 2.0m)"]
    NormTrans --> GraphBuilder
    GraphBuilder --> SeqBuffer["SequenceBuffer (Sliding Window: W=10 frames)"]
    SeqBuffer --> ModelSwitch{"CROWDDNA_MODEL_PATH Provided?"}
    ModelSwitch -- "No (Current Production Default)" --> DummyMode["Dummy Output: predictions = []"]
    ModelSwitch -- "Yes (M2 Target)" --> InfRuntime["InferenceRuntime (TorchScript / ONNX)"]
    InfRuntime --> SceneLogits["Scene Logits (3 Classes: Safe, Congesting, Critical)"]
    SceneLogits --> Broadcast["_result_to_predictions (Broadcast to all TrackItems)"]
    Broadcast --> Annotator["FrameAnnotator (OpenCV BGR Bounding Boxes & Text)"]
    DummyMode --> Annotator
    Annotator --> Encoder["FFmpeg H.264 Video Subprocess"]
    Annotator --> Timeline["TimelineBuilder (Accumulates TimelineEntry list)"]
    Timeline --> API["InferenceService -> InferenceResultDTO"]
    API --> Frontend["React Dashboard (RiskTimeline & OutputVideoCard)"]
```

### Component Audit Matrix
- `[Verified repository fact]` **Input Video Representation**: Handled by [`crowdflow_dna/ingestion/video_loader.py:VideoIngestor`](../../crowdflow_dna/ingestion/video_loader.py#L38). Decodes BGR24 frames via FFmpeg pipe (`image2pipe`). Verified in tests.
- `[Verified repository fact]` **Detection Outputs**: Handled by [`crowdflow_dna/detection/detector.py:Yolov8Detector`](../../crowdflow_dna/detection/detector.py#L25). Emits `List[DetectionItem]` with bounding box `(x1, y1, x2, y2)` and confidence. Verified in tests.
- `[Verified repository fact]` **Tracking Outputs**: Handled by [`crowdflow_dna/tracking/tracker.py:ByteTracker`](../../crowdflow_dna/tracking/tracker.py#L30). Associates detections into `List[TrackItem]` with persistent `track_id`, centroid, and frame-to-frame velocity. Verified in tests.
- `[Verified repository fact]` **Graph Construction**: Handled by [`crowdflow_dna/graph/graph_builder.py:GraphBuilder`](../../crowdflow_dna/graph/graph_builder.py#L44). Constructs undirected proximity graphs where agents within Euclidean distance $r \le 2.0\text{ m}$ share an edge. Node features $(N, 5): [x, y, v_x, v_y, \text{speed}]$, edge features $(E, 4): [dx, dy, \text{distance}, \text{rel\_speed}]$. Verified in tests.
- `[Verified repository fact]` **Temporal Buffering**: Handled by [`crowdflow_dna/inference/sequence_buffer.py:SequenceBuffer`](../../crowdflow_dna/inference/sequence_buffer.py#L52). Accumulates sliding window of $W=10$ frames (`_WINDOW_SIZE = 10`), concatenating into `TensorBatch(x, edge_index, edge_attr, batch, seq_lengths=[10])`. Verified in tests.
- `[Verified repository fact]` **Model Architecture**: Defined in [`crowdflow_dna/model/gat_model.py:CrowdDNAGAT`](../../crowdflow_dna/model/gat_model.py#L65) and [`crowdflow_dna/model/temporal_encoder.py:TemporalEncoder`](../../crowdflow_dna/model/temporal_encoder.py#L60). GATv2 layers extract node features, `global_mean_pool(x, batch)` reduces each frame to 64D vector, and GRU encodes sequence into 3-class logits. Verified structurally, but unverified on real crowd dynamics.
- `[Verified repository fact]` **Model Output Semantics**: In [`crowdflow_dna/pipeline.py:_result_to_predictions`](../../crowdflow_dna/pipeline.py#L607), the model emits a **single scene-level prediction** (`predicted_class`). This scene label is broadcast to every active `TrackItem` in the frame (`region_id = track_id`). The current architecture is **scene classification**, not localized or individual pedestrian risk prediction.
- `[Verified repository fact]` **Runtime Inference**: Handled by [`crowdflow_dna/inference/runtime.py:InferenceRuntime`](../../crowdflow_dna/inference/runtime.py#L145). Backends for TorchScript (`.pt`) and ONNX Runtime (`.onnx`) are verified. When `model_path` is omitted, defaults to dummy mode (`predictions = []`).
- `[Verified repository fact]` **API & Visualization**: Handled by FastAPI [`crowdflow_dna/api/services/inference_service.py`](../../crowdflow_dna/api/services/inference_service.py#L125) and React [`frontend/src/features/dashboard/components/RiskTimeline.tsx`](../../frontend/src/features/dashboard/components/RiskTimeline.tsx#L12). In dummy mode, absence of predictions causes `getFrameRisk()` to return "Safe" for every frame.

---

## 3. Exact Prediction Problem Definition

### 3.1 Candidate Prediction Tasks Evaluation

| Candidate Task | Input Features | Target & Output Format | Prediction Horizon | Required Labels | Technical Feasibility | Operational Value |
|----------------|----------------|------------------------|--------------------|-----------------|-----------------------|-------------------|
| **1. Current Crowd Congestion State** | Calibrated tracking positions $(x, y)$, velocities $(v_x, v_y)$, graph density | 3-Class Discrete State: `Safe` (Free Flow), `Congesting` (Impeded), `Severe Gridlock` | Immediate window ($T = 0$) | Video clip or window-level congestion classification | **High** (Direct fit for current pipeline) | **High** (Real-time operations, situational awareness) |
| **2. Short-Term Congestion Escalation** | Temporal velocity gradients $\Delta \vec{v}/\Delta t$, influx rate, spatial density rate $\Delta \rho/\Delta t$ | Binary or Continuous: $\Delta \text{Risk}_{T+\Delta t} \in [0, 1]$ or Expected Time to Congestion | Forward horizon ($\Delta t = 3\text{--}10\text{ s}$) | Transition boundary timestamps | **Medium** (Requires forward-looking temporal supervision) | **Very High** (Early warning before bottlenecks form) |
| **3. Continuous Crowd Density Estimation** | Bounding box counts, ground-plane Voronoi areas, metric projection | Scalar: Pedestrians per square meter ($\text{ped}/m^2$) | Immediate frame ($T = 0$) | Point-head counts or ground-plane bounding boxes | **High** (Can be derived kinematically without deep learning) | **High** (Objective physical metric) |
| **4. Flow Anomaly Detection** | Trajectory direction vectors, cosine divergence, speed variance | Binary Anomaly Score: $S_{\text{anom}} \in [0, 1]$ per frame | Immediate window ($T = 0$) | Temporal onset of sudden dispersion / panic fleeing | **Medium** (Subject to tracking noise under occlusions) | **Medium** (Evacuation / panic detection) |
| **5. Dangerous Crowd Compression / Crush** | Internal crowd compressive force ($N/m$), 3D body contact deformation | Physical crush hazard index or asphyxiation risk | Immediate ($T = 0$) | Physical pressure sensor data / verified disaster records | **UNFEASIBLE** with monocular 2D vision | **Invalid / Dangerously Speculative** |

### 3.2 Recommended Initial Target for Milestone M2

- `[Engineering recommendation]` **Primary Prediction Target**: **Macroscopic Crowd Congestion State & Short-Term Escalation (Level of Service Regime)**.
  - The model shall classify the crowd into three standardized operational regimes based on established pedestrian dynamics standards (Fruin's Level of Service, 1971):
    1. **Level A–C (Free Flow / Safe)**: Normal walking speeds ($v > 1.2\text{ m/s}$), low density ($\rho < 0.7\text{ ped}/m^2$), unconstrained path selection.
    2. **Level D–E (Impeded Flow / Congesting)**: Reduced speeds ($0.4 \le v \le 1.2\text{ m/s}$), moderate density ($0.7 \le \rho < 2.0\text{ ped}/m^2$), frequent passing maneuvers, noticeable directional turbulence.
    3. **Level F (Gridlock / High Congestion)**: Stop-and-go walking ($v < 0.4\text{ m/s}$), high density ($\rho \ge 2.0\text{ ped}/m^2$), flow breakdown, risk of localized compression.
  - In addition, the pipeline shall expose the continuous physical metrics: **Estimated Density ($\text{ped}/m^2$)** and **Mean Flow Speed ($m/s$)** alongside class probabilities.
- `[Engineering recommendation]` **Explicit Scientific Boundary**:
  CrowdDNA explicitly acknowledges that **2D optical tracking cannot measure crowd-crush forces**. M2 claims will strictly use the terminology **"Severe Congestion / Flow Gridlock"** rather than "Crush Hazard" or "Stampede Precursor".

---

## 4. Existing Capabilities, Gaps & Architectural Discrepancies

### 4.1 Verified Working Capabilities
1. Fast streaming frame decoding via FFmpeg without accumulating frames in memory.
2. Robust YOLOv8n object detection identifying pedestrians at $>30\text{ fps}$ on GPU and $\approx 15\text{ fps}$ on CPU.
3. Metric ground-plane calibration via homography ($H$) converting pixel bounding boxes to physical metric coordinates.
4. Tensor-native deployment model export (`CrowdDNADeploymentModel`) enabling ONNX runtime execution without PyG dependencies.
5. Asynchronous job management and browser-compatible H.264 video streaming.

### 4.2 Critical Architectural Discrepancies Discovered

1. **Window Size Mismatch Between Training and Runtime**:
   - `[Verified repository fact]` In [`training/simulate_data.py`](../../training/simulate_data.py#L50) and [`configs/default.yaml`](../../configs/default.yaml#L50), simulation trajectories are generated with fixed length `num_timesteps: 300` ($T=300$ frames).
   - `[Verified repository fact]` In [`crowdflow_dna/graph/sequence_dataset.py`](../../crowdflow_dna/graph/sequence_dataset.py#L98), `SequenceGraphDataset` feeds all 300 frames of a trajectory into `CrowdDNAModel`.
   - `[Verified repository fact]` In [`crowdflow_dna/pipeline.py`](../../crowdflow_dna/pipeline.py#L87) and [`crowdflow_dna/inference/sequence_buffer.py`](../../crowdflow_dna/inference/sequence_buffer.py#L71), the sliding window is hardcoded to $W=10$ frames (`_WINDOW_SIZE = 10`).
   - `[Engineering recommendation]` A model trained exclusively on 300-timestep sequences with a 2-layer GRU cannot be reliably evaluated on a 10-timestep sliding window at inference time without severe temporal distribution shift. Training must use sliding windows matching the inference window size ($W = 10\text{--}15$ frames).

2. **Training Label Circularity in Synthetic Pipeline**:
   - `[Verified repository fact]` In [`training/simulate_data.py:AutoLabeler`](../../training/simulate_data.py#L752), labels are generated using hardcoded thresholds on `mean_local_density` (2.0m proximity) and `mean_speed`.
   - `[Verified repository fact]` In [`crowdflow_dna/graph/graph_builder.py`](../../crowdflow_dna/graph/graph_builder.py#L80), the exact same positions, velocities, and 2.0m proximity radius are used to construct node and edge features.
   - `[Verified repository fact]` In [`crowdflow_dna/graph/sequence_dataset.py`](../../crowdflow_dna/graph/sequence_dataset.py#L149), the target label is assigned directly from the scenario generation metadata (`record["risk_class"]`).
   - `[Engineering recommendation]` The model is currently set up to learn an approximation of a 5-line synthetic script. To prove real value, the model must be trained and evaluated against external, non-circular benchmarks and real-world footage.

3. **Global Scene Label vs. Per-Pedestrian Risk**:
   - `[Verified repository fact]` The model architecture outputs a single classification vector $(1, 3)$ for the entire frame window.
   - `[Verified repository fact]` In `pipeline.py`, this scene classification is duplicated across all tracks. If 1 person runs in a stationary crowd of 50 people, the entire scene is currently forced into a single global label.
   - `[Engineering recommendation]` M2 must clearly delineate: Phase M2 focuses on **Scene-Level Flow State**. Localized spatial sub-graph / region classification should be designated as an advanced post-M2 evolution.

---

## 5. Synthetic Dataset Assessment (PySocialForce)

### 5.1 Existing Scenarios in `training/simulate_data.py`
- `safe_open_field`: 20 agents, 20x20m space, uniform dispersion, target speed 1.0 m/s.
- `congesting_bottleneck`: 35 agents, funneling through a 2.0m wall opening at $x=10\text{ m}$, target speed 1.2 m/s.
- `critical_panic_escape`: 50 agents, radial outward fleeing from center, target speed 2.0 m/s with `enable_panic=True`.

### 5.2 Strengths & Genuine Limitations of the Synthetic Generator

- `[Verified repository fact]` **Strengths**: Fully deterministic (NumPy RNG with fixed seed), zero licensing restrictions, scalable to arbitrary batch generation, perfect ground-truth coordinates and velocities.
- `[External research finding]` **Limitations**:
  1. *Simplified Agent Physics*: PySocialForce models pedestrians as 2D point masses governed by repulsive exponential potentials (Helbing & Molnár, 1995). It omits 3D body volume, shoulder rotation, limb dynamics, and realistic physical contact friction.
  2. *Lack of Vision Artifacts*: Synthetic trajectories do not simulate camera perspective distortion, shadows, motion blur, partial occlusions, detector false negatives, or tracker ID swaps.
  3. *Unrealistic Panic Mechanics*: In real crowd emergencies, panic does not manifest as clean radial outward dispersion into empty space; it manifests as directional herd movement toward perceived exits blocked by physical bottlenecks.
  4. *Absence of Multi-Class Heterogeneity*: All simulated agents share identical mass, radii, and response latencies. Real crowds contain mixed demographics (children, elderly, luggage, groups).
- `[Engineering recommendation]` **Role of Synthetic Data in M2**: Synthetic data shall be used **strictly for pipeline integration testing, unit verification, and sanity checks**, but **never as the sole authoritative benchmark for model validation or accuracy claims**.

---

## 6. Real-World Crowd Dataset Research

An exhaustive investigation of publicly accessible crowd datasets was conducted to identify genuine validation sources for M2:

| Dataset | Official Source / Citations | Modality & Scale | Annotation Format | Crowd Density Range | Congestion / Hazard Applicability | Limitations | License / Access |
|---------|-----------------------------|------------------|-------------------|---------------------|-----------------------------------|-------------|------------------|
| **PETS 2009 (Dataset S1)** | Univ. of Reading / IEEE PETS Workshop (Ferryman et al., 2009) | Multi-camera video (Views 001–008), 768x576 at 7 fps | Bounding box trajectories (XML), head coordinates, ROI flow counts | Low to Moderate (5–45 pedestrians/frame) | **High for Density & Flow**: Standard benchmark for people counting and directional flow separation | Single outdoor camera viewpoint; no high-density panic | Open for academic research |
| **UMN Crowd Anomaly** | Univ. of Minnesota Robotics Lab (Mehran et al., CVPR 2009) | 11 video sequences across 3 scenes (lawn, hallway, plaza), 320x240 at 30 fps | Temporal event boundaries marking transition from normal to panic fleeing | Low to Moderate (10–30 actors) | **High for Flow Disruption / Panic**: Evaluates sudden acceleration and velocity divergence | Staged actor behavior; low resolution; small sample size | Academic research |
| **MOT20** | MOT Challenge Benchmark (Dendorfer et al., CVPR 2020 / arXiv:2003.09003) | 8 video sequences (4 train, 4 test) of busy city centers and train stations | Dense 2D bounding box trajectories with track IDs and occlusion flags | **Extreme (up to 246 pedestrians/frame)**, mean > 100/frame | **High for Detection/Tracking Stress**: Tests tracker resilience in severe occlusion and density | No explicit congestion risk labels (ground truth is tracking only) | Non-commercial research |
| **Mall Dataset** | Univ. of London / CUHK (Chen, Loy, Gong, Xiang, BMVC 2012) | 2,000 frames from indoor surveillance webcam (640x480 at 2.5 fps) | Exhaustive head point coordinates (> 62,000 instances) | Moderate (13–53 pedestrians/frame) | **Moderate**: Benchmark for perspective distortion, density maps, and localized counting | Stationary indoor mall; benign commercial flow only | Academic research |
| **Grand Central Station** | MIT / CUHK (Zhou, Wang, Tang, CVPR 2011, 2012) | 33-minute continuous surveillance video (720x480 at 25 fps) | Tens of thousands of pedestrian trajectory tracklets (KLT/point) | Moderate to High continuous flow | **High for Velocity Field & Collectiveness**: Real-world complex multi-directional flow | Uncalibrated camera; tracking tracklets rather than whole-body boxes | Academic research |

### 6.1 Recommended Real-World Benchmark Strategy for M2
- `[Engineering recommendation]` **Primary Benchmark Dataset**: **PETS 2009 (Dataset S1, L1–L2)**.
  - Reason: Contains multi-camera calibrated video, explicit ground-plane homography parameters, and established counting/flow benchmarks.
- `[Engineering recommendation]` **Secondary Stress-Test Dataset**: **MOT20 (Sequences MOT20-01, MOT20-02)**.
  - Reason: Provides the most demanding real-world test for YOLOv8 + ByteTrack under extreme densities (> 150 people/frame) to measure detector drop-off.
- `[Engineering recommendation]` **Secondary Anomaly Benchmark**: **UMN Crowd Anomaly**.
  - Reason: Evaluates temporal transition detection latency when crowd flow abruptly disperses.

---

## 7. Annotation & Ground-Truth Strategy

To eliminate circularity and subjective bias, M2 defines a formal annotation schema:

### 7.1 Temporal Window Granularity
- **Annotation Unit**: Fixed temporal sliding windows of $W = 15\text{ frames}$ ($\approx 1.5\text{ seconds}$ at 10 fps sample rate).
- **Label Granularity**: Window-level macroscopic flow regime.

### 7.2 Objective Physical Criteria for Annotators

| State Label | Physical Density Range | Mean Velocity Range | Directional Flow Order Parameter ($\Phi$) | Qualitative Observable Behavioral Criteria |
|-------------|------------------------|---------------------|--------------------------------------------|---------------------------------------------|
| **Safe (Free Flow)** | $\rho < 0.7\text{ ped}/m^2$ | $v > 1.2\text{ m/s}$ | $\Phi > 0.8$ or unconstrained | Pedestrians walk at natural pace; passing is effortless; no physical stopping. |
| **Congesting (Impeded)** | $0.7 \le \rho < 2.0\text{ ped}/m^2$ | $0.4 \le v \le 1.2\text{ m/s}$ | $0.4 \le \Phi \le 0.8$ | Speed visibly constrained; frequent deceleration; path deviation to avoid collisions; grouping at bottlenecks. |
| **Severe Gridlock / High Risk** | $\rho \ge 2.0\text{ ped}/m^2$ | $v < 0.4\text{ m/s}$ | $\Phi < 0.4$ (turbulent) | Stop-and-go walking; flow breakdown; pedestrian involuntary contact or stationary crowding; compression. |

*Where directional order parameter is defined as:*
$$\Phi = \frac{1}{N} \left\| \sum_{i=1}^N \frac{\vec{v}_i}{\|\vec{v}_i\|} \right\| \in [0, 1]$$

### 7.3 Quality Assurance & Inter-Annotator Agreement
- `[Engineering recommendation]` Two independent annotators shall label validation windows.
- `[Engineering recommendation]` Inter-annotator agreement must be quantified using **Cohen's Kappa ($\kappa$)**. Annotations are valid only if $\kappa \ge 0.75$.
- `[Engineering recommendation]` Disputed windows ($15\%$) are reviewed by an adjudicator or flagged as boundary transitions.

---

## 8. Data Leakage Prevention Strategy

Data leakage leads to catastrophically inflated test scores that collapse in production:

```mermaid
flowchart TD
    subgraph Forbidden ["FATAL DATA LEAKAGE (Strictly Forbidden)"]
        F1["Frame-Level Random Splitting"] --> F2["Frame t in Train, Frame t+1 in Test"]
        F2 --> F3["Artificially High F1 (>99%), Zero Real-World Generalization"]
    end
    subgraph Allowed ["LEAKAGE-FREE SPLITTING (Mandatory for M2)"]
        A1["Group-Level Splitting by Video Clip / Recording Session"]
        A1 --> A2["Clip A (Train)"]
        A1 --> A3["Clip B (Val)"]
        A1 --> A4["Clip C (Test)"]
        A2 --> A5["Zero Shared Background, Identities, or Simulation Seeds"]
    end
```

### 8.1 Leakage Vectors & Mandatory Controls
1. **Temporal Leakage**: Adjacent video frames share near-identical background and pedestrian states.
   - *Mandatory Control*: **Strict Group-Level Splitting by Clip/Video**. If a video is 10 minutes long, it belongs entirely to Train OR entirely to Test. Never split frames across splits.
2. **Scene & Background Leakage**: GNNs and detectors can overfit to specific scene backgrounds or static geometry.
   - *Mandatory Control*: Test set must contain at least two physical scenes not present in the training set (cross-scene validation).
3. **Identity Leakage**: Tracking IDs from the same pedestrian must not appear in both train and evaluation partitions.
4. **Simulation Parameter Leakage**: In synthetic generation, train and test sets must draw from disjoint parameter distributions (different bottleneck widths, different seed offsets).

---

## 9. Model Architecture Comparison

Rather than assuming GATv2 + GRU is necessary, three distinct architectural tiers are systematically evaluated:

| Criterion | Tier 1: Fruin LOS Rule Baseline | Tier 2: Feature-Engineered ML (Random Forest / XGBoost) | Tier 3: Graph Neural Network (GATv2 + GRU) |
|-----------|----------------------------------|--------------------------------------------------------|---------------------------------------------|
| **Core Mechanism** | Physics-based threshold rules on tracking density & speed | 12 engineered spatial-temporal features + decision forest | Spatial graph attention + recurrent sequence encoding |
| **Training Data Required** | **Zero** (Pure domain kinematics) | Low ($\approx 200\text{--}500$ labeled windows) | High ($> 5,000$ diverse windows) |
| **Inference Latency (CPU)** | **$< 0.5\text{ ms}$** | **$1\text{--}2\text{ ms}$** | $40\text{--}70\text{ ms}$ |
| **Interpretability** | **100% Deterministic & Auditable** | High (Feature importance via SHAP / Gini) | Low (Black-box attention weights) |
| **Deployment Complexity** | Trivial (Pure NumPy/Python, zero dependencies) | Low (ONNX / Scikit-learn / pure C++) | Moderate to High (TorchScript, ONNX Runtime, opset parity) |
| **Sensitivity to Track Errors** | Moderate (Averaged over frame) | Low (Engineered features filter out outliers) | High (Graph topology degrades with missed edges) |
| **Risk of Overfitting** | **Zero** | Low (Constrained tree depth) | Very High (Overfits to synthetic simulator artifacts) |

---

## 10. Baseline-First Implementation Strategy

- `[Engineering recommendation]` **The Golden Rule of M2**: **Never deploy a complex neural network when a simpler model achieves equivalent or superior results.**
- **Stage 1**: Implement the **Fruin LOS Rule Baseline** directly in the pipeline. This provides an immediate, functional risk engine without requiring any model training.
- **Stage 2**: Train the **Conventional ML Baseline** using engineered features:
  - Density: Mean agent count, nearest-neighbor distance, Delaunay triangle edge variance.
  - Kinematics: Mean speed, velocity variance, cosine divergence, directional order parameter $\Phi$.
  - Temporal: Rate of change of density ($\Delta \rho / \Delta t$) and speed ($\Delta v / \Delta t$) across the 10-frame window.
- **Stage 3**: Benchmark the existing **GATv2 + GRU** against Tier 1 and Tier 2 on the held-out real-world test set.
- **Decision Gate**: GATv2 + GRU will only be selected for production export if it outperforms the Random Forest baseline by at least **5% in Macro F1** while meeting latency budgets. Otherwise, the simpler, faster, and more interpretable baseline will be adopted as the default M2 model.

---

## 11. Evaluation Methodology & Metric Framework

### 11.1 Classification Performance
- **Macro F1 Score**: Unweighted mean of F1 across Safe, Congesting, and Severe Gridlock.
- **Per-Class Precision & Recall**:
  - Precision evaluates false alarms (critical to avoid operator alarm fatigue).
  - Recall on Severe Gridlock evaluates safety reliability.
- **Confusion Matrix & Normalized Confusion Matrix**: Must be reported for every model candidate.
- **PR-AUC (Precision-Recall Area Under Curve)**: Primary metric for class-imbalanced evaluation.

### 11.2 Safety & Operational Metrics
- **False Alarms per Video Minute**:
  $$\text{FAR} = \frac{\text{False Positive Alarms}}{\text{Total Video Duration (Minutes)}}$$
  Target: $\text{FAR} \le 1.0\text{ false alarms per 10 minutes}$ of normal video.
- **Transition Detection Lead Time / Delay**: Time difference between ground-truth congestion onset and model state transition.

### 11.3 Temporal Consistency
- **Frame-to-Frame Prediction Flicker Rate**:
  $$\text{Flicker Rate} = \frac{1}{T-1} \sum_{t=2}^T \mathbb{I}(\hat{y}_t \ne \hat{y}_{t-1})$$
  Measures label instability across adjacent sampled frames. A rolling majority vote or temporal hysteresis filter will be applied if flicker exceeds 5%.

### 11.4 Runtime Performance & Memory
- **Per-Window Inference Latency**: Measured via `time.perf_counter()` inside `InferenceRuntime`.
- **End-to-End Pipeline Throughput**: FPS achieved from raw video input to annotated video output.
- **Memory Stability**: Process RSS must remain flat (zero memory leak) over a continuous 10-minute video stream.

---

## 12. Grounded Acceptance Criteria

The following acceptance criteria replace all previous unvalidated targets:

| Metric | Target Threshold | Evaluation Dataset | Rationale / Grounding |
|--------|------------------|--------------------|------------------------|
| **Classification Macro F1** | $\ge 0.80$ (Rule/ML Baseline), $\ge 0.85$ (GNN) | Held-out group-split real-world video (PETS 2009 / UMN) | A priori 0.85 on real unconstrained video is unrealistic without proper domain adaptation. |
| **Gridlock / Severe Congestion Recall** | $\ge 0.88$ | Held-out real-world video | Minimizes missed severe flow breakdowns while maintaining operational realism. |
| **Temporal Prediction Flicker** | $\le 5.0\%$ of frames | Contiguous video sequences | Prevents jarring visual flickering between green, amber, and red boxes. |
| **End-to-End Pipeline Latency** | $\ge 15.0\text{ fps}$ (CPU), $\ge 30.0\text{ fps}$ (GPU) | 1080p MP4 video streams | Guarantees real-time or near-real-time ingestion throughput. |
| **Inference Model Latency** | $\le 20\text{ ms}$ (GPU), $\le 50\text{ ms}$ (CPU) | Tensor batch of $W=10$ frames | Model execution must consume less than 30% of total frame processing budget. |
| **Numerical Parity on Export** | Max absolute diff $\le 1\times 10^{-5}$ | PyTorch vs TorchScript / ONNX | Guarantees exact parity between training checkpoint and deployment runtime. |
| **Process Memory Stability** | $\Delta \text{RSS} \le 50\text{ MB}$ over 1,000 frames | Extended video ingestion | Verifies absence of PyTorch tensor retention or FFmpeg subprocess leaks. |

---

## 13. Revised Milestone M2 Stages (M2.1 - M2.7)

```mermaid
flowchart TD
    M2_1["M2.1: Problem Formalization & Window Alignment"] --> M2_2["M2.2: Dataset Curation & Leakage-Free Splitting"]
    M2_2 --> M2_3["M2.3: Fruin LOS Rule & Feature ML Baselines"]
    M2_3 --> M2_4["M2.4: GATv2 + GRU Temporal Training"]
    M2_4 --> M2_5["M2.5: Comparative Evaluation & Architecture Selection"]
    M2_5 --> M2_6["M2.6: Production Export & Pipeline Activation"]
    M2_6 --> M2_7["M2.7: End-to-End Field Validation & Stress Testing"]
```

### Stage M2.1: Problem Formalization & Window Alignment
- **Objective**: Align training sequence lengths with inference sliding window ($W = 10\text{--}15$ frames), eliminate training/runtime input format discrepancies, and finalize DTO contracts.
- **Prerequisites**: Current `develop` branch (`a557941`).
- **Deliverables**: Updated `SequenceGraphDataset` supporting sliding window extraction; updated `SequenceBuffer` emitting consistent tensor shapes.
- **Estimated Complexity**: Low | Parallelizable: No (Critical path foundation).

### Stage M2.2: Dataset Curation & Leakage-Free Splitting
- **Objective**: Ingest PETS 2009 and UMN benchmark video clips; apply ground-plane metric homographies; generate clean group-level train/validation/test partitions.
- **Prerequisites**: M2.1.
- **Deliverables**: Standardized manifest files; strict clip-level split indices; annotator agreement reports.
- **Estimated Complexity**: Medium | Parallelizable: Yes (Can run alongside M2.3).

### Stage M2.3: Fruin LOS Rule Baseline & Conventional ML Development
- **Objective**: Implement the zero-training physical Level of Service rule engine; implement Random Forest / LightGBM baseline on 12 engineered crowd features.
- **Prerequisites**: M2.1, M2.2.
- **Deliverables**: `FruinBaselineClassifier` and `FeatureEngineeredClassifier` modules with benchmark results.
- **Estimated Complexity**: Low to Medium | Parallelizable: Yes.

### Stage M2.4: GATv2 + GRU Model Training & Optimization
- **Objective**: Train the spatial-temporal GNN on aligned sliding windows using Focal Loss / class-weighted cross-entropy and cosine annealing learning rate.
- **Prerequisites**: M2.1, M2.2.
- **Deliverables**: Training history logs; checkpoint artifacts; loss convergence curves.
- **Estimated Complexity**: Medium to High | Parallelizable: No.

### Stage M2.5: Comparative Evaluation & Architecture Selection
- **Objective**: Execute quantitative evaluation across all three candidate tiers on the held-out real-world test set. Formally decide whether GNN complexity is justified.
- **Prerequisites**: M2.3, M2.4.
- **Deliverables**: Definitive comparative evaluation report (F1, Recall, Latency, Stability) selecting the winning production architecture.
- **Estimated Complexity**: Medium | Parallelizable: No (Major decision milestone).

### Stage M2.6: Production Export & Pipeline Activation
- **Objective**: Export selected architecture to TorchScript and ONNX opset 17 using `ModelExporter`; bundle default weights; configure `CrowdFlowPipeline` to activate inference mode by default.
- **Prerequisites**: M2.5.
- **Deliverables**: Verified `.onnx` and `.pt` weight files; numerical parity tests ($\le 10^{-5}$); active inference in pipeline without dummy fallback.
- **Estimated Complexity**: Low to Medium | Parallelizable: No.

### Stage M2.7: End-to-End Field Validation & Stress Testing
- **Objective**: Validate the full-stack system across extreme crowd scenes (MOT20), empty frames, single-person frames, and 10-minute continuous streaming runs.
- **Prerequisites**: M2.6.
- **Deliverables**: Automated integration test suite; memory profile verification report; frontend dashboard display validation.
- **Estimated Complexity**: Low | Parallelizable: No.

---

## 14. Dependencies & Critical Path

```
Critical Path:
M2.1 (Window Alignment)
   └──> M2.2 (Dataset Splitting)
          └──> M2.3 (Rule/ML Baselines)
                 └──> M2.4 (GNN Training)
                        └──> M2.5 (Comparative Evaluation)
                               └──> M2.6 (Production Export)
                                      └──> M2.7 (Field Validation)
```

- **Primary Technical Dependency**: Metric ground plane calibration (`MetricCalibrator`). Without valid physical coordinate transformation, tracking velocities remain in arbitrary pixel units, degrading physical density estimates.
- **Hardware Prerequisites**: Modern NVIDIA GPU with $\ge 8\text{ GB}$ VRAM for Stage M2.4 training; standard 4-core CPU sufficient for inference execution.

---

## 15. Key Technical Risks & Mitigations

| Risk | Impact | Likelihood | Mitigation Strategy |
|------|--------|------------|---------------------|
| **Detector Drop-off in Dense Crowds** | High | High | In densities $> 2.0\text{ ped}/m^2$, YOLOv8 misses overlapping heads. *Mitigation*: Incorporate crowd density estimation from background foreground segmentation or specialize detector on head annotations (e.g., CrowdHuman weights). |
| **Tracking Identity Fragmentation** | Medium | High | ByteTrack swaps IDs during occlusions. *Mitigation*: The model relies on spatial-temporal graph density and velocity fields rather than individual track continuity; window pooling averages over ID switches. |
| **GNN Overfitting to Synthetic Simulator** | High | High | GNN learns PySocialForce artifacts. *Mitigation*: Baseline-First strategy ensures a robust conventional ML or Rule baseline is available if GNN fails cross-domain evaluation. |
| **Camera Viewpoint Sensitivity** | High | Medium | Uncalibrated perspective alters apparent density. *Mitigation*: Enforce metric ground-plane calibration or provide camera perspective normalization guidelines in UI. |

---

## 16. Explicit Out-of-Scope Claims

To preserve scientific integrity, CrowdDNA explicitly states that the following are **OUT OF SCOPE** for Milestone M2:

1. **Crowd-Crush Force Prediction**: CrowdDNA does not predict, measure, or claim to forecast lethal crowd-crush pressures, compressive force thresholds ($> 1\text{--}4\text{ kN}$), or asphyxiation risk.
2. **Stampede & Panic Forecasting**: CrowdDNA does not predict psychological panic outbreaks or violent stampedes before they occur.
3. **Individual Behavioral Intent**: CrowdDNA does not perform facial recognition, emotion analysis, suspicious person detection, or criminal intent profiling.
4. **Uncalibrated Drone / Moving Camera Tracking**: M2 assumes stationary surveillance cameras. Airborne, moving, or panning cameras require ego-motion compensation and are deferred to post-v1.0 milestones.
