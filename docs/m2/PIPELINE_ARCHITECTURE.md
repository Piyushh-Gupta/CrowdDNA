# M2 Pipeline Architecture & Data Flow

## 1. Architectural Overview

The CrowdDNA inference pipeline follows a strict Pipe-and-Filter architecture, transforming raw video frames into annotated H.264 video streams, continuous physical crowd metrics, and structured risk timelines.

```mermaid
flowchart TD
    Video["Input Video (.mp4/.avi)"] --> Ingestor["VideoIngestor (FFmpeg streaming pipe)"]
    Ingestor --> Detector["Yolov8Detector (Ultralytics YOLOv8n)"]
    Detector --> Tracker["ByteTracker (Kalman multi-object tracker)"]
    Tracker --> Calibrator["MetricCalibrator (Homography H)"]
    Calibrator --> GraphBuilder["GraphBuilder (2.0m Proximity Graphs)"]
    Calibrator --> FeatureExtractor["FeatureExtractor (12-Dim Summary Vector)"]
    GraphBuilder --> SequenceBuffer["SequenceBuffer (W=10 Frames)"]
    FeatureExtractor --> SequenceBuffer
    SequenceBuffer --> RuntimeSelector{"Active Prediction Engine"}
    RuntimeSelector -- "Tier 1: Physics Rules" --> FruinBaseline["FruinBaselineClassifier (LOS A-F)"]
    RuntimeSelector -- "Tier 2: Feature ML" --> ConventionalML["ConventionalCrowdClassifier (Random Forest)"]
    RuntimeSelector -- "Tier 3: Spatiotemporal GNN" --> GNNRuntime["InferenceRuntime (TorchScript / ONNX)"]
    FruinBaseline --> PredictionSynthesizer["Prediction Synthesizer"]
    ConventionalML --> PredictionSynthesizer
    GNNRuntime --> PredictionSynthesizer
    PredictionSynthesizer --> Annotator["FrameAnnotator (OpenCV Color-Coded Overlay)"]
    Annotator --> Encoder["FFmpeg H.264 Video Subprocess"]
    Annotator --> Timeline["TimelineBuilder (Accumulates TimelineEntry list)"]
    Timeline --> Service["InferenceService (Asynchronous Job Queue)"]
    Service --> API["FastAPI Endpoints (GET /jobs/{id}, GET /jobs/{id}/video)"]
    API --> Frontend["React Results Dashboard"]
```

---

## 2. Component Responsibility Boundaries

1. **`VideoIngestor`**: Pure frame decoding and metadata inspection via FFmpeg pipes. Emits BGR24 NumPy arrays. No machine learning logic.
2. **`Yolov8Detector`**: Class 0 (`person`) bounding box detection. Stateless frame-by-frame inference.
3. **`ByteTracker`**: Frame-to-frame data association and Kalman state estimation. Maintains track IDs and velocities.
4. **`MetricCalibrator`**: Ground-plane perspective transformation. Maps pixel coordinates $(x_{px}, y_{px})$ to physical world coordinates $(x_m, y_m)$ in meters and calculates real physical speeds ($m/s$).
5. **`GraphBuilder`**: Constructs per-frame PyG `Data` proximity graphs ($r \le 2.0\text{ m}$).
6. **`FeatureExtractor`**: Extracts 12-dimensional macroscopic crowd summary vectors for conventional ML models.
7. **`SequenceBuffer`**: Sliding window of $W=10$ frames with stride 1. Buffers both PyG graph frames and flat summary feature vectors.
8. **Prediction Engines**:
   - `FruinBaselineClassifier`: Interpretable physical rule engine mapping density and speed to Level of Service regimes. Zero training required.
   - `ConventionalCrowdClassifier`: Trained scikit-learn model (Random Forest) predicting 3-class probability distribution from 12 summary features.
   - `InferenceRuntime`: Executes GATv2+GRU models via TorchScript (`.pt`) or ONNX Runtime (`.onnx`).
9. **`FrameAnnotator`**: Stateless drawing of bounding boxes, track IDs, scene-level status banners, and risk colors (Green=Safe, Amber=Congesting, Red=Severe Gridlock).
10. **`TimelineBuilder`**: Accumulates `TimelineEntry` objects across frames, recording risk level, physical density, and prediction status.

---

## 3. Tiered Model Selection & Fallback Chain

```mermaid
flowchart LR
    Start["Pipeline Init"] --> CheckModel{"Model Engine Configured?"}
    CheckModel -- "ONNX/TorchScript Path Exists" --> TryGNN["Load GNN InferenceRuntime"]
    CheckModel -- "ML Model Path Exists" --> TryML["Load ConventionalCrowdClassifier"]
    CheckModel -- "None / Default" --> FallbackRule["Load FruinBaselineClassifier (Default Tier 1)"]
    TryGNN -- "Load Failed" --> FallbackRule
    TryML -- "Load Failed" --> FallbackRule
    FallbackRule --> Ready["Pipeline Ready (Active Inference Guaranteed)"]
```

By establishing the **Fruin LOS Rule Baseline as the default fallback**, CrowdDNA guarantees that:
- Dummy mode is completely eliminated in production.
- If a deep learning model file is missing or corrupted, the pipeline degrades gracefully to the physical Level of Service rule engine rather than failing or returning empty outputs.
- Predictions represent **macroscopic scene-level prediction** (`scope = PredictionScope.SCENE`), without claiming individual pedestrian risk or crowd-crush forecasting.
- Physical density and velocity metrics are **calibration-dependent physical measurements**; uncalibrated feeds report `status = CALIBRATION_REQUIRED` and fall back to count proxies.
- Tier 2 and Tier 1 constitute a **synthetic heuristic-distillation baseline**; **no independently validated real-world risk prediction** or **validated crowd-crush or stampede forecasting** is claimed.
