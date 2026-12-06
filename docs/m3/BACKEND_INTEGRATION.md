# Milestone M3 — Backend Runtime & API Integration Specification

## 1. Architectural Overview

In Milestone M3, the CrowdDNA backend is enhanced to support real-world physical calibration, model provenance inspection, versioned feature contracts, and tiered fallback hierarchies, while strictly preserving backwards compatibility with existing clients and the React frontend dashboard.

```mermaid
flowchart TD
    Client["Client / Frontend Dashboard"] --> API["FastAPI Endpoints (POST /inference, GET /jobs/{id}, GET /jobs/{id}/video)"]
    API --> JobService["InferenceService (Asynchronous ThreadPool Job Manager)"]
    JobService --> Pipeline["CrowdFlowPipeline"]
    Pipeline --> Ingestor["VideoIngestor (FFmpeg Pipe)"]
    Pipeline --> Detector["Yolov8Detector (Bounding Boxes)"]
    Pipeline --> Tracker["ByteTracker (Kalman Track IDs)"]
    Pipeline --> Calibrator{"Metric Ground-Plane Calibrated?"}
    Calibrator -- "Yes" --> FeetProj["Feet-Point Ground Projection"]
    Calibrator -- "No" --> UncalProxy["Normalized Pixel Coordinates"]
    FeetProj & UncalProxy --> FeatExtract["CrowdFeatureExtractor (12D Summary Vector)"]
    FeatExtract --> Runtime["InferenceRuntime (Tiered Model Hierarchy)"]
    Runtime --> Synthesizer["Prediction Synthesizer (Scope=SCENE, ID=0)"]
    Synthesizer --> Annotator["FrameAnnotator (OpenCV BGR Overlay)"]
    Annotator --> Encoder["FFmpeg H.264 Encoder Subprocess"]
    Annotator --> Timeline["TimelineBuilder -> TimelineEntryDTO"]
    Timeline --> DTOConverter["InferenceService.convert_result_to_dto"]
    DTOConverter --> Client
```

---

## 2. API Data Transfer Objects (DTOs)

The REST API exposes rich metadata regarding model tier, active backend, calibration status, and physical metrics:

### 2.1 Model Information DTO (`ModelInfoDTO`)
```python
class ModelInfoDTO(BaseModel):
    name: str = Field(..., description="Model architecture name (e.g. 'RandomForest', 'XGBoost', 'FruinLOSRules')")
    version: str = Field(..., description="Model artifact version (e.g. 'm3_rf_v1', 'm3_xgb_v1')")
    tier: int = Field(..., description="Model hierarchy tier: 1 (Rule heuristic), 2 (Feature ML), 3 (GNN/TCN)")
    backend: str = Field(..., description="Deployment backend engine")
    is_calibrated: bool = Field(..., description="Whether model operates on physical metric coordinates")
```

### 2.2 Calibration Status DTO (`CalibrationStatusDTO`)
```python
class CalibrationStatusDTO(BaseModel):
    is_calibrated: bool = Field(..., description="Whether perspective homography calibration is active")
    calibrated_area_m2: Optional[float] = Field(None, description="Monitored physical ground area in square meters")
    reprojection_error_m: Optional[float] = Field(None, description="Estimated reprojection error in meters")
    calibration_method: str = Field("uncalibrated", description="4_point_survey | vanishing_points | height_prior | uncalibrated")
```

### 2.3 Extended Prediction Statuses
The pipeline recognizes explicit machine-readable statuses to prevent silent conversion of missing predictions to `Safe`:
- `AVAILABLE`: Prediction successfully generated.
- `UNAVAILABLE`: Model unconfigured or failed.
- `INSUFFICIENT_DATA`: Sliding window warming up ($t < W$).
- `CALIBRATION_REQUIRED`: Physical metrics requested on an uncalibrated camera.
- `MODEL_ERROR`: Runtime inference exception occurred.
- `MODEL_NOT_TRAINED`: Candidate architecture has no loaded weights.
- `DATA_QUALITY_INSUFFICIENT`: Severe camera glare, darkness, or distortion.
- `LOW_CONFIDENCE`: High predictive entropy exceeding rejection threshold.

---

## 3. Tiered Runtime Execution & Automatic Fallback

The `InferenceRuntime` guarantees that production deployments never fall into dummy mode:

```mermaid
flowchart LR
    Start["Request Inference"] --> CheckML{"Trained ML / GNN Model Exists?"}
    CheckML -- "Yes" --> ExecML["Execute ConventionalMLBackend (RF / XGB)"]
    ExecML -- "Inference Success" --> EmitResult["Emit Prediction (Tier 2/3)"]
    ExecML -- "Inference Exception" --> FallbackRule["Activate RuleBaselineBackend (Tier 1)"]
    CheckML -- "No" --> FallbackRule
    FallbackRule --> EmitRule["Emit Fruin LOS Prediction (Tier 1 Fallback)"]
```

---

## 4. Video Streaming Endpoint (`GET /jobs/{id}/video`)
- Implemented using FastAPI's `FileResponse` with `media_type="video/mp4"`.
- Validates job existence and completed status before streaming.
- Generates web-compatible H.264 video with `yuv420p` pixel format and `faststart` MP4 metadata flags.
