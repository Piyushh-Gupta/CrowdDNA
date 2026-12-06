# CrowdDNA M3 — Backend Architecture & Inference Hardening Report

**Document ID:** `M3-DOC-010`  
**Classification:** Backend Architecture, Data Contracts & API Verification  
**Status:** VERIFIED & HARDENED  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Related Documents:**
- [`M3_FEATURE_VALIDATION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FEATURE_VALIDATION_REPORT.md)
- [`M3_FIELD_CALIBRATION_PROTOCOL.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FIELD_CALIBRATION_PROTOCOL.md)
- [`MODEL_INTERFACE.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/contracts/MODEL_INTERFACE.md)
- [`PREDICTION_CONTRACT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/contracts/PREDICTION_CONTRACT.md)

---

## 1. Executive Summary

Milestone M3 established a hardened, contract-compliant backend inference pipeline capable of processing real-world CCTV streams. The backend architecture seamlessly bridges physical geometric calibration, computer vision tracking, feature extraction, multi-tier inference models, and asynchronous REST APIs.

This report documents the verification of:
1. The **End-to-End Pipeline Trace** from raw video ingestion to serialized API output.
2. The **Contract Data Transfer Objects (DTOs)** guaranteeing backward and forward compatibility.
3. The **Operational Status State Machine** ensuring robust error signaling and transparency.
4. **Edge Case Resilience** across empty frames, detector failures, and uncalibrated feeds.
5. **Resource Management & Concurrency Controls** preventing memory leaks and orphaned temporary files.

---

## 2. End-to-End Pipeline Execution Trace

The core orchestration resides in [`crowdflow_dna/pipeline.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/pipeline.py), executing the following sequential data flow:

```
[Raw MP4 Video Input]
          │
          ▼
[VideoIngestor (video_loader.py)] 
  - Validates FPS, frame dimensions, codec
  - Downsamples frames at config.FRAME_SAMPLE_RATE
          │
          ▼
[Yolov8Detector (detector.py)]
  - Produces 2D bounding boxes (x1, y1, x2, y2) and detection confidences
          │
          ▼
[ByteTracker (tracker.py)]
  - Associates detections across frames into continuous tracklets (track_id)
  - Computes image-plane centroid velocity vectors
          │
          ▼
[MetricCalibrator (calibration.py)]
  - Checks if homography matrix H is provided and numerically valid
  - Maps pixel centroids (cx, cy) to physical metric coordinates (X, Y)
  - Computes dynamic ground polygon area via Shoelace formula
          │
          ▼
[CrowdFeatureExtractor (features/feature_extractor.py)]
  - Extracts 12 canonical macroscopic features across temporal sliding window W=10
  - Applies physical metric area when calibrated, or flags uncalibrated state
          │
          ▼
[SequenceBuffer & InferenceRuntime (inference/)]
  - Routes features to active model (HistGBDT, Random Forest, or Fruin Rule Fallback)
  - Obtains predicted class, probabilities, confidence, and operational status
          │
          ▼
[FrameAnnotator & VideoRenderer (rendering/)]
  - Draws color-coded bounding boxes and risk status overlays on frames
  - Encodes annotated frames into output MP4 using OpenCV/FFmpeg
          │
          ▼
[TimelineBuilder (rendering/timeline.py)]
  - Compiles frame-by-frame risk entries, continuous density, and speed values
          │
          ▼
[PipelineResult & API DTO Serialization (api/schemas/inference.py)]
  - Emits PipelineResult containing output video path, timeline, metadata, ModelInfo, and CalibrationStatus
```

---

## 3. Data Transfer Objects (DTOs) & Contract Schema Conformance

The schema layer in [`crowdflow_dna/schemas.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/schemas.py) and [`crowdflow_dna/api/schemas/inference.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/api/schemas/inference.py) enforces strict typed contracts:

### 3.1 `PipelineResult` Structure
```python
@dataclass
class PipelineResult:
    output_video_path: str
    timeline: List[TimelineEntry]
    metadata: Dict[str, Any]
    model_info: Optional[ModelInfo] = None
    calibration: Optional[CalibrationStatus] = None
```

### 3.2 `ModelInfoDTO` & `CalibrationStatusDTO`
These DTOs provide complete auditability for frontend dashboards and downstream consumers:
- **`ModelInfoDTO`**:
  - `name`: Architecture name (e.g., `"HistGradientBoosting"`, `"FruinBaselineClassifier"`).
  - `version`: Version string (e.g., `"m3_xgboost_v1"`).
  - `tier`: Integer tier (1, 2, or 3).
  - `backend`: Execution backend (e.g., `"sklearn_gradient_boosting"`, `"pure_python"`).
  - `is_calibrated`: Boolean indicating whether model received metric physical units.
- **`CalibrationStatusDTO`**:
  - `is_calibrated`: True if physical ground plane homography $H$ was successfully applied.
  - `calibrated_area_m2`: Monitored physical area in m$^2$ computed via Shoelace polygon.
  - `reprojection_error_m`: Out-of-sample root-mean-square validation error in meters.
  - `calibration_method`: Methodology applied (`"dlt_svd"`, `"manual_homography"`, or `"uncalibrated"`).

### 3.3 `RiskPredictionDTO` & `TimelineEntryDTO`
- Every prediction emitted includes an explicit `status` field (`PredictionStatus`), preventing uncalibrated or failed predictions from being misinterpreted as `Safe`.
- Uncalibrated feeds strictly set `estimated_density` and `mean_speed` to `None`, eliminating misleading pixel-based density values.

---

## 4. Operational Status State Machine

To prevent catastrophic silent failures, the system adheres to a formal 10-state prediction machine defined in [`PredictionStatus`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/schemas.py):

| Status Code | Description | Trigger Condition | System Action |
| :--- | :--- | :--- | :--- |
| `AVAILABLE` | Nominal calibrated prediction | Physical $H$ valid, $N \ge 1$, valid feature extraction | Render full risk overlays; emit physical density/speed |
| `CALIBRATION_REQUIRED` | Uncalibrated camera feed | Calibration $H$ missing or invalid | Fall back to proxy count thresholds; suppress metric density/speed (`None`) |
| `EMPTY_SCENE` | Zero pedestrians detected | Detector count $N \le 0.05$ | Predict `Safe` ($p_0 = 1.0$); set density and speed to $0.0$; skip feature extraction |
| `INSUFFICIENT_DATA` | Sequence buffer warming up | Frames processed $< W$ window | Maintain prior state or emit warming up status |
| `DETECTOR_ERROR` | Detection failure | Upstream YOLO failure or corrupt frame | Log critical error; set frame status to error; skip inference |
| `MODEL_ERROR` | Runtime model failure | Exception during `predict_features()` | Gracefully fall back to Tier 1 FruinBaselineClassifier |
| `MODEL_NOT_TRAINED` | Missing model weights | Model checkpoint file absent | Auto-delegate to Tier 1 FruinBaselineClassifier |
| `DATA_QUALITY_INSUFFICIENT` | Corrupt or NaN features | Extracted features fail validation | Sanitize NaN/Inf; flag low-quality status |
| `LOW_CONFIDENCE` | High model uncertainty | Maximum probability $< 0.40$ | Mark low confidence flag in prediction reasons |
| `UNAVAILABLE` | Pipeline offline or paused | System initialization / shutdown | Return empty timeline |

---

## 5. REST API Endpoint Verification

The asynchronous job API ([`crowdflow_dna/api/routes/inference.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/api/routes/inference.py)) was audited against contract endpoints:

### 5.1 Job Submission (`POST /api/v1/jobs/submit`)
- Accepts multipart video upload and optional camera calibration parameters.
- Validates file MIME type, file size bounds, and calibration point arrays.
- Spawns background worker in thread pool; returns HTTP 202 with `job_id` and initial status `queued`.

### 5.2 Job Status & Results (`GET /api/v1/jobs/{job_id}/results`)
- Returns `JobResponse` containing lifecycle timestamps (`created_at`, `started_at`, `completed_at`).
- If `status == "completed"`, provides full `InferenceResultDTO` containing:
  - Downloadable annotated video URI.
  - Complete frame-by-frame risk timeline (`List[TimelineEntryDTO]`).
  - Active `ModelInfoDTO` and `CalibrationStatusDTO`.
- If `status == "failed"`, provides clean error explanation without exposing stack traces.

---

## 6. Edge Case Resilience & Concurrency Controls

### 6.1 Empty Scene & Under-Populated Frames
- **Problem:** When zero pedestrians are in the field of view, spatial bounding box areas and velocity distributions collapse, causing division-by-zero errors in density and order parameter calculations.
- **Solution:** [`crowdflow_dna/features/feature_extractor.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/features/feature_extractor.py) and [`baseline_rules.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/model/baseline_rules.py) explicitly intercept scenes with `mean_pedestrian_count <= 0.05`. They bypass feature normalization, return $0.0$ for density and speed, and emit a clean `Safe` prediction.

### 6.2 Temporary File Lifecycle & Storage Leak Prevention
- Video rendering generates intermediate frame sequences and MP4 clips in temporary directories.
- All temporary artifacts are registered with [`crowdflow_dna/tools/temp_cleanup.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/tools/temp_cleanup.py) via `register_output_file()`.
- Automated cleanup hooks delete temporary assets upon job completion or failure, maintaining strict disk consumption bounds.

### 6.3 Thread Pool & Concurrency Isolation
- Background inference runs within dedicated `concurrent.futures.ThreadPoolExecutor` workers.
- Shared GPU/CPU model inference locks ensure that multiple concurrent video jobs do not exhaust PyTorch or OpenCV context handles.

---

## 7. Sign-Off & Verification

| Check | Result | Verification Method |
| :--- | :---: | :--- |
| End-to-End Pipeline Execution | **PASS** | Verified via `tests/test_pipeline.py` & `tests/test_pipeline_integration.py` |
| REST API DTO Serialization | **PASS** | Verified via Pydantic model serialization tests |
| Uncalibrated Fallback Safety | **PASS** | Verified via `tests/test_m3_remediation.py` |
| Empty Scene Division-by-Zero Guard | **PASS** | Verified via `tests/test_baseline_rules.py` |
| Temporary File Cleanup | **PASS** | Verified via `tests/test_temp_cleanup.py` |
