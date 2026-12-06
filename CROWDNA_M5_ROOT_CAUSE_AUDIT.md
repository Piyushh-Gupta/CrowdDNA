# CrowdDNA M5 — Root Cause Audit (`MOT20-01` & Full Pipeline)

**Scope:** Diagnostic audit of CrowdDNA M4 behavior observed on `MOT20-01` (persisted job `0d66b091-b940-4c00-85bf-1cad258f0fd` and deterministic reproduction) across perception, tracking, density estimation, timestamp alignment, indicator initialization, calibration gating, and frontend visualization.

---

## 1. Executive Summary of Audited M4 Failures

Re-running `MOT20-01` (`429` frames, `1920×1080`, `25.0 FPS`, mean GT `46.27–46.30` pedestrians/frame, `74` unique GT identities) on the pre-M5 pipeline exposed six distinct engineering and scientific defects:

1. **Severe Detector Undercounting (`-77.4%` bias, `22.38%` recall):** Small `yolov8n.pt` weights combined with `imgsz=640`, `CONFIDENCE_THRESHOLD=0.50`, and `max_det=300` discarded `3,091` out of `3,982` visible GT pedestrians (`MAE = 35.85`, `WAPE = 77.42%`).
2. **Identity Fragmentation & Track Thrashing (`206` IDs vs `74` GT):** The pipeline defaulted to naive `ByteTracker` (`use_two_stage_tracker=False` in `CrowdFlowPipeline`) without Kalman prediction or missing-track buffering, immediately deleting any track missed for a single frame (`196` IDs in persisted M4 job; `206` IDs in reproduction).
3. **5× Timestamp Compression Bug Across Backend CSV & Frontend UI:** `api/routes/inference.py` divided sampled `entry.frame_index` (`0..85`) by raw video `fps` (`25.0`) instead of source frame timing (`sample_rate * entry_index / fps`), producing `0.0s .. 3.4s` instead of `0.0s .. 17.0s`. Five React components (`VideoPlayerWithCanvas`, `RiskTimeline`, `RegionRiskBreakdown`, `CrowdIntelligenceCard`, `analytics/pages/index.tsx`) contained the same denominator bug.
4. **False Positive Frame-0 Stagnation & Divergence Alerts:** All trackers initialized new tracks with `velocity=(0.0, 0.0)`, and `RegionManager` treated `speed = 0.0 < 5.0 px/s` as real pedestrian stagnation. Consequently, Sample Frame 0 emitted `stagnant_ratio = 1.0`, `IND_MOVEMENT_REDUCTION = ELEVATED`, and `IND_DIVERGENCE = ELEVATED/CRITICAL` before any second frame existed.
5. **Misleading Uncalibrated Risk Leaks (`Safe 85%`) & Arbitrary Fixed Indicator Confidences:** `CrowdFlowPipeline._result_to_predictions`, CSV exports, and `RegionRiskBreakdown` rendered `Safe` (`85.0%`) even when `status == CALIBRATION_REQUIRED`, while indicators hardcoded static confidence numbers (`0.90`, `0.85`, `0.82`, `0.60`) rather than data sufficiency ratios.
6. **Sub-Optimal CSRNet Input Downscaling & Empty-Scene Bias:** `CSRNetDensityEstimator` resized `1920×1080` frames down to `(640, 360)`, compressing dense heads below VGG-16 pooling stride resolution (`MAE = 13.70` vs `7.45` at `(1280, 720)` and `5.27` at `1920×1080`), while blank black frames produced `2.63` false heads.

---

## 2. Detailed Root Cause Analysis

### RC-1: Low-Resolution, High-Threshold Pedestrian Detection (`config.py`, `detector.py`, `pipeline.py`)
- **Persisted M4 Job Audit (`0d66b091-b940-4c00-85bf-1cad258f0fd`):**
  - `sample_rate = 5`, `num_frames = 86`, `mean_gt_count = 46.3023`, `mean_pred_count = 10.5814`, `MAE = 35.7209`, `WAPE = 77.1472%`, `mean_counting_bias = -35.7209`, `unique_pred_identities = 196` (vs `74` GT).
- **Exact Reproduction (`yolov8n.pt`, `imgsz=640`, `conf=0.50`, `nms_iou=0.70`, `iou_basic`, `sr=5`):**
  - Detection Precision `0.9922`, **Recall `0.2238`**, F1 `0.3652`, AP@50 `0.2272` (`TP=891, FP=7, FN=3091`).
  - Counting `MAE = 35.8488`, `RMSE = 36.3400`, `MAPE = 77.0857%`, `WAPE = 77.4234%`.
  - Why: Downscaling `1920×1080` by `3×` to `640×360` shrinks distant MOT20 pedestrians to ~`8–18px` width, and `conf=0.50` eliminates partially occluded pedestrians whose detector confidence scores fall in `0.12–0.45`.

### RC-2: Immediate Track Deletion & Missing Kalman Motion Prediction (`tracking/tracker.py`, `pipeline.py`)
- `CrowdFlowPipeline` defaulted `use_two_stage_tracker=False`, falling back to `ByteTracker`, which erased unmatched track IDs on the first missed frame and lacked high/low confidence two-stage association or Kalman box prediction.
- Furthermore, when `yolov8s@1280/1600` improved recall to `~0.61`, naive `iou_basic` tracker suffered massive fragmentation (`IDSW = 490–492`, `688–773` unique track IDs vs `74` GT).
- `TwoStageByteTracker` and `BoTSORTTracker` also depended on C-extension `lap`; adding `_ensure_lap_module()` provides a deterministic SciPy `linear_sum_assignment` compatibility shim whenever `lap` is unavailable.

### RC-3: Timeline & Export Timestamp Compression (`api/routes/inference.py`, `rendering/timeline.py`, Frontend)
- `VideoIngestor.load()` yielded a dense list of *sampled* frames `[frame_0, frame_k, frame_2k, ...]` without returning original source frame indices or source timestamps.
- `api/routes/inference.py` and five React components treated sequential `entry.frame_index` (`0..85`) as source frame indices and computed `frame_index / source_fps`, compressing `17.0s` of video into `3.40s` in CSV exports and UI scrubbers.

### RC-4: Zero-Velocity Initialization Conflated with Physical Stagnation (`measurement/region.py`, `indicators/definitions.py`)
- Newly spawned tracks start with `velocity = (0.0, 0.0)` pixels/frame because displacement cannot be observed from a single detection.
- `RegionManager.measure_regions()` unconditionally included first-frame tracks in speed statistics, classifying every newborn track (`||0|| < 5.0 px/s`) as stagnant (`stagnant_ratio = 1.0`) and inflating `flow_order` / `divergence` alerts at `t = 0.0s`.
- Similarly, temporal trend slopes defaulted missing window deltas to `0.0`, producing spurious `NORMAL` states instead of fail-closed `INSUFFICIENT_DATA`.

### RC-5: Fail-Open Uncalibrated Classification & Static Confidences (`pipeline.py`, `api/routes/inference.py`, `video_renderer.py`, Frontend)
- Even when camera homography calibration was disabled (`CalibrationStatus.IMAGE_PROXY` / `PredictionStatus.CALIBRATION_REQUIRED`), `pipeline.py` mapped heuristic rules to `label="Safe"` and `confidence=0.85`, CSV exported `"Safe"`, and `FrameAnnotator` drew green `"Risk: Safe"` overlays.
- All M3.5 indicators previously reported fixed magic-number confidences (`0.90`, `0.85`, `0.82`, `0.60`), misrepresenting heuristic rule weights or data coverage ratios as statistical classification confidence.

### RC-6: CSRNet Resolution Bottleneck & Mode Selection Risk (`density/csrnet.py`, `pipeline.py`, `measurement/counter.py`)
- At `(640, 360)`, `CSRNetDensityEstimator` severely undercounted `MOT20-01` (`MAE = 13.70`, `mean_pred = 32.89` vs `46.30` GT).
- Conversely, running `CSRNet` on sparse or blank scenes introduces background bias (`2.63` heads on an empty black `(1280, 720)` frame, and `12.52` vs `5.62` GT on `PETS2009 S2.L1`), while `MOT20-03` steep oblique perspective (`130.4` GT/frame) caused `CSRNet@(1280, 720)` to undercount (`56.49` vs `130.40`). In both extremes, `hybrid` mode's gated positive-residual design safely falls back to discrete tracks without corrupting better tracker estimates.

### RC-7: Detector-to-Tracker Attrition Dissection (`MOT20-01`, `sr=3`)
- Instrumenting the initial M5 `BoTSORTTracker` parameters (`track_high_thresh=0.20, track_low_thresh=0.10, new_track_thresh=0.20, match_thresh=0.85, fuse_score=True`) across `143` sampled `MOT20-01` frames (`6,617` GT boxes, `46.27/frame`) traced exactly where raw detections (`5,859`, `40.97/frame`) dropped to activated output tracks (`4,423`, `30.93/frame`):
  - `786` detections (`5.50/frame`) fell in `[0.12, 0.20)` and were discarded by `new_track_thresh=0.20`.
  - `775` detections (`5.42/frame`) remained in `tracked_stracks` unactivated (`is_activated == False`).
  - `1,459` tracks (`10.20/frame`) sat in `lost_stracks` awaiting re-association.
  - Even on Frame `0`, `raw=30` dropped to `out=23` (`7` newborn tracks rejected at initialization).
- Controlled ablation on `MOT20-01` alone selected frozen parameters (`track_high_thresh=0.16, track_low_thresh=0.10, new_track_thresh=0.14, track_buffer=45, match_thresh=0.88, fuse_score=False, gmc_method="none"`), recovering active tracks (`31.94/frame`), cutting tracking `MAE` (`15.34 -> 14.34`), raising `TE MOTA` (`0.4810 -> 0.4835`), `TE IDF1` (`0.5768 -> 0.5801`), `TE HOTA` (`0.4514 -> 0.4551`), and reducing unique track IDs (`112 -> 107` vs `74` GT).

### RC-8: Benchmark/Pipeline Parity (`gmc_method`) & Pre-M5 Legacy Job Provenance
- `crowdflow_dna/benchmark/runner.py` originally queried `params.get("cmc_method", "sparseOptFlow")` instead of `"gmc_method"`, unintentionally running sparse optical flow (~`25 ms/frame`) during CLI benchmarks unlike `pipeline.py` (`gmc_method="none"`). Fixing `runner.py` to honor `"gmc_method"` unified benchmark and production behavior and reduced `MOT20-02` `sr=3` discrete runtime from `78.88s` (`11.8 fps`) to `45.41s` detection+tracking (`20.43 fps`, `55.51s` wall including GT/TrackEval).
- `pipeline.py` previously passed bare `"yolov8s.pt"` without repo-root relative lookup and did not track whether a persisted historical job contained MOT predictions; resolving repo-root weights and adding `has_mot_predictions` API/UI gating ensured legacy pre-M5 M4 records (`0d66b091-b940-4c00-85bf-1cad258f51fd`, etc.) render `"LEGACY PRE-M5 RECORD (LIMITED PROVENANCE)"` and `"MOT Export Unavailable"` without HTTP `404` fetches.
