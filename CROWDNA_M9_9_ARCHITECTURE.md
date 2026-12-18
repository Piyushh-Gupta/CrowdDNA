# CrowdDNA M9.9 — Multi-Camera Architecture

## 1. Scope & Baseline
- **Milestone:** M9.9A — Multi-Camera Inference Foundation (`feat/m99a-multicamera-foundation` branched from `develop` `985a079`, post-PR #134 M9.8F merge).
- **Target Hardware Baseline:** Local Windows workstation (`NVIDIA GeForce RTX 5050 Laptop GPU`, `8,150.56 MiB` VRAM, `24,205.08 MiB` host RAM, CUDA `YOLOv8s` imgsz=`1600`, `conf=0.12`, `nms_iou=0.65`, `max_det=1000`, `BoT-SORT`, `stride=3`).
- **Frozen Contracts Preserved:** M5 perception models & sampling policy, M6 scientific evidence/calibration gating, M9 security/ownership/RBAC/loopback boundaries, offline job exclusion when live monitoring is active, M9.8C.1–F 2D/3D rendering & spatial passage intelligence, and M9.8 recording behavior. Cross-camera ReID, globally unique multi-camera headcounts, multi-camera dashboard redesign, venue management, and deployment are explicitly deferred.

---

## 2. Shared vs Session-Specific State Audit

| Component | Prior M9.8F Behavior (Audit Findings) | M9.9A Isolation / Coordination Design |
|---|---|---|
| **Inference Admission (`crowdflow_dna/live/admission.py`)** | Single global boolean `_live: bool`; `acquire_live()` allowed only 1 anonymous session; no configured limit, rejection count, or session ownership tracking. | `InferenceAdmission` tracks `set[str]` of active `session_id`s, enforces `CROWDDNA_MAX_LIVE_SESSIONS` (safe default **`1`**, explicit experimental ceiling **`2`**, invalid/out-of-range fails closed to `1` with explicit `config_error`), rejects excess simultaneous `/start` calls cleanly (`409 Conflict`), preserves offline exclusion whenever `active_live_sessions > 0`, and prevents cross-session slot release. |
| **Multi-Object Trackers (`crowdflow_dna/tracking/tracker.py`)** | **Global ID contamination:** `_Track._id_counter` (`ByteTracker`) and Ultralytics `BaseTrack._count` (`TwoStageByteTracker` / `BoTSORTTracker`) were class-global. Calling `reset()` / `__init__()` on Camera B reset `BaseTrack._count = 0` globally while Camera A was running, causing Camera A's new detections to collide with IDs `1..k`. | `ByteTracker` owns an instance-scoped `_next_track_id`; `TwoStageByteTracker` and `BoTSORTTracker` maintain per-instance `_id_cursor` swapped cleanly onto `BaseTrack._count` inside `_ULTRALYTICS_ID_LOCK`, restoring `saved_global` in `finally`. Camera B resets/updates never collide with Camera A identities. |
| **Detector Initialization & Compute Scheduling (`detector.py`, `scheduler.py`)** | `Yolov8Detector.__init__` patched `torch.load` globally without locking (concurrent init race). Uncoordinated simultaneous CUDA `YOLO(1600)` calls peaked at `604.8 MiB` allocated VRAM (`742 ms` tail spikes). | Guarded `torch.load` wrapper with `_TORCH_LOAD_LOCK`. Each `LiveSession` owns an isolated `CrowdFlowPipeline` instance (zero shared Ultralytics `YOLO.predictor` mutable state). Added deterministic FIFO `FairInferenceScheduler` (`max_concurrent=1`) around `_process_frame`, cutting dual-stream peak allocated VRAM from `604.8 MiB` to `323.0 MiB` (`-46.6%`) and eliminating starvation (`99.9%` steady-state FPS parity). |
| **Capture, Timestamps, Recorder, Events, Ops (`capture.py`, `session.py`, `recording.py`, `operational_runner.py`)** | Per-session `Capture` (`Queue(maxsize=1)` overwrite backpressure), `ObservationEvents`, `Recorder` (`recording_root / session.id`), and `LiveOperationalAnalysis` (`store.operations`, `artifact = session.id`). | Retained complete per-session isolation of capture processes, `start_clock`/source timestamps, tracking epochs, `LiveOperationalAnalysis` geometry/gate revisions & `PassageAccumulator`s, `Recorder` disk artifacts, and `ObservationEvents`. Updated `stop_live_sessions()` to interrupt all active sessions in parallel before joining workers. |
| **WebSocket Subscribers & Diagnostics (`routes/live.py`, `access.py`)** | Global `BoundedSemaphore(4)` allowed 4 total WS connections across all sessions; no aggregate multi-camera admission/scheduler diagnostics route. | Enforced per-session WS cap `<= 4` AND global cap `<= 4 * max_live` (`4` in single-stream default, `8` in 2-stream mode). Added loopback + operator/admin-authorized `GET /api/live/diagnostics` (exposing aggregate admission, scheduler, host/GPU resource availability without fabricated fields, and strictly owner-filtered session telemetry with credentials redacted). |
| **Archived Historical Overlays (`frontend/.../historicalOverlays.ts`, `PassageWorkspace.tsx`, `live/pages/index.tsx`)** | Carried-forward M9.8F gap: missing `opsHistory` revisions fell through to `telemetry.active.shapes` / active `gates` / `shapes` prop during archived playback. | `resolveHistoricalOverlays` and `PassageWorkspace` withhold geometry shapes (`[]`) and gates (`null`) whenever archived `(geometry_revision, gate_revision)` cannot be resolved authoritatively in recorded history, surfacing a status notice instead of substituting active state. |

---

## 3. Configuration & Safety Model
- **Default (`CROWDDNA_MAX_LIVE_SESSIONS` unset or `1`):** Single-stream safe mode (`mode = "single_stream"`, `configured_max_live_sessions = 1`, `4` max WS subscribers). Identical behavior to M9.8F.
- **Experimental Dual-Stream (`CROWDDNA_MAX_LIVE_SESSIONS=2`):** Explicit opt-in bounded two-stream mode (`mode = "experimental_two_stream"`, `configured_max_live_sessions = 2`, `8` max global WS subscribers / `4` per session).
- **Fail-Closed Bounds:** Values outside `{1, 2}` or non-integer values fail closed to `1` and surface `config_error` inside `GET /api/live/diagnostics` (`admission.config_error`).
- **Offline Exclusion:** `InferenceAdmission.acquire_offline()` continues to reject offline jobs (`409 Conflict`) whenever `active_live_sessions > 0`, and `acquire_live()` rejects live starts whenever offline jobs are running.
- **Unsupported Hardware Telemetry:** `probe_runtime_resources()` reports `None` for `gpu_utilization_pct` when NVML (`nvidia-ml-py`) is unavailable, and `None` for all VRAM fields on CPU-only deployments — never zero-filled or fabricated.

---

## 4. Measured Single-Stream vs Dual-Stream Architecture Overhead
(Measured on RTX 5050 Laptop GPU, stride `3`, `YOLOv8s + BoT-SORT`, from [m99a_benchmark_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/m99a/m99a_benchmark_results.json)):
- **Single-Stream Dense (`MOT20-05`, `25 FPS`):** `8.056` analyzed FPS, `E2E P50 = 60.5 ms`, `P95 = 86.31 ms`, `tree_rss = 1,823.61 MiB`, CUDA `vram_alloc = 77.22 MiB` (`reserved = 510.0 MiB`).
- **Two-Stream Concurrent (`MOT20-01 RTSP` + `MOT20-05 Replay`, 35s):**
  - `MOT20-01 RTSP`: `8.160` analyzed FPS, `E2E P50 = 86.23 ms`, `P95 = 158.25 ms` (`sched wait P95 = 69.42 ms`).
  - `MOT20-05 Replay`: `7.690` analyzed FPS, `E2E P50 = 75.12 ms`, `P95 = 149.68 ms` (`sched wait P95 = 40.07 ms`).
  - Server+child RSS: `1,961.81 MiB`, CUDA `vram_alloc = 153.51 MiB` (`reserved = 530.0 MiB`, `880 MiB` `nvidia-smi` total).
