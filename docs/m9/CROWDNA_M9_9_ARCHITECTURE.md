# CrowdDNA M9.9 — Multi-Camera Architecture (A–E Consolidated)

## 1. Scope & Baseline
- **Milestone Series:** M9.9A (`feat/m99a-multicamera-foundation` → PR #135, `19c2e80`), M9.9B (`feat/m99b-camera-management` → PR #136, `a1bd246`), M9.9C (`feat/m99c-multicamera-dashboard` → PR #137, `2d4828f`), M9.9D (`feat/m99d-cross-camera-analytics` → PR #138, `a8b9f87`), and M9.9E (`feat/m99e-multicamera-reliability`).
- **Target Hardware Baseline:** Local Windows workstation (`NVIDIA GeForce RTX 5050 Laptop GPU`, `8,150.56 MiB` VRAM, `24,205.08 MiB` host RAM, CUDA `YOLOv8s` imgsz=`1600`, `conf=0.12`, `nms_iou=0.65`, `max_det=1000`, `BoT-SORT`, `stride=3`).
- **Frozen Contracts Preserved:** M5 perception models & sampling policy, M6 scientific evidence/calibration gating, M9 security/ownership/RBAC/loopback/CSRF/SSRF boundaries, offline job exclusion when live monitoring is active, M9.8C.1–F 2D/3D rendering & spatial passage intelligence, and fail-closed historical provenance. Cross-camera ReID, globally unique multi-camera headcounts, spatial FoV coverage synthesis, and external cloud/container deployment remain explicitly excluded/deferred.

---

## 2. Subsystem Architecture & Isolation Matrix

| Component | Design & Isolation Guarantees |
|---|---|
| **Inference Admission (`crowdflow_dna/live/admission.py`)** | `InferenceAdmission` tracks active `session_id`s, enforces `CROWDDNA_MAX_LIVE_SESSIONS` (safe default **`1`**, explicit experimental ceiling **`2`**, invalid/out-of-range fails closed to `1` surfacing `admission.config_error`), rejects excess simultaneous starts with `409 Conflict`, rejects offline jobs whenever `active_live_sessions > 0` (and vice versa), and holds each session slot until full worker teardown finishes. |
| **Multi-Object Trackers (`crowdflow_dna/tracking/tracker.py`)** | `ByteTracker` owns an instance-scoped `_next_track_id`; `TwoStageByteTracker` and `BoTSORTTracker` maintain per-instance `_id_cursor` swapped onto `BaseTrack._count` inside `_ULTRALYTICS_ID_LOCK`, restoring `saved_global` in `finally`. Camera B resets/updates never collide with Camera A track identities. |
| **Detector Init & Fair Scheduling (`detector.py`, `scheduler.py`, `session.py`)** | Guarded `torch.load` initialization with `_TORCH_LOAD_LOCK`. Each `LiveSession` owns an isolated `CrowdFlowPipeline` instance. Cancellation-aware FIFO `FairInferenceScheduler` (`max_concurrent=1`, `cancel(session_id)`) coordinates GPU turns across concurrent sessions; `stop()`, `pause()`, and `reconnect()` cancel pending waits immediately and recheck freshness (`stale_after_s`) upon wakeup before mutating operational state. |
| **Persistent Camera Registry & Session History (`live/camera_registry.py`, `api/security.py`)** | SQLite schema-versioned `cameras` and `camera_session_history` tables store stable camera UUIDs, monotonic optimistic concurrency `version` (`expected_version`), enrolled `source_id`, `location`, `tags`, validated `SessionConfig`, `owner_username`, audit logs, and terminal/paused/reconnecting session telemetry even across unrecorded runs or camera deletion. Startup `reconcile_interrupted_sessions()` runs inside `BEGIN IMMEDIATE` to transition crash-orphaned `connecting`/`streaming`/`reconnecting`/`paused`/`stopping` rows with `ended_at IS NULL` into `failed` at `COALESCE(last_observed_at, started_at)`. |
| **Control Locking & Crash-Resilient Export (`routes/cameras.py`, `routes/live.py`, `live/recording.py`)** | Strict lock DAG: `_camera_control_lock` → `live._lock` → `LiveSession._lock` → (`inference_admission._lock` / `inference_scheduler._cond` / SQLite `BEGIN IMMEDIATE`). Atomic active-session check in `start_session_for_camera()` prevents duplicate starts per `camera_id`. `_iter_observations_jsonl()`, `_scan_recording_observations()`, and `Recorder.video()` open `observations.jsonl` with `errors="replace"` and safely skip blank, non-dict, or crash-truncated lines. Lifespan teardown isolates `stop_live_sessions()` and `stop_offline_jobs()` in independent `try/finally` blocks. |
| **WebSockets, Multi-Camera Wall & Connection Probes (`routes/live.py`, `connection_test.py`, `features/wall/`)** | Per-session WS cap `<= 4` and global cap `<= 4 * max_live` (`4` default, `8` in 2-stream mode), surfacing `active_ws_connections` on `/api/live/diagnostics`. Bounded `BoundedSemaphore(2)` connection tests reuse `NetworkInlet` / SSRF safeguards without consuming inference slots. Multi-camera `/wall` renders pure layout/pin/focus states (no auto-start/stop), lightweight 2D tile canvases (Zero Three.js), overlay suppression when `!fresh`, and bounded reconnect (`MAX_RECONNECT_ATTEMPTS = 5`). |
| **Cross-Camera Events & Temporal Availability (`api/cross_camera_analytics.py`, `routes/cross_camera.py`, `features/crossCamera/`)** | Queries authorized persistent session history + active sessions + recordings + `ops_incidents` for `/api/cross-camera/{events,correlations,coverage,export}`. Rules `R1`/`R2`/`R3` emit `correlated_temporal_evidence` (excluding offline jobs and stale observations) with explicit disclosure against false confirmed shared-incident claims. Temporal availability gates in-flight `w_end` extension strictly on live active status (`is_active`), reports unrecorded sessions honestly (`session_counters` / `unavailable_unrecorded`), never sums per-camera counts across views, redacts locators, and neutralizes CSV formulas. |
| **Archived Spatial & Hardware Telemetry Integrity (`historicalOverlays.ts`, `PassageWorkspace.tsx`, `session.py`)** | Exact `(geometry_revision, gate_revision)` pairing with fail-closed `[]`/`null` withholding when unresolved or `gate_unconfigured=true`. Shared CPU/RAM/VRAM telemetry is explicitly scoped `shared_process_and_system` and unsupported metrics (e.g., NVML `gpu_utilization_pct` when absent, CPU-only VRAM) remain `None` / `Unavailable`. |

---

## 3. Configuration & Safety Model
- **Default (`CROWDDNA_MAX_LIVE_SESSIONS` unset or `1`):** Single-stream safe mode (`mode = "single_stream"`, `4` max WS subscribers).
- **Experimental Dual-Stream (`CROWDDNA_MAX_LIVE_SESSIONS=2`):** Explicit opt-in bounded two-stream mode (`mode = "experimental_two_stream"`, `8` max global WS subscribers / `4` per session). Four-tile display layouts on `/wall` remain display-only and never expand inference admission beyond the backend cap.
- **Fail-Closed Bounds:** Invalid values fail closed to `1` and populate `admission.config_error` in `/api/live/diagnostics`.

---

## 4. Measured Performance Summary (RTX 5050 Laptop GPU)
All runs used authentic `deployment.pt` (`YOLOv8s`, `imgsz=1600`, `BoT-SORT`, `stride=3`) against the real FastAPI + WebSocket + MediaMTX + FFmpeg RTSP stack:
- **M9.9E Single-Stream Replay Dense (`MOT20-01`, 35s):** Warm first result `0.531s`, mean analyzed `8.035 FPS`, `E2E P50 = 41.87 ms`, `P95 = 50.26 ms`, `tree_rss mean = 1,849.06 MiB`, CUDA `alloc = 127.57 MiB` (`418.0 MiB` reserved, `825.0 MiB` `nvidia-smi`).
- **M9.9E Single-Stream RTSP (`MOT20-01`, 35s):** Warm first result `2.781s`, mean analyzed `8.210 FPS`, `E2E P50 = 41.09 ms`, `P95 = 49.31 ms`.
- **M9.9E Dual-Stream Concurrent (`MOT20-01 RTSP` + `MOT20-05 Replay`, 35s):**
  - `MOT20-01 RTSP`: Warm `2.141s`, mean analyzed `8.314 FPS`, `E2E P50 = 69.45 ms`, `P95 = 95.53 ms` (`sched wait P95 = 48.64 ms`).
  - `MOT20-05 Replay`: Warm `0.703s`, mean analyzed `8.075 FPS`, `E2E P50 = 63.05 ms`, `P95 = 70.68 ms` (`sched wait P95 = 0.01 ms`).
  - Host Tree RSS: mean `1,944.84 MiB` (`max 1,977.55 MiB`), CUDA `alloc mean = 180.57 MiB` (`530.0 MiB` reserved, `971.0 MiB` `nvidia-smi`).
- **M9.9E Timed Dual-Stream Soak (`900.0s`, `120.0s` warmup, `--recording` enabled, `MOT20-01 RTSP` + `MOT20-01 Replay`):**
  - `14,735` WS snapshots (`0` disconnects), `8.17` / `7.81` overall analyzed FPS, `99.98%` / `99.96%` availability, `100.0%` freshness (`recorded_frame_level`), post-warmup `tree_rss_mib` delta **`+4.45 MiB`**, `vram_allocated_mib` delta **`-17.00 MiB`**, `0` leaked slots, `0` leaked WS connections, `0` orphan FFmpeg processes (`passed = true`).
  - *(Complements M9.9A's unrecorded `1,813.0s` pipeline soak: `8.153 / 8.161 FPS`, `tree_rss` delta `-4.05 MiB`.)*
