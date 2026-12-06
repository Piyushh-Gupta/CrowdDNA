# CrowdDNA — Phase 2 Architecture & API Audit

**Document ID:** `CDNA-P2-ARCH-AUDIT-2026-12`  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4` (`feat/m4-real-world-validation`, base `9d3cdec2843679989785ac0dad9a1acb8d6a40f2`)  
**Design Reference (Read-Only):** `C:\Users\piyus\Downloads\CrowdDNA\www.samsara.com-DESIGN.md` and `CrowdDNA/frontend/`

---

## 1. Executive Architectural Assessment

CrowdDNA-M4 already possesses a modular, local-first computer vision inference and FastAPI service stack, whereas the separate `CrowdDNA` worktree contains an unintegrated Samsara-inspired React shell built around synthetic fixtures. Phase 2 merges **M4's verified backend, job persistence, and ML/CV execution** with an adapted, responsive, warm-neutral + golden-accent (`#FEAE0F`) product experience—without breaking existing endpoints or introducing fabricated operational metrics.

### Current M4 Stack Topology

| Layer | Implementation in M4 | Status |
| :--- | :--- | :--- |
| **Launcher** | `run_app.py`, `start_crowddna.bat` | Implemented: auto-detects `.venv-gpu`, probes PyTorch/CUDA, FFmpeg, checkpoints, launches Uvicorn (`:8000`) & Vite (`:5173`) or static `frontend/dist` (`CROWDDNA_SERVE_STATIC=1`). |
| **API Server** | `crowdflow_dna/api/app.py` | Implemented: FastAPI `create_app()`, CORS for `:5173`, `:3000`, `:8000`, unified `ErrorResponse` handlers, lightweight lazy ML state (`app.state.model_loaded = False`). |
| **System Routes** | `crowdflow_dna/api/routes/system.py` | Implemented: `/health`, `/health/live`, `/health/ready`, `/version`, `/api/v1/stream` (SSE heartbeat). |
| **Inference Routes** | `crowdflow_dna/api/routes/inference.py` | Implemented: `/inference` (multipart `.mp4`/`.avi` upload, <= 200 MB), `/jobs`, `/jobs/{id}`, `/jobs/{id}/results`, `/jobs/{id}/video`, `/jobs/{id}/video/annotated`, `/jobs/{id}/export/csv`, `/jobs/{id}/export/json`, `DELETE /jobs/{id}`, `DELETE /jobs/{id}/purge`. |
| **Job Persistence** | `crowdflow_dna/api/jobs/manager.py` | Implemented: Thread-safe `JobManager` (`ThreadPoolExecutor(max_workers=2)`), persists `data/jobs/<uuid>/job.json` & `annotated.mp4`, reconciles interrupted jobs on restart. |
| **Inference Service** | `crowdflow_dna/api/services/inference_service.py` | Implemented: Bridges `JobManager` -> `CrowdFlowPipeline`. Enforces fail-closed Mode A (`IMAGE_PROXY`) unless verified GCP calibration is passed. Selects `CROWDDNA_MODEL_PATH`, `models/crowddna_rf_v1.joblib`, or `rules`. |
| **CV / ML Pipeline** | `crowdflow_dna/pipeline.py` | Implemented: `VideoIngestor` (`FRAME_SAMPLE_RATE=5`), `YOLOv8` (`yolov8n.pt`), `ByteTracker` / `TwoStageByteTracker`, `CSRNetDensityEstimator` (`models/density/csrnet_shanghaitech.{onnx,pth}`), `MeasurementEngine`, `IndicatorEngine` (8 macro indicators), `GraphBuilder` + `SequenceBuffer` + `InferenceRuntime`, FFmpeg MP4 writer. |
| **Device Safety** | `crowdflow_dna/device.py` | Implemented: `get_device_diagnostics()` & `get_safe_device()` with active CUDA kernel execution probe (protects RTX 5050 `sm_120` under mismatched PyTorch builds; unlocks CUDA under `.venv-gpu` PyTorch `2.11.0+cu128`). |
| **Existing M4 Frontend** | `frontend/src/` | Implemented & Tested (`7` Vitest files, `60` tests): Upload workflow, mode selection (`discrete_tracking`, `standalone_density`, `hybrid`), polling, cancellation, job history + purge, CSV/JSON/MP4 downloads, `VideoPlayerWithCanvas` HUD. Currently styled in generic dark glassmorphic CSS (`glass.css`) with several static/hardcoded subpages (`models`, `live`, `settings`). |

---

## 2. Concrete API Contract Inventory

Every endpoint below was verified directly in `crowdflow_dna/api/routes/system.py` and `crowdflow_dna/api/routes/inference.py`, and cross-referenced against `frontend/src/api/client.ts` and `tests/test_api_system.py` / `tests/test_api_jobs.py`.

| Method | URL | Request | Response Schema | Error Responses | Impl. | Tested | M4 UI Uses? |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `GET` | `/health` | None | `HealthStatus` (`status`, `timestamp`, `version`) | `400`, `500` `ErrorResponse` | Yes | Yes | Yes (`SystemStatusCard`, `Settings`) |
| `GET` | `/health/live` | None | `LiveStatus` (`status: "alive"`) | `400`, `500` | Yes | Yes | Yes (`apiClient.getLive()`, `Settings` previously hardcoded `200 OK`!) |
| `GET` | `/health/ready` | None | `ReadyStatus` (`status`, `model_loaded`, `device`) | `400`, `500` | Yes | Yes | Yes (`SystemStatusCard`, `Settings`) |
| `GET` | `/version` | None | `VersionInfo` (`api_version`, `engine_version`) | `400`, `500` | Yes | Yes | Yes (`SystemStatusCard`, `Settings`) |
| `GET` | `/api/v1/stream` | None | `text/event-stream` (`connection`, `heartbeat`) | N/A | Yes | No | Partial (`RealtimeProvider` uses relative `/api/v1/stream`, which misses `:8000` in Vite dev mode without proxy/base URL) |
| `GET` | `/jobs` | None | `List[JobResponse]` (newest first) | `500` | Yes | Yes | Yes (`DashboardPage`, `JobHistoryPage`) |
| `POST` | `/inference` | `multipart/form-data`: `file` (`.mp4`/`.avi`), `enable_calibration` (bool), `enable_density_estimation` (bool), `counting_mode` (`discrete_tracking` \| `standalone_density` \| `hybrid`) | `202` `JobResponse` | `400` bad ext, `413` > 200MB, `422` validation, `500` | Yes | Yes | Yes (`InferencePage` — though note it passes `enableCalibration` while `InferenceService` enforces fail-closed Mode A unless GCPs supplied!) |
| `GET` | `/jobs/{job_id}` | Path: `job_id` | `JobResponse` | `404` | Yes | Yes | Yes (`DashboardPage`, `pollJob`) |
| `GET` | `/jobs/{job_id}/results` | Path: `job_id` | `InferenceResultDTO` | `400` not completed, `404` | Yes | Yes | No (`getJob` includes `result`) |
| `GET` | `/jobs/{job_id}/video` | Path: `job_id` | `video/mp4` (`Accept-Ranges: bytes`) | `400` not completed, `404` | Yes | Yes | Yes (`OutputVideoCard`) |
| `GET` | `/jobs/{job_id}/video/annotated` | Path: `job_id` | `video/mp4` | `400`, `404` | Yes | No | No (alias) |
| `GET` | `/jobs/{job_id}/export/csv` | Path: `job_id` | `text/csv` attachment (17 cols) | `400` not completed, `404` | Yes | Yes | Yes (`OutputVideoCard`) |
| `GET` | `/jobs/{job_id}/export/json` | Path: `job_id` | `application/json` attachment | `400` not completed, `404` | Yes | Yes | Yes (`OutputVideoCard`) |
| `DELETE` | `/jobs/{job_id}` | Path: `job_id` | `JobResponse` (`status: "cancelled"`) | `400` terminal state, `404` | Yes | Yes | Yes (`InferencePage`, `DashboardPage`) |
| `DELETE` | `/jobs/{job_id}/purge` | Path: `job_id` | `{ job_id, purged }` | `400` if running, `404` | Yes | Yes | Yes (`JobHistoryPage`) |

### Backend Observations Crucial for Accurate UI Behavior
1. **No `/api/v1` prefix on REST routes:** Routes live at `/jobs`, `/inference`, `/health`, etc. (`env.ts` in M4 correctly sets `API_BASE_URL` to `'http://localhost:8000'` in dev or `''` in static prod). Do **not** port the broken `/api/v1` base URL from the reference shell.
2. **Real persisted artifacts already exist on disk:** `data/jobs/` holds 13 completed jobs (PETS09 discrete/density/hybrid, MOT20-01 60f, MOT20-02 150f) with real `job.json` timelines and playable `annotated.mp4` videos. `data/raw/` holds real sample `.mp4` videos (`pets09_s2l1_real_sample.mp4`, `mot20_01_sample_60f.mp4`, `mot20_02_sample_150f.mp4`).
3. **Timeline data shape (what IS vs is NOT returned):**
   - `TimelineEntryDTO` **returns**: `frame_index`, `predictions` (`RiskPredictionDTO[]`), `status`, `scope`, `density_ped_m2`, `mean_speed_mps`, `pedestrian_count`, `active_tracks`, `unique_identities`, `bbox_coverage_proxy`, `flow_order_param`, `stagnant_ratio`, `counterflow_ratio`, `density_mode`, `region_measurements` (`RegionMeasurementDTO[]` — usually `global_scene`), `indicators` (`IndicatorDTO[]` — all 8 macro indicators), `density_assisted_count`, `density_map_count`, `estimation_method`.
   - `TimelineEntryDTO` **does NOT return** raw per-frame bounding box coordinates `[x, y, w, h]` or per-person tracks; bounding boxes, IDs, and HUD overlays are rendered directly into the annotated MP4 (`annotated.mp4`) by `FrameAnnotator`, while `VideoPlayerWithCanvas` draws a **frame-synchronized telemetry HUD** over `<video src="/jobs/{id}/video">`! This is why the reference shell's `generateSampleTracks()` was purely synthetic—M4 renders real detections into the MP4 video itself and synchronizes canvas telemetry HUD + scrubber + charts to `timeline`.
4. **No live webcam inference endpoint & no RTSP stream endpoint:** Live webcam capture (`getUserMedia`) runs purely in-browser. There is no WebSocket/HTTP per-frame inference endpoint for live camera streams, and no RTSP ingestion route.
5. **Calibration behavior:** `InferenceService.run_inference()` checks `calibration_config`. Without verified ground-control points supplied programmatically, `enable_calibration=True` safely falls back to **Mode A (`IMAGE_PROXY`)** (`calibration.is_calibrated = False`).
6. **Hardware/Checkpoint Diagnostics Gap (Small Clean Addition Needed):**
   - `/health/ready` currently returns only `{ status, model_loaded, device }`. It does **not** return PyTorch version, GPU model name, CUDA capability/build, or whether local checkpoints (`yolov8n.pt`, `models/density/csrnet_shanghaitech.{onnx,pth}`, `models/crowddna_rf_v1.joblib`) or local sample videos exist on disk.
   - Adding a lightweight, lazy `GET /system/diagnostics` endpoint (using existing `crowdflow_dna.device.get_device_diagnostics()` lazily inside the handler, so `import crowdflow_dna.api` remains free of heavy ML imports) + optional `POST /inference/sample` (or keeping upload + exposing sample info honestly) makes **Overview**, **Model Center**, and **Settings** 100% factual rather than hardcoding "RTX 5050 CPU Fallback" or "TensorRT 10.4".

---

## 3. Existing Frontend Limitations & Reference Shell Comparison

### M4 Frontend Limitations
- Uses dark glassmorphism (`glass.css`) inconsistent with the warm-neutral / golden `#FEAE0F` CrowdDNA design direction.
- `AppRouter` uses a fixed sidebar with legacy protected/placeholder routes (`/workflows`, `/explainability`, `/login`), and has no mobile drawer/navigation fallback.
- Product story is buried: landing on `/` shows raw job search inputs instead of explaining what CrowdDNA does, how the pipeline works, or how to analyze a video.
- `ModelCenterPage` hardcodes machine specs ("Safe CPU Fallback Active") even when running on CUDA `sm_120` in `.venv-gpu`.
- `SettingsPage` ignores `/health/live` actual status, hardcodes `200 OK`, and does not persist preferences to `localStorage` or apply them in Video Analysis.
- `LiveMonitorPage` defaults to synthetic animated dots and labels webcam preview "Active sensor detection proxy" despite no model running on webcam frames.
- `Overview` mixes `SampleJobData.ts` (`job-demo-crowd-8f3a`) alongside real jobs; it lacks dedicated Analytics and Spatial views derived from real job timelines.

### Reference Design Assets Worth Porting (Read-Only from `CrowdDNA`)
- Warm neutral tokens (`#FFFFFF` canvas, `#F5F4F1` surface, `#1C1917` ink, `#FEAE0F` primary gold, `#0B0F19` dark video/spatial viewport, sharp `0px` cards / `4px` buttons, `Space Grotesk` + `Space Mono`).
- Top navigation header + operational sub-bar structure (fixing the reference's `1280px` overlap and missing `<=768px` mobile menu!).
- Clean split-workspace layout for Video Analysis (player + synchronized waveform scrubber on left, live frame metrics & Fruin LoS spectrum + downloadable artifacts on right).
- **Explicitly Rejected from Reference:** Synthetic `generateSampleTracks()`, `Math.sin()` fake charts, fake RTSP channels, `alert()` export stubs, fake TensorRT/GPU temperatures, hardcoded `"38 TOTAL RUNS"`, and fake `pingHealth()`.

---

## 4. Integration Risks & Mitigations

| Risk | Mitigation |
| :--- | :--- |
| Breaking existing 7 Vitest files / 60 tests or API contracts | Preserve all existing API endpoints, DTO types, `data-testid` hooks where appropriate, and update/expand Vitest tests alongside UI changes. |
| Blocking Vite dev server vs FastAPI `:8000` SSE/API calls | Configure Vite `server.proxy` for `/api`, `/jobs`, `/health`, `/version`, `/system` (optional) AND keep `env.ts` `API_BASE_URL` clean; make `RealtimeProvider` connect via `buildUrl('/api/v1/stream')`. |
| Heavy ML imports slowing API startup or failing `test_api_import_remains_lightweight` | Keep `torch` / `crowdflow_dna.device` imports strictly lazy inside route functions, never at module top level. |
| Presenting experimental indicators as validated predictions | Label all 8 macro indicators and risk scores explicitly as `UNVALIDATED_EXPERIMENTAL_HEURISTIC` in UI copy and tooltips; honor `IMAGE_PROXY` vs `PHYSICAL` calibration state. |
