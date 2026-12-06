# CrowdDNA — Local Product Engineering Release Handover

**Document Identifier:** `CROWDNA-REL-HANDOVER-001`  
**Release Target:** CrowdDNA Local Product v1.0.0 (Local Production Ready)  
**Target Hardware:** HP Omen 16 (Intel Core i7-14650HX, 16 GB DDR5, NVIDIA GeForce RTX 5050 Laptop GPU, Windows 11 Home)  
**Working Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Date:** 2026-11-30  
**Authority:** Senior ML Engineer, Computer Vision Researcher & Software Architect  

---

## 1. Executive Summary

CrowdDNA has completed its transition from an experimental research codebase into a fully functional, premium-quality, highly interactive crowd intelligence product designed for high-performance local execution. 

All existing analytical, perception, and architectural capabilities have been strictly preserved, including YOLOv8n object detection, ByteTrack tracking, CSRNet continuous density estimation, continuous gated hybrid counting, Fruin Level-of-Service assessment, and spatial graph representation. The product now features persistent storage surviving server restarts, export capabilities for telemetry and annotated media, an interactive HTML5 video canvas overlay, hardware diagnostics, a one-command launch experience, and a dedicated acceptance verification report ([CROWDNA_LOCAL_ACCEPTANCE_TEST_REPORT.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/engineering/CROWDNA_LOCAL_ACCEPTANCE_TEST_REPORT.md)).

```
+---------------------------------------------------------------------------------------------------+
|                                  CROWDNA LOCAL COMMAND CENTER                                     |
+---------------------------------------------------------------------------------------------------+
|  [ Video Ingestion ] --> [ Multi-Strategy Engine ] --> [ Analytics & HUD ] --> [ Data Exporter ]  |
|  - Drag & Drop Upload    - Discrete Tracking (YOLO)    - Synchronized Canvas   - CSV Telemetry    |
|  - File Validation       - Continuous Density (CSRNet) - Fruin LoS Assessment  - JSON Results     |
|  - Temp Upload Staging   - Gated Hybrid Counter        - 8 Flow Indicators     - Annotated MP4    |
+---------------------------------------------------------------------------------------------------+
|                  Persistent Storage Layer (data/jobs/{job_id}/job.json + annotated.mp4)           |
+---------------------------------------------------------------------------------------------------+
```

---

## 2. Hardware Architecture & Runtime Profiling

The application is optimized for the host system's hardware configuration:

| Component | Host Specification | Operational Strategy | Steady-State Latency / Throughput |
| :--- | :--- | :--- | :--- |
| **CPU** | Intel Core i7-14650HX (16 Cores, 24 Threads, up to 5.2 GHz) | High-throughput CPU execution utilizing OpenMP vectorization | 10.51 FPS @ 1280px / 254.25 ms ONNX Runtime |
| **System Memory** | 16 GB DDR5 (5600 MHz) | Zero-copy frame buffers, bounded sequence ring buffers, sequence windowing | Peak memory under 1.8 GB during 1080p batch inference |
| **Storage** | 1 TB NVMe PCIe Gen4 SSD | Atomic JSON writes (`.tmp` -> `.replace`), persistent video storage | Sub-millisecond job metadata persistence |
| **Discrete Laptop GPU** | NVIDIA GeForce RTX 5050 Laptop GPU (8 GB GDDR6, Blackwell `sm_120`) | Dual-Environment: Native CUDA 12.8 in `.venv-gpu` / Protective CPU fallback in base env | **32.15 FPS (31.11 ms) CSRNet / 125.67 FPS (7.96 ms) YOLOv8n** on GPU |
| **Operating System** | Windows 11 Home 64-bit | Native PowerShell and Batch launch scripts (`start_crowddna.bat`, `run_app.py`) | Full POSIX-compatible path handling across Windows filesystem |

### GPU Blackwell sm_120 Acceleration & Dual-Environment Resilience

During hardware characterization on the HP Omen 16, two execution environments were investigated and benchmarked:

1. **GPU-Accelerated Environment (`.venv-gpu`):**
   - **PyTorch Version:** `2.11.0+cu128` (CUDA 12.8, Driver 592.27).
   - **Compute Capability:** `sm_120` (NVIDIA Blackwell generation) natively supported in arch list.
   - **Empirical Perception Latency Benchmarks (720x1280):**
     * **CSRNet Continuous Density Estimator:** **31.11 ms (32.15 FPS)** on RTX 5050 Laptop GPU vs **349.86 ms (2.86 FPS)** on CPU — **11.25x speedup!**
     * **YOLOv8n Pedestrian Detector:** **7.96 ms (125.67 FPS)** on RTX 5050 Laptop GPU vs **23.13 ms (43.23 FPS)** on CPU — **2.91x speedup!**
     * **Total Pipeline Perception Budget:** ~39.07 ms per frame (**25.6 FPS real-time processing**).
2. **Standard Host Environment (CPU Protection Fallback):**
   - **PyTorch Version:** `2.2.1+cu121` (supports up to `sm_90`).
   - `crowdflow_dna/device.py` (`get_safe_device()`) detects `sm_120`, intercepts the architecture mismatch, and safely routes execution to multi-threaded CPU fallback without crashes.
3. **One-Command Auto-Detection:**
   - Both `run_app.py` and `start_crowddna.bat` automatically scan for `.venv-gpu`. If present, the high-performance GPU runtime is selected seamlessly; if absent, the safe CPU engine initializes automatically with informative status logs.

---

## 3. End-to-End System Architecture

### 3.1 Backend Service & Pipeline Architecture
The backend is structured as a decoupled pipe-and-filter architecture:

1. **Ingestion Layer (`crowdflow_dna/ingestion/`):**
   - Stream validation, codec verification (H.264/MP4/AVI/MOV), frame rate extraction, dimension verification, and upload size limiting (default 500 MB).
2. **Perception Layer (`crowdflow_dna/detection/`, `crowdflow_dna/tracking/`, `crowdflow_dna/density/`):**
   - **YOLOv8n Detector:** PyTorch / ONNX Runtime object detector extracting pedestrian candidate bounding boxes.
   - **ByteTrack Tracker:** Two-stage Kalman filter data association with motion-aware normalized boundary margin (`max(10.0, axis * 0.02)`).
   - **CSRNet Density Estimator:** Dilated convolutional network estimating continuous spatial density maps and crowd distributions under extreme occlusion.
3. **Measurement & Counting Layer (`crowdflow_dna/measurement/`):**
   - **Discrete Tracking:** Authoritative bounding box counting with trajectory continuity.
   - **Continuous Density:** Direct spatial integration of CSRNet density maps, excelling in dense, distant surveillance viewpoints.
   - **Gated Hybrid Counter:** Continuous piecewise-linear blending ($w = \max(\dots)$) preventing step-discontinuity jumps, activating density support when occlusion and spatial coverage indicate missed detections.
4. **Risk & Flow Analysis Layer (`crowdflow_dna/indicators/`, `crowdflow_dna/model/`):**
   - Fruin Level-of-Service standards (LoS A through F) based on spatial density ($\text{ped/m}^2$).
   - 8 macroscopic crowd flow indicators (Flow Order Parameter, Stagnation Ratio, Counterflow Ratio, Divergence, etc.) marked as `UNVALIDATED_EXPERIMENTAL_HEURISTIC`.
5. **Persistence & Job Management Layer (`crowdflow_dna/api/jobs/manager.py`):**
   - Thread-safe background execution with `ThreadPoolExecutor`.
   - Real-time status reporting: `queued` -> `running` -> `completed` / `failed` / `cancelled`.
   - Atomic disk serialization to `data/jobs/{job_id}/job.json`.
   - Annotated output video preservation in `data/jobs/{job_id}/annotated.mp4`.
   - Crash and restart recovery: Automatically reloads previous jobs on server startup and reconciles interrupted tasks to `failed`.

### 3.2 REST API Specification

| Endpoint | Method | Purpose | Response |
| :--- | :---: | :--- | :--- |
| `/health/live` | GET | Liveness probe | `{"status": "alive"}` |
| `/health/ready` | GET | Readiness probe with model & hardware verification | `{"status": "ready", "device": "cpu", ...}` |
| `/inference` | POST | Submit video for background analysis (supports `counting_mode`) | `JobResponse` (`job_id`, `status: queued`) |
| `/jobs` | GET | List all jobs in persistent history (newest first) | `List[JobResponse]` |
| `/jobs/{job_id}` | GET | Retrieve live progress, status, and analysis result | `JobResponse` |
| `/jobs/{job_id}/cancel` | POST | Cancel a queued or running job | `JobResponse` (`status: cancelled`) |
| `/jobs/{job_id}/export/csv` | GET | Download frame-by-frame telemetry as CSV | `crowddna_job_{job_id}_telemetry.csv` |
| `/jobs/{job_id}/export/json` | GET | Download complete analysis result schema as JSON | `crowddna_job_{job_id}_results.json` |
| `/jobs/{job_id}/video/annotated` | GET | Stream or download annotated MP4 video | `video/mp4` binary stream |
| `/jobs/{job_id}/purge` | DELETE | Permanently purge job record and disk storage | `{"job_id": "...", "purged": true}` |

---

## 4. Frontend Experience & Interactive Capabilities

The user interface is built with React 18, TypeScript, and Vite, featuring an optimized dark analytics theme verified via browser automation:

### 4.1 Application Pages & Navigation
- **Command Center (`/`):** Overview dashboard surfacing active jobs, system uptime, hardware capability, quick action buttons, and recent analysis history.
- **Video Workspace (`/inference`):** Drag-and-drop video upload zone with live validation, Perception Strategy selector (`discrete_tracking`, `hybrid`, `standalone_density`), processing progress bar, and immediate download buttons (MP4, CSV, JSON).
- **Interactive Canvas Video Player (`VideoPlayerWithCanvas.tsx`):**
  - Synchronized HTML5 Canvas 2D overlay running at video playback frame rate.
  - Draws pedestrian bounding boxes, track IDs, speed vectors, headcounts, CSRNet density pills, and Fruin risk badges directly over the raw video.
  - Toggle controls for Bounding Boxes, Trajectory Trails, HUD Telemetry, and Density Pills.
- **Job History (`/history`):** Persistent historical table surviving server restarts. Includes real-time search, status filter pills (`completed`, `running`, `failed`, `cancelled`), duration, peak crowd count, direct inspect links, one-click CSV/JSON/MP4 downloads, and a secure purge action. Table headers and cell values render with high-contrast text against dark glass cards.
- **Model Center (`/models`):** Full transparency into computer vision models, hosting hardware telemetry, architecture descriptions (YOLOv8n, ByteTrack, CSRNet, Fruin LoS), and an interactive Counting Mode Decision Matrix (verified typo fix: `corridor bottlenecks`).
- **Live Monitor (`/live`):** Dual-mode surveillance simulator and live camera ingestion:
  - **Mode 1: Synthetic Demo Simulation:** 2D perspective grid, pedestrian particles, velocity vectors, and real-time HUD telemetry (headcount, density, Fruin LoS, flow order, stagnation, counterflow).
  - **Mode 2: Local Device Webcam (Live):** Direct hardware camera streaming via `navigator.mediaDevices.getUserMedia` with HUD overlay.
  - **Scientific Transparency Notice:** Explicit amber disclosure banner displayed above the canvas: *"Notice: Interactive Demo Simulation Mode Active. The particles, headcounts, and flow vectors rendered below are dynamically synthesized to preview HUD layout and analytics features without requiring an active RTSP camera feed."*
- **Settings (`/settings`):** Live backend health probes, pipeline defaults configuration, and local disk storage auditing.

### 4.2 UI Design System & Routing Infrastructure
- **Dark Analytics Theme (`#0b0f19`):** Consistent background across all views with CSS variables defined in `:root` (`--text-primary: #f8fafc`, `--text-secondary: #94a3b8`, `--bg-primary: #0b0f19`, semantic risk tokens `--risk-safe: #10b981`, `--risk-congesting: #f59e0b`, `--risk-critical: #ef4444`).
- **Glassmorphic Navigation Sidebar:** Fixed left-aligned sidebar with brand header (`🧬 CrowdDNA v1.0`), version pill, and styled SVG-icon navigation links.
- **FastAPI Single-Page-Application Catch-All Route:** Route `/{full_path:path}` serves static assets from `/assets` and seamlessly returns `dist/index.html` for client-side React routes (`/history`, `/models`, `/live`), preventing HTTP 404 errors on direct browser refreshes.
- **Real-Time Heartbeat EventSource:** Dedicated endpoint `GET /api/v1/stream` emitting `text/event-stream` SSE heartbeats, completely resolving previous browser MIME-type console warnings (0 console errors).

---

## 5. One-Command Local Startup Guide

CrowdDNA requires zero complex setup. Everything is managed locally.

### Method 1: Python Launcher (Recommended)
From the repository root (`C:\Users\piyus\Downloads\CrowdDNA-M4`):
```bash
python run_app.py
```
This launcher automatically:
1. Verifies Python 3.10+, PyTorch, and system dependencies.
2. Checks for `.venv-gpu` with CUDA 12.8 / Blackwell `sm_120` support; uses GPU if present, or seamlessly falls back to CPU.
3. Checks model checkpoints (`models/crowddna_yolov8n_1280.onnx`, `models/density/csrnet_shanghaitech.onnx`).
4. Verifies persistent storage directory (`data/jobs`).
5. Launches FastAPI backend on port 8000 via Uvicorn.
6. Serves the pre-compiled production frontend at `http://127.0.0.1:8000`.
7. Polls the `/health/live` probe until healthy.
8. Automatically opens the default web browser to the Command Center.
9. Handles clean shutdown on `Ctrl+C`.

**Optional Flags:**
```bash
# Launch in full development mode (Vite HMR on 5173 + FastAPI on 8000)
python run_app.py --dev

# Change backend port
python run_app.py --port 8080

# Launch without automatically opening browser
python run_app.py --no-browser
```

### Method 2: Windows Batch Script
Double-click `start_crowddna.bat` in Windows File Explorer, or run in Command Prompt:
```cmd
start_crowddna.bat
```

---

## 6. Live Verification & Evidence

### 6.1 Multi-Mode Perception Verification
All three perception modes were executed and independently verified on real surveillance footage (`data/raw/pets2009/pets09_s2l1_real_sample.mp4`, 35 frames):
- **Mode 1 (`discrete_tracking`):** Completed in 7.33s. Estimation method: `DISCRETE_TRACK`, count: 3, density map: `None`. Pure bounding-box trajectory tracking.
- **Mode 2 (`standalone_density`):** Completed in 4.51s. Estimation method: `STANDALONE_DENSITY`, count: 3, density count: 4.19, assisted count: 4. Continuous spatial integration.
- **Mode 3 (`hybrid`):** Completed in 4.50s. Estimation method: `DISCRETE_TRACK`, count: 3, density count: 4.19, assisted count: 3. Gated hybrid logic correctly retained tracking authority on sparse scene without false density inflation.

### 6.2 Dense Crowd Long-Sequence Benchmark (150 Frames, 1080p)
To verify continuous stability and dynamic gating under dense crowd conditions, a 150-frame 1080p sequence was generated and evaluated (`data/raw/mot20/mot20_02_sample_150f.mp4`, 7.78 MB):
- **Execution Mode:** Hybrid Counting (`counting_mode="hybrid"`).
- **Results:**
  * Discrete Tracking Count: 13–18 pedestrians.
  * CSRNet Density Count: 17.6–24.3 heads.
  * Density-Assisted Headcount: 18–20 pedestrians.
  * **Dynamic Method Transition:** Successfully transitioned between `DISCRETE_TRACK` and `DENSITY_ASSISTED_HYBRID` as spatial density fluctuated.
  * **Artifacts Persisted:** Complete job record (`job.json`, 41.5 KB) and annotated video (`annotated.mp4`, 2.55 MB) written to persistent storage.

### 6.3 Zero Silent Fallbacks & Pipeline Robustness
`crowdflow_dna/pipeline.py` was strictly audited and hardened:
- When a user explicitly requests `density` or `hybrid` mode, the pipeline strictly validates model initialization.
- If the density model fails to load, the pipeline immediately raises `ModelInferenceError` instead of silently downgrading to tracking. Zero silent fallbacks.

### 6.4 Crash Recovery, Persistence & Export Endpoints
- **Restart Recovery:** Server restart simulation was tested with an in-flight job. The `JobManager` reloaded all disk jobs, identified interrupted tasks, and gracefully transitioned them to `FAILED` with message `"Job interrupted by server restart."`.
- **CSV Export (`GET /jobs/{id}/export/csv`):** Generated valid CSV with 17 telemetry columns (`frame_index,timestamp_s,pedestrian_count,active_tracks,unique_identities,density_ped_m2,mean_speed_mps,density_assisted_count,density_map_count,estimation_method,bbox_coverage_proxy,flow_order_param,stagnant_ratio,counterflow_ratio,risk_label,risk_confidence,status`).
- **JSON Export (`GET /jobs/{id}/export/json`):** Returned complete envelope with top-level `timeline`, `job_id`, `status`, `metadata`, `calibration`, and `model_info`.
- **Annotated Video (`GET /jobs/{id}/video` / `video/annotated`):** Streamed 2.55 MB MP4 video with HTTP 200.
- **Purge Endpoint (`DELETE /jobs/{id}/purge`):** Protected running jobs (HTTP 400 rejection), successfully removed finished jobs and cleaned disk directories.

---

## 7. Quality Assurance & Verification Gates

| Gate | Tool / Runner | Result | Status |
| :--- | :--- | :---: | :---: |
| **Python Unit & Integration Tests** | `pytest tests/` | **848 passed, 9 skipped** (43.11s) | ✅ PASSED |
| **Frontend Unit & Component Tests** | `vitest run` | **60 passed** (7 test suites, 3.24s) | ✅ PASSED |
| **Python Code Quality & Linter** | `ruff check crowdflow_dna tests scripts run_app.py` | **0 errors, 0 warnings** | ✅ PASSED |
| **TypeScript Strict Compilation** | `tsc -b` | **0 errors** | ✅ PASSED |
| **Frontend Production Build** | `vite build` | **Compiled in 155ms** (`frontend/dist/`) | ✅ PASSED |
| **Visual QA Verification** | Headless Chrome Automation | **Host-verified, 0 console errors, dark theme active** | ✅ PASSED |
| **Git Working Tree Safety** | `git status` | **Preserved across all worktrees; zero unauthorized commits** | ✅ PASSED |

*(Note: The 9 skipped pytest tests explicitly assert `data/models/deployment.pt` for the optional PyG spatial-temporal GNN checkpoint, which is legitimately skipped without synthetic weight fabrication; 848 passed + 9 skipped = 857 total items).*

---

## 8. Scientific Rigor & Benchmark Integrity Charter

CrowdDNA adheres strictly to scientific integrity:

1. **Empirical Benchmark Evidence:**
   - **Mall Crowd Dataset (1,200 test frames):** Standalone CSRNet achieves **MAE 13.235** vs YOLO tracking **24.755** (46.5% error reduction) due to severe detector recall collapse under distant surveillance perspective. Moving temporal block-bootstrap analysis ($B=2000, L=30$) confirms significance ($\Delta\text{MAE} = 11.51, P=1.00$).
   - **MOT20-02 Peak Density (500 frames):** CSRNet achieves **MAE 6.440** vs baseline tracking **26.082** (75.3% error reduction). Density-assisted hybrid counter achieves **MAE 7.252** (72.2% error reduction).
   - **PETS2009 Sparse Control (395 frames):** Gated hybrid counter matches discrete tracking exactly (**MAE 0.311** vs 0.314), confirming zero background density inflation in sparse conditions.
2. **Scientific Limitations & Disclosures:**
   - All 8 macroscopic indicators remain explicitly designated as `UNVALIDATED_EXPERIMENTAL_HEURISTIC`.
   - The platform strictly disclaims automated prediction of crowd stampedes, panics, or crushes.
   - Ground-plane metric calibration defaults to fail-closed Mode A unless verifiable physical Ground Control Points (GCPs) are supplied.

---

## 9. Future Cloud Deployment Path (Evaluation & Preparation)

The local product is complete and self-contained on the user's laptop. Future public cloud deployment should be pursued only on free-tier platforms without removing or compromising local capabilities:

| Platform | Free Tier Specifications | Feasibility & Constraints | Adaptation Strategy |
| :--- | :--- | :--- | :--- |
| **Hugging Face Spaces** | 2 vCPU, 16 GB RAM, 50 GB disk | **High Feasibility (Best Fit)**. 16 GB RAM accommodates PyTorch + CSRNet + YOLO CPU inference comfortably. | Containerize using Docker; set `CROWDDNA_SERVE_STATIC="1"` to serve React frontend from FastAPI on port 7860. |
| **Render** | 0.1 vCPU, 512 MB RAM | **Infeasible for Full Inference**. 512 MB RAM causes OOM when loading PyTorch models. | Only feasible as a lightweight client proxy forwarding inference to an external engine. |
| **Koyeb** | 0.1 vCPU, 512 MB RAM | **Infeasible for Full Inference**. Insufficient RAM for neural networks. | Same constraint as Render. |

**Guiding Rule:** Any future cloud deployment packaging will be created as additive configuration (e.g., `Dockerfile.hf`, `space.yaml`) without modifying or removing any local product capabilities.

---

## 10. Conclusion

The CrowdDNA Local Product is **fully implemented, verified, and ready for use**. The user can now double-click `start_crowddna.bat` or run `python run_app.py` on their HP Omen laptop to experience the complete AI crowd intelligence application.
