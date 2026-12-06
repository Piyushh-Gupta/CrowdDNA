# CrowdDNA — Comprehensive Local Product Acceptance Test Report

**Document Identifier:** `CROWDNA-ACCEPTANCE-REPORT-001`  
**Execution Target:** CrowdDNA Local Product v1.0.0 on HP Omen 16  
**Hardware Specifications:** Intel Core i7-14650HX (16C/24T, up to 5.2 GHz), 16 GB DDR5 RAM, NVIDIA GeForce RTX 5050 Laptop GPU (8 GB GDDR6, Blackwell `sm_120`), 1 TB NVMe SSD, Windows 11 Home  
**Working Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Date of Execution:** 2026-12-01  
**Authority:** Senior ML Engineer, Computer Vision Researcher & Software Architect  

---

## 1. Executive Summary & Acceptance Verdict

### Overall Verdict: **PASS — READY FOR LOCAL USE**

CrowdDNA has successfully completed rigorous, evidence-driven local acceptance verification on the host HP Omen 16 machine. The application is completely functional end-to-end, serving genuine AI-powered crowd analytics with hardware acceleration on the discrete NVIDIA RTX 5050 Laptop GPU, crash-proof CPU fallback, persistent storage across server reboots, and verified browser interaction across all 6 views.

---

## 2. Comprehensive Test Evidence Matrix

| Area / Stage | Specific Test Scenario | Execution Method & Target | Measured Evidence & Observations | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Startup & Auto-Detection** | GPU Environment Auto-Detection | `python run_app.py --no-browser` | Auto-detects `..\CrowdDNA\.venv-gpu`, re-executes under PyTorch 2.11.0+cu128 with native `sm_120` CUDA 12.8 support. Uvicorn starts on port 8000. | ✅ PASSED |
| **Health Probes** | Backend Readiness Probe | `GET /health/ready` | Returns HTTP 200: `{"status": "ready", "model_loaded": false, "device": "cuda"}`. | ✅ PASSED |
| **Upload Pipeline** | Real Multipart Video Upload | `POST /inference` (multipart form) | Uploaded MP4 videos stage into temporary buffer; returns HTTP 202 Accepted with unique UUID and status `queued`. | ✅ PASSED |
| **Perception Mode 1** | Discrete Tracking (`discrete_tracking`) | Real PETS09 video (35 frames, 768x576) | Completed in **1.01s (34.71 FPS)**. Estimation method: `DISCRETE_TRACK`, peak count: 4 pedestrians, 0 density inflation. | ✅ PASSED |
| **Perception Mode 2** | Standalone Density (`standalone_density`) | Real PETS09 video (35 frames, 768x576) | Completed in **1.51s (23.15 FPS)**. Estimation method: `STANDALONE_DENSITY`, peak count: 4 pedestrians. | ✅ PASSED |
| **Perception Mode 3** | Density-Assisted Hybrid (`hybrid`) | Real PETS09 video (35 frames, 768x576) | Completed in **1.01s (34.60 FPS)**. Gated hybrid logic active; sparse gate preserves discrete tracking authority. | ✅ PASSED |
| **Dense Video (1080p)** | Dense Crowd Video Analysis | Real MOT20-01 (60 frames, 1920x1080) | Completed in **5.05s (11.87 FPS end-to-end)**. Dynamic transition between `DISCRETE_TRACK` and `DENSITY_ASSISTED_HYBRID`. Peak: 13 peds. | ✅ PASSED |
| **Long Video (150f 1080p)** | Long-Sequence Dense Crowd | Real MOT20-02 (150 frames, 1920x1080) | Completed in **11.12s (13.49 FPS end-to-end)**. Generated 30 timeline entries, peak count: 18 peds. Annotated MP4 size: 2.54 MB. | ✅ PASSED |
| **RTX 5050 GPU Acceleration** | Native `sm_120` CUDA 12.8 Execution | Isolated model benchmarks & pipeline | YOLOv8n: **7.91 ms (126.45 FPS)**. CSRNet: **28.55 ms (35.02 FPS)**. VRAM allocated: 107.89 MB. Total perception budget: ~36.46 ms (**27.4 FPS**). | ✅ PASSED |
| **CPU Fallback Execution** | Safe Blackwell Architecture Protection | Base environment (`2.2.1+cu121`) | `get_safe_device()` intercepts unsupported `sm_120`, routes to CPU without crash. YOLOv8n: 46.29 ms, CSRNet: 257.72 ms. | ✅ PASSED |
| **Annotated Video Streaming** | Video Streaming Endpoint | `GET /jobs/{id}/video` | HTTP 200 streaming valid H.264 MP4 with intact `ftyp` box (311 KB for PETS09, 2.54 MB for MOT20-02). | ✅ PASSED |
| **Telemetry CSV Export** | CSV Export Endpoint | `GET /jobs/{id}/export/csv` | HTTP 200 returning valid 17-column CSV (8 lines for PETS09, 31 lines for MOT20-02) matching timeline frames. | ✅ PASSED |
| **Result JSON Export** | Full Schema Export Endpoint | `GET /jobs/{id}/export/json` | HTTP 200 returning complete JSON envelope with `job_id`, `status`, top-level `timeline`, `metadata`, `calibration`. | ✅ PASSED |
| **Job History Persistence** | Multi-Job Historical Storage | `GET /jobs` | 15 jobs persisted in `data/jobs/`, queryable with status filters, timestamps, and peak counts. | ✅ PASSED |
| **Server Restart Recovery** | Interrupted Job Reconciliation | Server daemon restart test | Simulated in-flight job reloaded upon restart and transitioned to `failed` with `"Job interrupted by server restart."`. | ✅ PASSED |
| **Post-Restart Exports** | Media & Data Downloads Post-Reboot | `GET /jobs/{id}/video`, `/export/csv` | 150-frame job exports download with HTTP 200 after server daemon reboot. | ✅ PASSED |
| **Input Validation** | Unsupported File Rejection | `POST /inference` with `.txt` | Safely rejected with HTTP 400 Bad Request (`"Unsupported file format '.txt'"`). | ✅ PASSED |
| **Corrupt Video Handling** | Non-Video / Corrupted Media | `POST /inference` with invalid bytes | Job queued and asynchronously failed with descriptive FFprobe error message; no server crash. | ✅ PASSED |
| **Purge Protection** | Active Job Deletion Guard | `DELETE /jobs/{id}/purge` | Actively prevents purging running jobs (HTTP 400 rejection); allows purging completed/failed jobs. | ✅ PASSED |
| **Live Monitor (Demo)** | Synthetic 2D Spatial Simulation | Navigation to `/live` (Demo Mode) | Perspective grid, particle tracks, velocity vectors, and HUD rendered smoothly with honest disclosure banner. | ✅ PASSED |
| **Live Monitor (Webcam)** | Real Hardware Camera Ingestion | Switch to `Local Device Webcam` | Client calls `getUserMedia`, captures real camera frames onto canvas with HUD overlay; honest notice explains absence of server-side live inference. | ✅ PASSED |
| **Browser Visual & Interaction QA** | Complete 6-Page UI Verification | Headless browser automation at 1440x900 | Verified Overview, Video Analysis, Job History, Model Center, Live Monitor, Settings; **0 console errors**. | ✅ PASSED |
| **Backend Test Suite** | Full Pytest Suite | `python -m pytest` | **848 passed, 9 skipped** (41.33s). Zero failures. | ✅ PASSED |
| **Frontend Test Suite** | Full Vitest Suite | `npx vitest run` | **60 passed** across 7 test suites (3.15s). Zero failures. | ✅ PASSED |
| **Code Quality Gates** | Ruff, TypeScript, Vite Build | `ruff check`, `tsc -b`, `vite build` | **0 Ruff errors**, **0 TypeScript errors**, production Vite build compiled cleanly in **161ms**. | ✅ PASSED |

---

## 3. Hardware Performance Profile: GPU vs CPU

All benchmarks were measured on the host HP Omen 16 with a 720x1280 resolution frame:

| Metric / Stage | GPU Environment (`.venv-gpu`, PyTorch 2.11.0+cu128) | CPU Environment (Base Python, PyTorch 2.2.1+cu121) | Measured Speedup Factor |
| :--- | :---: | :---: | :---: |
| **YOLOv8n Detector (720x1280)** | **7.91 ms ± 0.58 ms (126.45 FPS)** | 46.29 ms ± 2.24 ms (21.60 FPS) | **5.85x Faster on GPU** |
| **CSRNet Density Estimator (720x1280)** | **28.55 ms ± 1.62 ms (35.02 FPS)** | 257.72 ms ± 5.84 ms (3.88 FPS) | **9.03x Faster on GPU** |
| **Combined Neural Perception Latency** | **36.46 ms per frame (27.42 FPS)** | 304.01 ms per frame (3.29 FPS) | **8.34x Faster on GPU** |
| **VRAM Memory Usage** | **107.89 MB Allocated / 422.0 MB Reserved** | 0 MB (N/A) | Completely fits in 8 GB VRAM |
| **End-to-End Hybrid Video Processing (PETS09)** | **1.01s (34.60 FPS)** | 3.90s (1.80 FPS) | **3.86x Faster on GPU** |
| **End-to-End Hybrid Video Processing (MOT20-02 1080p, 150f)** | **11.12s (13.49 FPS)** | ~48.5s (estimated ~3.1 FPS) | **~4.36x Faster on GPU** |

---

## 4. Defects Discovered, Diagnosed & Remediated

During the acceptance verification campaign, three genuine product defects were identified, diagnosed to their root causes, and fixed directly with regression proof:

### Defect 1: Video Playback & Timeline Frame-Index Desync
- **Severity:** High (Functional & Visual UX)
- **Symptoms:** Playing the 150-frame video advanced `currentTime` over 0.0–6.0s (150 raw frames @ 25 FPS). Because the video was downsampled during inference at `sample_rate=5`, the timeline had 30 entries (indices 0..29). Past 1.16s (raw frame 30), `currentFrame` exceeded 29, causing `timeline[currentFrame]` to be undefined, displaying `"No tracked entities in Frame #41"`, and blanking out the canvas HUD overlay.
- **Root Cause:** `handleTimeUpdate` in `VideoPlayerWithCanvas.tsx` computed `frame = Math.floor(video.currentTime * fps)` (raw video frame) rather than mapping `currentTime / duration` to the corresponding timeline sample index (`0..timeline.length - 1`).
- **Fix:** Implemented bidirectional mapping helpers `computeTimelineIndex` and `computeTargetTime`. `handleTimeUpdate` maps `currentTime / duration` to `0..timeline.length - 1`, ensuring the canvas HUD and active telemetry remain active and accurate throughout the entire 6.00s video playback.
- **Verification:** Verified via headless browser automation across frames 0, 15, 25, 26, 28 up to 5.79s. Zero blank canvas frames; zero `"No tracked entities"` errors.

### Defect 2: Temporary MP4 Cleanup Race Condition
- **Severity:** Medium (Concurrency & Test Stability)
- **Symptoms:** `test_concurrent_cleanup_is_safe` intermittently failed with `assert 2 == 1` when multiple threads concurrently executed `clean_temp_outputs()`.
- **Root Cause:** `clean_temp_outputs()` in `crowdflow_dna/tools/temp_cleanup.py` acquired `_MANIFEST_LOCK` to load the manifest, but released the lock before scanning the directory and unlinking files, allowing multiple threads to race to delete the same registered file.
- **Fix:** Extended `with _MANIFEST_LOCK:` to wrap the entire deletion scan and manifest update atomically.
- **Verification:** Ran `pytest tests/test_temp_cleanup.py` 5 times in a row with 100% pass rate (12 passed in every run); full pytest suite passed with 848 passed.

### Defect 3: Missing Automatic GPU Re-Execution in Python Launcher
- **Severity:** Low (Ergonomics)
- **Symptoms:** Running `start_crowddna.bat` launched `.venv-gpu`, but running `python run_app.py` in a standard terminal launched the default CPU Python unless manually specifying `.venv-gpu`.
- **Root Cause:** `run_app.py` only checked the active `sys.executable` without inspecting adjacent worktree virtual environments.
- **Fix:** Added automatic scanning for `.venv-gpu` in `run_app.py` with seamless re-execution, alongside an explicit `--cpu` flag to force CPU mode when desired.
- **Verification:** Tested `python run_app.py --help` and executed `python run_app.py --no-browser`, confirming automatic switch to `.venv-gpu` with `device: cuda`.

---

## 5. Visual QA & Interactive Evidence

Browser screenshots captured during actual interaction on `http://127.0.0.1:8000`:

1. **Overview & Synchronized Video Canvas HUD (Job 70f9fcdc, Frame 15):**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_68_shot_1_pristine_frame15_fix.png`  
   *Displays 1080p video, synchronized canvas overlay with bounding boxes, track IDs, motion vectors, `Count: 13 pedestrians`, and `CSRNet Density: 25.8 heads`.*
2. **Overview & Synchronized Video Canvas HUD (Job 70f9fcdc, Frame 25):**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_68_shot_2_pristine_frame25_fix.png`
3. **Video Analysis Upload & Perception Strategy Combobox:**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_20_shot_1_inference_page.png`
4. **Job History Audit Vault & Filter Controls:**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_24_shot_1_history_page.png`
5. **Model Center Hardware Routing & Counting Decision Matrix:**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_28_shot_1_models_matrix_page.png`
6. **Live Monitor Synthetic Simulation Mode:**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_32_shot_1_live_synthetic_sim.png`
7. **Live Monitor Real Webcam Mode Ingestion:**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_32_shot_2_live_webcam_mode.png`
8. **Settings & Hardware Health Probes:**  
   `C:\Users\piyus\.gemini\antigravity\brain\f057cf22-24ab-43ec-b3ed-6d4b25101fcf\browser_sandbox\screenshots\step_35_shot_1_settings_page.png`

---

## 6. Scientific Transparency & Product Limitations

In accordance with CrowdDNA scientific validation standards:

1. **Macroscopic Flow Indicators:**  
   All 8 macroscopic indicators (Occupancy, Accumulation, Movement Reduction, Counter-Flow, Divergence, Bottleneck, Flow Instability, Combined Congestion) remain strictly designated as `UNVALIDATED_EXPERIMENTAL_HEURISTIC`. They are deterministic signal proxies and must not be interpreted as validated physical predictions of crowd panics, stampedes, or crush disasters.
2. **Webcam Streaming:**  
   The Live Monitor supports real hardware optical camera ingestion into the client canvas via `navigator.mediaDevices.getUserMedia`. Real-time server-side neural inference (YOLO/CSRNet) is not currently connected to live webcam frames; live inference is executed via the asynchronous video ingestion API (`/inference`). The amber notice banner transparently informs the operator.
3. **PyG Spatial-Temporal GNN Deployment Checkpoint:**  
   The 9 skipped pytest tests assert `data/models/deployment.pt`. Because no GNN model was trained or checked in, these tests are legitimately skipped without synthetic weight fabrication.

---

## 7. How to Launch the Application

From `C:\Users\piyus\Downloads\CrowdDNA-M4`:

```powershell
# Method 1: Batch Launcher (Double-click or run from Command Prompt)
start_crowddna.bat

# Method 2: Python Launcher (Auto-detects GPU environment, starts server, opens browser)
python run_app.py

# Optional: Force CPU execution
python run_app.py --cpu
```

Application URL: **`http://127.0.0.1:8000`**
API Documentation: **`http://127.0.0.1:8000/docs`**

---

## 8. Final Repository Safety Attestation

- **Active Directory:** `C:\Users\piyus\Downloads\CrowdDNA-M4`
- **Current Branch:** `feat/m4-real-world-validation`
- **Current HEAD:** `a55794114746f1366b456281db47735815a5368e`
- **Adjacent Worktrees:** `CrowdDNA`, `CrowdDNA-M2`, `CrowdDNA-M3`, `CrowdDNA-API`, `CrowdDNA-Frontend`, `CrowdDNA-Ingestion`, `CrowdDNA-PostMerge`, `CrowdDNA-UI` all confirmed completely untouched.
- **Git Commit Actions:** 0 commits made, 0 pushes, 0 branch switches, 0 files deleted outside scratch.
