# CrowdDNA M9.8F — Final Integration & Acceptance Report

## 1. Executive Summary & Explicit Release Readiness Verdict

- **Branch & Baseline:** `feat/m98f-final-integration` created cleanly from verified `origin/develop` baseline `eb65efb` (post-M9.8E merge PR #133).
- **Verdict:** **`M9.8_ENGINEERING_COMPLETE_WITH_DISCLOSED_LIMITATIONS`** — Conditionally ready for controlled single-operator local deployment (`127.0.0.1:8000`) with frozen M5 perception, authenticated M9 security isolation, verified live-to-archive passage parity, deterministic `<= 35 ms` spatial-temporal risk runtime latency, and clean resource disposal.
- **Blocking Gaps / Unresolved Limitations Disclosed Without Threshold Relaxation:**
  1. **Physical Webcam Populated Capture (`HP True Vision FHD Camera`):** Local hardware probe via OpenCV DirectShow (`cv2.VideoCapture(0, cv2.CAP_DSHOW)`) confirmed an image capture of `(480, 640, 3)` with `mean_luma = 0.0048` (`std_luma = 0.8911`, hardware privacy shutter closed / dark lens), and FFmpeg DirectShow (`-f dshow -framerate 30 -i "video=HP True Vision FHD Camera"`) returned `Error during demuxing: I/O error` / `-22 Invalid argument` with `0` packets written. Consequently, live hardware browser session startup timed out awaiting first frame, and populated physical webcam pedestrian validation remains unexecuted on this workstation. Populated real-world spatial streams remain verified across PETS2009, MOT20-05, and loopback RTSP MOT20-01.
  2. **RTSP Loopback Warm Startup (`<= 2.0 s` Gate):** Retained as an unrelaxed partial failure (`2.757 s` in M9.8F E2E; `3/5` trials passed `[1.122, 3.460, 1.026, 3.453, 1.034] s` in M9.8E) because the frozen `mot20_01_sample_60f.mp4` (`2.400 s`) fixture has a single IDR keyframe at frame `0`.
  3. **Passive Demand-Render Frame Intervals:** Under `<Canvas frameloop="demand">`, idle arrival intervals on sparse 7 FPS feeds (`48.4 ms` P95 in M9.8F; `47.4 ms` Sparse / `90.8 ms` Webcam in M9.8E) reflect demand-rendering quiescence rather than GPU saturation; genuine continuous 60 Hz camera interaction measured **`6.2 ms` P95** (`6.1 ms` P50, `146` samples).
  4. **Scientific & Deployment Scope:** Crowd behaviour and crossing/passage indicators operate in image-plane coordinates (`Mode A`) unless valid non-degenerate planar ground control points are configured (`Mode B`), remain experimental heuristics, and preserve documented M5/M6/M9.7 perceptual and transitive dependency boundaries.

---

## 2. Resolved M9.8F Integration Defects

1. **TorchScript Dynamic Graph JIT Recompilation Spike (`crowdflow_dna/inference/runtime.py`):**
   - **Root Cause:** Running the 10 deployment-dependent integration tests (`tests/test_phase9_integration.py`) against authentic TorchScript checkpoint `C:\Users\piyus\Downloads\CrowdDNA\experiments\deployment_validation\deployment.pt` (`validate_status="SUCCESS"`, `maximum_output_difference=0.0`) initially failed `test_inference_latency_within_budget` (`603.86 ms` cold; `71.79–279.57 ms` on later calls even with multi-shape warmup). Profiling traced the latency spikes directly to PyTorch's CUDA `TensorExpr` fuser (`ProfilingExecutor`), which triggered lazy `40–250 ms` NVRTC recompilation on the second invocation of any slightly altered graph topology/input signature.
   - **Fix:** Scoped `with torch.jit.optimized_execution(False):` (local context manager, zero global mutable state) around `TorchScriptBackend.load()` (`3`-pass CUDA/cuDNN handle warmup) and `TorchScriptBackend.predict()`. Measured parity against eager TorchScript was bit-exact (`max_diff = 0.0`) with consistent **`3.62–6.06 ms`** per forward pass and **`10/10` tests passing** inside `tests/test_phase9_integration.py` even during the complete 1,013-test suite.
2. **Full Revision-Aware Live-to-Archive Multi-Cutover Parity (`crowdflow_dna/api/operational_runner.py`, `crowdflow_dna/live/session.py`, `crowdflow_dna/api/passage_intelligence.py`, `crowdflow_dna/api/operational_store.py`, `crowdflow_dna/api/spatial_archive.py`, `crowdflow_dna/api/routes/operations.py`):**
   - Propagated `(geometry_revision, gate_revision)` from `LiveOperationalAnalysis.observe()` into live recorded rows (`observations.jsonl`), `recording_frames()`, `PassageObservation`, and `/api/operations/{kind}/{artifact}/passage` + `/passage.csv`.
   - Added optional `?revision=` and `?gate_revision=` selectors to `/passage` and `/passage.csv`, preserving exact per-cutover windows (`rev 1 / gate 1` -> `rev 2 / gate 1` -> `rev 2 / gate 2`) in both default archived playback and historical inspection while enabling post-stop retrospective revisions (`rev 3`) across the full recording.
3. **Extreme-Gap Chart Aggregation Without Bridging Unsupported Intervals (`crowdflow_dna/api/passage_intelligence.py`):**
   - Fixed `_bound_series()` when `len(runs) > MAX_JSON_SERIES` (`1,200`) to partition series into bounded windows (`<= 600`), keep `valid=True` observations separate from `valid=False` gap markers, split on `epoch` / `geometry_revision` / `gate_revision` breaks, and force `contiguous = False` on gap-adjacent or heterogeneous buckets so interrupted timelines never bridge across unsupported intervals.
4. **Passage & Media Cache Invalidation (`crowdflow_dna/api/routes/operations.py`, `inference.py`, `live.py`, `spatial_archive.py`):**
   - Added `invalidate_passage_cache(kind, artifact)` and `invalidate_media_cache(target)` invoked synchronously during `purge_job` (`DELETE /jobs/{job_id}/purge`) and `delete_recording` (`DELETE /api/live/sessions/{session_id}/recording`).

---

## 3. Requirement-to-Evidence Traceability Matrix

| Requirement / Gate | Verification Evidence | Measured Outcome / Verdict |
|---|---|---|
| **Multi-cutover live-to-archive parity** | `tests/test_m98f_final_integration.py::test_full_revision_aware_live_to_archive_parity_multiple_cutovers` + `data/m98f/verify_m98f.py` | **PASS** — `rev 1/gate 1` (`4` obs, track `[10]`), `rev 2/gate 1` (`3` obs, track `[20]`), `rev 2/gate 2` (`4` obs, track `[30]`), post-stop `rev 3` (`11` obs); E2E live vs archive identical (`104` obs, `2.41` avg / `3` peak, `9` reverse passages) |
| **Extreme-gap chart aggregation** | `tests/test_m98f_final_integration.py::test_extreme_gap_chart_aggregation_preserves_unsupported_intervals` + `passageAnalytics.test.ts` (`3` tests) | **PASS** — Unsupported `valid=False` gaps and `epoch` shifts isolated into non-contiguous buckets (`contiguous=False`, `valid_sample_count` preserves valid totals) |
| **Deployment-dependent integration (`deployment.pt`)** | `tests/test_phase9_integration.py` (`10/10` tests) + `tests/test_runtime.py` (`7/7` tests) | **PASS** — Real TorchScript `deployment.pt` loaded & executed in full pytest run; latency `< 35.0 ms` (`3.62–6.06 ms` post-load), metadata & parity verified (`0` skipped) |
| **Cache invalidation & ownership isolation** | `tests/test_m98f_final_integration.py::test_cache_invalidation_on_recording_deletion`, `::test_job_purge_invalidates_caches_and_enforces_passage_ownership`, `verify_m98f.py` | **PASS** — `_passage_cache` cleared on recording delete (`204`) & job purge (`200`); anon `401`, cross-operator `404`, viewer `403`, concurrent upload while live `409` |
| **Offline CFR / VFR / Dense + Exports + PDF `< 3 s`** | `data/m98f/verify_m98f.py` (`pets09_s2l1_real_sample.mp4`, `vfr_pets_sample.mp4`, `mot20_01_sample_60f.mp4`) | **PASS** — VFR detected `clock="media_pts"`; PDF `907.16 ms` (`591,897 B`), CSV `1,440 B`, JSON `165,507 B`, MOT `1,368 B`, clean source `600,025 B` + annotated `352,093 B` |
| **E2E All Pages, Themes, Responsive, A11y, Overlays** | `data/m98f/verify_m98f.py` (`m98f-*.png` inspected visually) | **PASS** — Overview, Monitoring, Events, Reports, Video Analysis, Analytics, Spatial, Models, Live, History, Settings, Dashboard (`Overview`, `Frame Analysis`, `Graphs`, `Spatial`, `Scientific Evidence`); Dark/Light themes; `1440x900` (`overflowPx=-15`) & `390x844` (`mobile_overflow_px=0`); `hasMain=true`, `hasNav=true`; `0` console errors |
| **20x 3D Disposal, Context Loss & 2D Fallback** | `data/m98f/verify_m98f.py` | **PASS** — `20` Open/Close 3D cycles: GPU VRAM `925.0 -> 925.0 MiB` (`0 MiB` delta); `WEBGL_lose_context` recovery verified; `--disable-webgl` 2D fallback verified (`live_canvas_observation=3`) |
| **RTSP Reconnect & Epoch Reset** | `data/m98f/verify_m98f.py` | **PASS (functional) / PARTIAL (latency)** — Pause/Resume & Reconnect verified (`epoch 2 -> 3`); warm first result `2.757 s > 2.0 s` (retained limitation) |
| **Populated physical webcam validation** | Direct hardware probe (`cv2.VideoCapture(0, CAP_DSHOW)`, `ffmpeg -f dshow`, `verify_m98f.py`) | **BLOCKED (hardware shutter / dshow)** — `640x480` black shutter (`mean_luma=0.0048`); FFmpeg DirectShow `-22 Invalid argument` |

---

## 4. Performance Gates vs Prior Accepted Baselines

Measured against an isolated GPU sandbox (`NVIDIA GeForce RTX 5050 Laptop GPU`, CUDA `YOLOv8s` + `BoT-SORT`, stride `3`) and headless D3D11 Microsoft Edge (`--window-size=1440,900`):

| Registered Gate | Threshold | M9.8D / M9.8E Baseline | M9.8F Measured Result | Status |
|---|---:|---|---:|---|
| Cached SPA navigation P95 | `< 200 ms` | `< 200 ms` (M9.8C.1/D) | **`11.7 ms`** | **PASS** |
| Metadata fetch P95 (`/jobs/{id}`) | `< 200 ms` | `< 200 ms` (M9.8C.1/D) | **`15.95 ms`** | **PASS** |
| Spatial paint P95 | `< 100 ms` | `7.9–13.7 ms` (Soak `13.1 ms`) | **`8.7 ms`** (Sparse live 3D, `102` obs) | **PASS** |
| Active render frame P95 | `<= 33.3 ms` | **`6.2 ms`** active drag (`47.4–90.8 ms` idle rAF) | **`6.2 ms`** active drag (`146` samples; `48.4 ms` idle demand rAF) | **PASS (active) / PARTIAL (idle demand gap)** |
| Receipt-to-display P95 | `< 500 ms` | `94.34–143.36 ms` (Soak `121.63 ms`) | **`101.14 ms`** (`66.42 ms` P50) | **PASS** |
| Warm first result latency | `<= 2.0 s` | Replay `0.612–0.728 s`; RTSP `3/5 <= 2s` (`1.026–3.460 s`) | Replay **`0.712 s`**; RTSP **`2.757 s`** | **PASS (Replay) / PARTIAL (RTSP)** |
| Representative PDF export | `< 3.0 s` | `< 3 s` (M9.5/M9.6) | **`907.16 ms`** (`591,897 B`) | **PASS** |
| Lazy renderer bundle (gzip) | `<= 300 kB` | `256.15 kB` gzip (`SpatialRenderer`) | **`256.15 kB`** JS + `0.88 kB` CSS (`257.03 kB` total gzip); `0` requests before Open 3D | **PASS** |
| WebGL draw calls per frame | `<= 50` | `6–11` draw calls | **`11`** draw calls (`10` geometries, `renderMs = 0.2 ms`) | **PASS** |
| GPU / Resource stability | No leak | Soak `-27.5 / +26.5 MiB` RSS | 20 Open/Close 3D cycles: **`925.0 -> 925.0 MiB` VRAM** (`0 MiB` leak); max RSS `2,023.8 MiB`, avg CPU `15.8%` | **PASS** |

---

## 5. Final Automated Verification Commands & Exact Outcomes

Executed cleanly **after the final production/test edit** (zero skipped tests, zero relaxed thresholds, solo uncontended run):

1. **Backend Ruff (`ruff 0.3.2`):**
   - Command: `..\CrowdDNA\.venv\Scripts\python.exe -m ruff check crowdflow_dna/ tests/ training/`
   - Result: **Exit code `0`** (`0` lint errors).
2. **Backend Complete Suite (with authentic TorchScript checkpoint `deployment.pt`):**
   - Command: `$env:CROWDDNA_MODEL_PATH="C:\Users\piyus\Downloads\CrowdDNA\experiments\deployment_validation\deployment.pt"; $env:PYTHONPATH="data\m9\runtime-api;."; ..\CrowdDNA\.venv\Scripts\python.exe -m pytest tests/ -rs -q`
   - Result: **`1,013 passed, 0 failed, 0 skipped`** (`249` warnings) in **`126.37 s`** (`0:02:06`), including:
     - `tests/test_m98f_final_integration.py` (`4/4` passed)
     - `tests/test_phase9_integration.py` (`10/10` passed with real `deployment.pt`, including `test_inference_latency_within_budget < 35 ms`)
     - `tests/test_runtime.py` (`7/7` passed)
     - `tests/test_m98e_live_spatial.py` (`9/9` passed)
     - `tests/test_m98d_passage_intelligence.py` (`8/8` passed)
3. **Frontend Build, Tests & Lint (`frontend/`):**
   - `npm run build` (`tsc -b && vite build`): **Exit code `0`** (`681 ms`); `SpatialRenderer-CIgD-jqA.js` = `966.17 kB` (`256.15 kB` gzip) + `SpatialRenderer-Dwjr1Wbv.css` = `2.26 kB` (`0.88 kB` gzip).
   - `npm test -- --run` (`vitest`): **Exit code `0`** — **`22` test files passed, `123` tests passed** in `9.05 s`.
   - `npm run lint` (`oxlint`): **Exit code `0`** — **`0` errors** (`14` pre-existing React Fast Refresh warnings across `111` files).

---

## 6. Local Visual & Raw Evidence Artifacts (Git-Ignored under `data/m98f/`)

Preserved locally (excluded from Git via `data/` ignore rules):
- `data/m98f/verify_m98f.py` — Reproducible E2E browser & hardware gate runner.
- `data/m98f/m98f_results.json` — Complete machine-readable gate & latency telemetry.
- `data/m98f/vfr_pets_sample.mp4` — Generated variable-frame-rate clip (`media_pts` clock verified).
- `data/m98f/m98f-dashboard-overview.png`, `data/m98f/m98f-dashboard-results.png`, `data/m98f/m98f-spatial-analysis.png`, `data/m98f/m98f-overview-toggled-theme.png`, `data/m98f/m98f-overview-mobile.png`, `data/m98f/m98f-live-archive-3d.png`, `data/m98f/m98f-2d-fallback.png`.
