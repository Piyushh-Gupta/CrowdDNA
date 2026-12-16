# CrowdDNA M9.8F — Final Integration & Acceptance Report

## 1. Executive Summary & Explicit Release Readiness Verdict

- **Branch & Baseline:** `feat/m98f-final-integration` created from verified `origin/develop` baseline `eb65efb` (post-M9.8E merge PR #133) and integrated into `develop` via [PR #134](https://github.com/Piyushh-Gupta/CrowdDNA/pull/134).
- **Acceptance Status & Verdict:** **`M9.8_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`** (`M9.8_ENGINEERING_COMPLETE_WITH_DISCLOSED_LIMITATIONS`) — Accepted for integration into `develop` with disclosed limitations; M10 implementation is **not** started. Conditionally ready for controlled single-operator local deployment (`127.0.0.1:8000`) with frozen M5 perception, authenticated M9 security isolation, revision-bound archived overlays and passage analytics, `< 35 ms` scoped TorchScript forward latency on RTX 5050 Laptop GPU (`3.62–6.06 ms` post-load under `test_phase9_integration.py`), and `0 MiB` GPU VRAM growth across 20 3D open/close cycles (`JS heap 19.02 -> 30.76 MiB` prior to GC).
- **Registered M10 Pre-Exposure Requirement:**
  - **Fail-Closed Historical Geometry/Gate Fallback:** Before broader M10 exposure of historical spatial review workflows, enforce fail-closed historical fallback when an archived observation's `(geometry_revision, gate_revision)` cannot be resolved authoritatively in `opsHistory` / revision history (withhold/clear mismatched overlays and passage overlays rather than falling back to `telemetry.active.shapes` or current active gates).
- **Retained Blocking Gaps & Limitations (Unrelaxed Thresholds):**
  1. **Physical Webcam Populated Capture (`HP True Vision FHD Camera`):** Local hardware probe via OpenCV DirectShow (`cv2.VideoCapture(0, cv2.CAP_DSHOW)`) captured `(480, 640, 3)` at `mean_luma = 0.0048` (`std_luma = 0.8911`, hardware privacy shutter closed / dark lens), and FFmpeg DirectShow (`-f dshow -framerate 30 -i "video=HP True Vision FHD Camera"`) exited `-22 Invalid argument` (`0` packets written). Browser live session startup on `webcam_local` timed out awaiting first frame; populated physical webcam pedestrian validation remains unexecuted on this workstation. Populated real-world spatial streams remain verified across PETS2009, MOT20-05, and loopback RTSP MOT20-01.
  2. **RTSP Loopback Warm Startup (`<= 2.0 s` Gate):** Retained as an explicit partial failure (`2.757 s` in M9.8F E2E; `3/5` trials passed `[1.122, 3.460, 1.026, 3.453, 1.034] s` in M9.8E) because the frozen `mot20_01_sample_60f.mp4` (`2.400 s`) fixture has a single IDR keyframe at frame `0`.
  3. **Passive Demand-Render Frame Intervals:** Under `<Canvas frameloop="demand">`, idle arrival intervals on sparse 7 FPS feeds (`48.4 ms` P95 in M9.8F; `47.4 ms` Sparse / `90.8 ms` Webcam in M9.8E) reflect demand-rendering quiescence rather than GPU saturation; genuine continuous 60 Hz camera interaction measured **`6.2 ms` P95** (`6.1 ms` P50, `146` samples).
  4. **Scientific, Calibration & Dependency Scope:** Crowd behaviour and crossing/passage indicators operate in image-plane coordinates (`Mode A`) unless valid non-degenerate planar ground control points are configured (`Mode B`), remain experimental heuristics, and preserve documented M5/M6 perceptual boundaries and M9.7 residual transitive dependency disclosures.

---

## 2. Resolved M9.8F Integration & Provenance Defects

1. **TorchScript Dynamic Graph JIT Recompilation Spike (`crowdflow_dna/inference/runtime.py`):**
   - **Root Cause:** Running the 10 deployment-dependent integration tests (`tests/test_phase9_integration.py`) against authentic TorchScript checkpoint `C:\Users\piyus\Downloads\CrowdDNA\experiments\deployment_validation\deployment.pt` (`validation_status="SUCCESS"`, `maximum_output_difference=0.0`) initially failed `test_inference_latency_within_budget` (`603.86 ms` cold; `71.79–279.57 ms` on subsequent calls) because PyTorch's CUDA `TensorExpr` fuser (`ProfilingExecutor`) triggered lazy `40–250 ms` NVRTC recompilation on altered graph/topology inputs.
   - **Fix:** Scoped `with torch.jit.optimized_execution(False):` around `TorchScriptBackend.load()` (`3`-pass CUDA/cuDNN handle warmup) and `TorchScriptBackend.predict()`. Parity against eager TorchScript remained bit-exact (`max_diff = 0.0`) with **`3.62–6.06 ms`** per forward pass and **`10/10` tests passing** inside `tests/test_phase9_integration.py` within the complete backend suite.
2. **Archived Geometry, Gate & Historical-vs-Retrospective Provenance Binding (`schemas.py`, `spatial_archive.py`, `operational_store.py`, `operational_runner.py`, `passage_intelligence.py`, `routes/operations.py`, `spatialPlayback.ts`, `operationalArchive.ts`, `ObservationStage.tsx`, `PassageWorkspace.tsx`, `live/pages/index.tsx`):**
   - Propagated both `(geometry_revision, gate_revision)` from `LiveOperationalAnalysis.observe()` into `observations.jsonl`, `Observation` / `recording_frames()`, `PassageObservation`, and `self.series`, and exposed `gate_revisions` inside `OperationalStore.snapshot(..., history=True)`.
   - Added explicit `evaluation_mode` (`"live_incremental"`, `"historical_window"`, `"retrospective"`), `retrospective` flag, and `total_recording_observations` across `/passage`, `/passage.csv`, and `PassageWorkspace`.
   - Bound archived 2D (`ObservationStage` `overlayShapes`), 3D (`SpatialOperationalOverlays` `shapes`, `gates`, `telemetryRevision`, `incidents`), and `PassageWorkspace` inspection to the decoded frame's exact `(geometry_revision, gate_revision)` rather than `telemetry.active`, while allowing explicit switching to `"Retrospective full-recording"` re-analysis without conflating historical live measurements with post-stop re-evaluations.
3. **Extreme-Gap Chart Aggregation Without Heterogeneous Misrepresentation (`crowdflow_dna/api/passage_intelligence.py`, `passageAnalytics.ts`, `PassageWorkspace.tsx`):**
   - Split `PassageAccumulator` series runs on `(valid, epoch, geometry_revision, gate_revision)` and discontinuities. In the extreme-gap regime (`len(runs) > MAX_JSON_SERIES`), `_bound_series()` first partitions coarse windows into chronological homogeneous sub-runs when `<= MAX_JSON_SERIES` (`1,200`), and whenever forced to coalesce across epoch/revision/gap boundaries explicitly marks buckets with `homogeneous = False`, `mixed_epochs`, `mixed_revisions`, `epoch = None` (when mixed), `geometry_revision = None` / `gate_revision = None` (when mixed), and `contiguous = False`.
   - Updated `segmentedLinePaths()` to break line continuity both into and out of non-homogeneous buckets, and surfaced explicit heterogeneous-evidence captions in `PassageWorkspace`.
4. **Passage & Media Cache Invalidation (`routes/operations.py`, `inference.py`, `live.py`, `spatial_archive.py`):**
   - Wired `invalidate_passage_cache(kind, artifact)` and `invalidate_media_cache(target)` into `purge_job` (`DELETE /jobs/{job_id}/purge`) and `delete_recording` (`DELETE /api/live/sessions/{session_id}/recording`).

---

## 3. Requirement-to-Evidence Traceability Matrix

| Requirement / Gate | Verification Evidence | Measured Outcome / Verdict |
|---|---|---|
| **Revision-bound archived geometry, gates & historical vs retrospective separation** | `tests/test_m98f_final_integration.py`, `frontend/tests/m98f_provenance.test.tsx`, `data/m98f/verify_m98f.py` | **PASS** — Decoded frames bind `(geometry_revision, gate_revision)` in 2D/3D overlays & `PassageWorkspace`; `?revision=1&gate_revision=1` reports `evaluation_mode="historical_window"` (`4` of `11` obs) while post-stop `rev 3` & `?retrospective=true` report `evaluation_mode="retrospective"` (`11` of `11` obs) |
| **Extreme-gap aggregation without mixed-epoch/revision misrepresentation** | `tests/test_m98f_final_integration.py::test_extreme_gap_chart_aggregation_preserves_unsupported_intervals`, `passageAnalytics.test.ts` | **PASS** — `3,000`-row sparse gap fixture stays `<= MAX_JSON_SERIES` with `100%` homogeneous valid buckets; `1,800`-epoch pathological fixture marks all merged buckets `homogeneous=False`, `mixed_epochs=True`/`mixed_revisions=True`, `epoch=None`, `contiguous=False`; UI breaks line segments cleanly |
| **Deployment-dependent integration (`deployment.pt`)** | `tests/test_phase9_integration.py` (`10/10`) + `tests/test_runtime.py` (`7/7`) | **PASS** — Authentic TorchScript `deployment.pt` loaded & executed in full pytest run; `< 35.0 ms` forward latency (`3.62–6.06 ms` post-load), `0` skipped |
| **Cache invalidation & ownership isolation** | `tests/test_m98f_final_integration.py`, `tests/test_m9_security.py`, `data/m98f/verify_m98f.py` | **PASS** — Cache cleared on recording delete (`204`) & job purge (`200`); anon `401`, cross-operator `404`, viewer `403`, concurrent upload while live active `409` |
| **Offline CFR / VFR / Dense + Exports + PDF `< 3 s`** | `data/m98f/verify_m98f.py` (`pets09_s2l1_real_sample.mp4`, `vfr_pets_sample.mp4`, `mot20_01_sample_60f.mp4`) | **PASS** — CFR/VFR/Dense jobs completed via GPU runtime (`vfr_clock="media_pts"`); Dashboard inspected on sparse job (`m98f-dashboard-results.png`); PDF `907.16 ms` (`591,897 B`), CSV `1,440 B`, JSON `165,507 B`, MOT `1,368 B`, source `600,025 B` + annotated `352,093 B` |
| **E2E All Routes, Themes, Responsive, A11y, Overlays** | `data/m98f/verify_m98f.py` (`m98f-*.png` inspected visually) | **PASS** — Cached SPA navigation across `/`, `/monitoring`, `/events`, `/reports`, `/analytics`, `/live`, `/history`, `/settings` + full route sweep; Dark/Light themes; `1440x900` (`overflowPx=-15`) & `390x844` (`mobile_overflow_px=0`); `hasMain=true`, `hasNav=true`; `0` console errors |
| **20x 3D Disposal, Context Loss & 2D Fallback** | `data/m98f/verify_m98f.py` | **PASS (with heap note)** — `20` Open/Close 3D cycles: GPU VRAM `925.0 -> 925.0 MiB` (`0 MiB` delta), JS heap `19.02 -> 30.76 MiB` pre-GC; `WEBGL_lose_context` recovery & `--disable-webgl` 2D fallback (`live_canvas_observation=3`) verified |
| **RTSP Reconnect & Epoch Reset** | `data/m98f/verify_m98f.py` | **PASS (functional) / PARTIAL (latency)** — Pause/Resume & Reconnect verified (`epoch 2 -> 3`); warm first result `2.757 s > 2.0 s` (retained limitation) |
| **Populated physical webcam validation** | Direct hardware probe (`cv2.VideoCapture(0, CAP_DSHOW)`, `ffmpeg -f dshow`, `verify_m98f.py`) | **BLOCKED (hardware shutter / dshow)** — `640x480` covered lens (`mean_luma=0.0048`); FFmpeg DirectShow `-22 Invalid argument` |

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
| GPU / Resource stability | No VRAM leak | Soak `-27.5 / +26.5 MiB` RSS | 20 Open/Close 3D cycles: **`925.0 -> 925.0 MiB` VRAM** (`0 MiB` leak); JS heap `19.02 -> 30.76 MiB` pre-GC; max RSS `2,023.8 MiB`, avg CPU `15.8%` | **PASS (VRAM) / MEASURED (heap pre-GC)** |

---

## 5. Final Automated Verification Commands & Exact Outcomes

Executed cleanly **after the final production and test edits** (zero skipped tests, zero relaxed thresholds, solo uncontended run):

1. **Backend Ruff (`ruff 0.3.2`):**
   - Command: `..\CrowdDNA\.venv\Scripts\python.exe -m ruff check crowdflow_dna/ tests/ training/`
   - Result: **Exit code `0`** (`0` lint errors).
2. **Backend Complete Suite (with authentic TorchScript checkpoint `deployment.pt`):**
   - Command: `$env:CROWDDNA_MODEL_PATH="C:\Users\piyus\Downloads\CrowdDNA\experiments\deployment_validation\deployment.pt"; $env:PYTHONPATH="data\m9\runtime-api;."; ..\CrowdDNA\.venv\Scripts\python.exe -m pytest tests/ -rs -q`
   - Result: **`1,013 passed, 0 failed, 0 skipped`** (`249` warnings) in **`129.30 s`** (`0:02:09`), including:
     - `tests/test_m98f_final_integration.py` (`4/4` passed, including historical vs retrospective provenance and pathological mixed-epoch/mixed-revision series assertions)
     - `tests/test_phase9_integration.py` (`10/10` passed with real `deployment.pt`, including `test_inference_latency_within_budget < 35 ms`)
     - `tests/test_runtime.py` (`7/7` passed)
     - `tests/test_m98e_live_spatial.py` (`9/9` passed)
     - `tests/test_m98d_passage_intelligence.py` (`8/8` passed)
     - `tests/test_m9_security.py` (`15/15` passed)
3. **Frontend Build, Tests & Lint (`frontend/`):**
   - `npm run build` (`tsc -b && vite build`): **Exit code `0`** (`503 ms`); `SpatialRenderer-Dp7fyYDY.js` = `966.17 kB` (`256.15 kB` gzip) + `SpatialRenderer-Dwjr1Wbv.css` = `2.26 kB` (`0.88 kB` gzip).
   - `npm test -- --run` (`vitest`): **Exit code `0`** — **`23` test files passed, `125` tests passed** in `7.85 s`, including `src/features/product/passageAnalytics.test.ts` (`4` tests) and `tests/m98f_provenance.test.tsx` (`1` test).
   - `npm run lint` (`oxlint`): **Exit code `0`** — **`0` errors** (`14` pre-existing React Fast Refresh warnings across `112` files).

---

## 6. Local Visual & Raw Evidence Artifacts (Git-Ignored under `data/m98f/`)

Preserved locally (excluded from Git via `data/` ignore rules):
- `data/m98f/verify_m98f.py` — Reproducible E2E browser & hardware gate runner.
- `data/m98f/m98f_results.json` — Complete machine-readable gate & latency telemetry.
- `data/m98f/vfr_pets_sample.mp4` — Generated variable-frame-rate clip (`media_pts` clock verified).
- `data/m98f/m98f-dashboard-overview.png`, `data/m98f/m98f-dashboard-results.png`, `data/m98f/m98f-spatial-analysis.png`, `data/m98f/m98f-overview-toggled-theme.png`, `data/m98f/m98f-overview-mobile.png`, `data/m98f/m98f-live-archive-3d.png`, `data/m98f/m98f-2d-fallback.png`.
