# CrowdDNA M9.8E — Real-Time Spatial Intelligence Acceptance Report

## 1. Scope & Baseline
- **Branch:** `feat/m98e-live-spatial` created from verified `origin/develop` commit `ce3ff15` (post-PR #132 M9.8D merge).
- **Objective:** Extend the approved M9.8C.1 Digital Twin and M9.8D Passage Intelligence workspace to active live streams without duplicate inference, unbounded memory growth, velocity extrapolation across missing observations/epochs, or regression to frozen M5 perception and M9 security boundaries.

## 2. Architecture & Scientific / Security Safeguards
1. **Stateful Incremental Passage Engine (`crowdflow_dna/api/passage_intelligence.py`, `operational_runner.py`):**
   - Refactored `evaluate_passage_intelligence` around `PassageAccumulator` with verified batch-vs-incremental parity, active in-flight segment previews (`snapshot(include_active=True)`), lifetime cumulative closed trip counts, and bounded series/track history rings (`MAX_JSON_SERIES = 1,200`, `MAX_JSON_TRACKS = 2,000`, `series_window_truncated = True` when exceeded).
   - Wired `LiveOperationalAnalysis` under `RLock` to feed every admitted live frame observation into both `MeasurementRun` heatmaps/incidents and `PassageAccumulator`, automatically cutting over on `0.5 s` cadence when `(revision, gate_revision)` changes and closing active segments on `finish()`.
2. **Plane & Clock Provenance + Active Routing (`live/session.py`, `routes/live.py`, `routes/operations.py`):**
   - `LiveSession._analyze` emits schema-validated `metadata.plane` (`ground_plane` when verified `GroundControl` points are supplied within supported resolution bounds, else `schematic`) and propagates clock provenance (`session_source_aligned` vs `session_receipt`) to `LiveOperationalAnalysis`.
   - `routes/operations.py` serves live incremental `/passage` and `/passage.csv` directly from in-memory `LiveOperationalAnalysis.passage_report()` while streaming or unrecorded, preserving owner/operator RBAC boundaries (`401`/`403`/`404`), and switches transparently to on-disk `recording_passage_observations` once recording exports complete.
3. **Live Spatial Presentation Without Extrapolation (`frontend/src/features/product/`, `frontend/src/features/live/`):**
   - `buildLiveSpatialScene` and `advanceLiveSpatialView` construct authorized `SpatialScene` and bounded arrival pairs `[prev, curr]` solely across valid, continuous, same-epoch observations.
   - `liveArrivalPose` and `presentationProgress` interpolate strictly inside `[0, 1]` toward `curr` without extrapolating beyond the latest observation, while returning `null` (and clearing motion/selection) immediately on `stale`, `paused`, `reconnecting`, `missing`, or epoch-reset transitions.
   - Unified `useSpatialPanel` + `PassageWorkspace` + `SceneFootageOverlay` + `SceneEditor` on `/live` (`twin-open` / `twin-grid` split layout) with `1.5 s` throttled live `/passage` polling, live timeline seek disabled, and seamless Stop-to-archive transition (`archivedPlayback`, automatic `/chart` + `/report` fetch, `<video onLoadedData>` `/passage` `media_pts` refresh, and preserved 3D open state).

## 3. Registered M9.8E Gate Evaluation (Unadjusted Thresholds)

Measurements were collected against an isolated GPU sandbox (`NVIDIA GeForce RTX 5050 Laptop GPU`, CUDA YOLOv8s + BoT-SORT stride 3) and hardware-accelerated Microsoft Edge (`--use-angle=d3d11`) under `data/m98e/verify_m98e.py`. All gate thresholds are reported verbatim, including misses.

| Registered Gate | Threshold | Observed Result | Verdict |
|---|---:|---:|---|
| Lazy 3D chunk bytes before open | `0 B` | `0` `SpatialRenderer` requests before Open 3D | **PASS** |
| Lazy renderer chunk size (gzip) | `<= 300 kB` | `256.13 kB` gzip (`SpatialRenderer-CIBbIjMZ.js`) | **PASS** |
| Warm first result latency | `<= 2.0 s` | Replay Sparse `0.615 s`, Replay Dense `0.816 s`, Webcam `1.42 s`, **RTSP `2.74 s`** (cold: `6.286 s` replay / `8.444 s` soak) | **PARTIAL / RTSP FAIL** (`2.74 s > 2 s` due to TCP/IDR keyframe buffering) |
| Receipt-to-display latency P95 | `< 500 ms` | `163.54 ms` (Sparse 3D), `209.97 ms` (Dense 3D), `200.02 ms` (RTSP), `169.56 ms` (Webcam), `203.12 ms` (30-min Soak) | **PASS** |
| Spatial paint latency P95 | `< 100 ms` | `9.0 ms` (Sparse), `15.2 ms` (Dense), `16.7 ms` (RTSP), `8.4 ms` (Webcam), `17.4 ms` (30-min Soak) | **PASS** |
| Interactive frame interval P95 | `<= 33.3 ms` | Dense `12.1 ms`, RTSP `6.3 ms`, 30-min Soak `6.3 ms`; **Sparse `54.6 ms`**, **Webcam `79.9 ms`** (idle `frameloop="demand"` rAF gap) | **PARTIAL / IDLE-GAP FAIL** (`<= 33.3 ms` met on 8 FPS + soak scenes; missed during sparse/empty demand-render gaps) |
| Minimum browser observations / fixture | `>= 100` | Sparse off/on `102/102`, Dense off/on `105/106`, RTSP `106`, Webcam `102`, 30-min Soak `13,486` | **PASS** |
| Continuous 30-minute live run | `1,800 s` | `1,816.0 s` real RTSP run (`45,395` captured, `14,557` analyzed, `0` console/API errors, `-27.5 MiB` RSS delta, `-75.0 MiB` VRAM delta) | **PASS** |

## 4. Per-Fixture & 3D Disabled vs Enabled A/B Benchmarks

| Fixture / Mode | Browser Obs | Analyzed FPS (Receipt FPS) | Warm Start | Receipt→Display P95 | Spatial Paint P95 | Frame Interval P95 | Max Draw Calls | Server RSS Max | Server CPU Avg | GPU VRAM Max (GPU Util Avg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sparse Replay (`PETS2009`, 3D Off)** | `103` (`102` sampled) | `2.421` (`6.99`) | `6.286 s` cold / `0.615 s` warm | `177.03 ms` | — | `248.4 ms` | `0` | `1677.8 MiB` | `13.4%` | `734 MiB` (`5.6%`) |
| **Sparse Replay (`PETS2009`, 3D On)** | `102` | `2.411` (`6.90`) | — | `163.54 ms` | `9.0 ms` | `54.6 ms` | `6` | `1679.2 MiB` | `12.9%` | `725 MiB` (`6.7%`) |
| **Dense Replay (`MOT20-05`, 3D Off)** | `105` | `8.098` (`24.94`) | `0.816 s` warm | `214.39 ms` | — | `127.3 ms` | `0` | `1852.9 MiB` | `102.3%` | `779 MiB` (`16.6%`) |
| **Dense Replay (`MOT20-05`, 3D On)** | `106` | `8.000` (`24.88`) | — | `209.97 ms` | `15.2 ms` | `12.1 ms` | `6` | `1858.3 MiB` | `93.9%` | `779 MiB` (`15.9%`) |
| **RTSP Loopback (`MOT20-01`, 3D On)** | `106` | — (`25.0`) | `2.740 s` warm | `200.02 ms` | `16.7 ms` | `6.3 ms` | `11` | `1841.6 MiB` | `99.0%` | `779 MiB` (`16.7%`) |
| **Physical Webcam (`HP True Vision FHD`)** | `102` | `5.568` (`16.66`) | `1.420 s` warm | `169.56 ms` | `8.4 ms` | `79.9 ms` | `3` | `1704.8 MiB` | `39.4%` | `855 MiB` (`11.8%`) |
| **30-Min RTSP Soak (`MOT20-01`, 3D On)** | `13,486` | `7.922` (`25.00`) | `8.444 s` cold | `203.12 ms` | `17.4 ms` | `6.3 ms` | `11` | `1768.5 → 1741.0 MiB` (`-27.5`) | `89.9%` end | `725 → 650 MiB` (`16 → 23%`) |

## 5. Functional, Resiliency & Soak Verification
- **RTSP Live Passage + Gate Cutover:** Mid-stream geometry + 3-gate configuration (`Geometry rev 1 · Gate rev 1`) cut over cleanly in `LiveOperationalAnalysis`, counting `4` midpoint passages (`18.88 / min`) short-run (`100%` coverage) and **`484` midpoint passages (`18.32 / min`)** across `14,551` valid observations (`1,584.9 s` span, `100.0%` coverage, `25.43` avg / `33` peak occupancy) during the 30-minute soak with `series` bounded at `1,200` (`series_window_truncated = true`).
- **Stale / Pause / Reconnect / Epoch Resets:** Pause transitioned explicitly to `Inference paused` (`data-presentation="paused"`, `motion=undefined`); Resume and Reconnect incremented tracker epoch (`2 -> 3`) without bridging paths across downtime.
- **Stop → Archive Transition & Recording Deletion:** Stopping a recording-enabled RTSP stream transitioned inline to `<video aria-label="Archived live recording">`, `live-recording-report`, and `Analyzed frame` 3D sync (`27` rendered pedestrians at `0.95 s`, `media_seek_supported` restored via `onLoadedData` refresh). Subsequent `DELETE /api/live/sessions/{id}/recording` returned `204` and cascaded (`GET /passage` -> `404`).
- **WebGL Recovery & 2D Fallback:** Forced `WEBGL_lose_context.loseContext()` rendered `"3D context lost. Source footage and 2D review are still available."` while 2D preview continued streaming, then `restoreContext()` recovered WebGL cleanly. Launching Edge with `--disable-webgl` displayed `"WebGL 2 is unavailable..."` cleanly with working 2D live canvas observations (`0` React crashes; `4` expected browser `--disable-webgl` context creation log messages).
- **Local Capture Artifacts (Excluded from Git under `data/m98e/`):** `matrix_results.json`, `soak_results.json`, `m98e-dense-live-demo.mp4` (`15.03 s`), `m98e-rtsp-live-demo.mp4` (`23.82 s`), `m98e-sparse-live-twin.png`, `m98e-dense-live-twin.png`, `m98e-rtsp-live-passage.png`, `m98e-rtsp-passage-charts.png`, `m98e-archive-transition.png`, `m98e-webgl-lost.png`, `m98e-webcam-live-twin.png`, `m98e-2d-fallback.png`, `m98e-soak-final.png`.

## 6. Automated Verification Commands & Outcomes
Executed after final code edits on `feat/m98e-live-spatial`:
- **Backend Ruff (`ruff 0.3.2`):** `python -m ruff check crowdflow_dna/ tests/ training/` — **0 errors**
- **Backend Complete Suite:** `PYTHONPATH=data\m9\runtime-api;. python -m pytest tests/ -rs -q` — **`994 passed, 9 skipped`** in `127.94 s` (`9` skipped in `test_phase9_integration.py` because `deployment.pt` is absent at repository root; `tests/test_m98e_live_spatial.py` `3/3` passed, `tests/test_m98d_passage_intelligence.py` `8/8` passed)
- **Frontend Build (`npm run build`):** `tsc -b && vite build` passed in `546 ms`; lazy `SpatialRenderer-CIBbIjMZ.js` chunk = **`256.13 kB` gzip** (`<= 300 kB` budget)
- **Frontend Unit & UI Tests (`npm test -- --run`):** **`22` test files passed (`122` tests passed)** including `spatialScene.test.ts` (`10` tests) and `m98e_live_spatial.test.tsx` (`1` test)
- **Frontend Lint (`npm run lint`):** `oxlint` — **0 errors** (`14` pre-existing warnings outside M9.8E)

## 7. Known Limitations & Honest Disclosures
1. **RTSP Connect Warm-Up Latency:** While replay (`0.615–0.816 s`) and DirectShow webcam (`1.42 s`) met `<= 2.0 s` warm start, loopback RTSP averaged `2.74 s` warm (`8.444 s` cold) due to TCP RTSP negotiation and IDR keyframe wait.
2. **Demand Rendering rAF Interval on Sparse / Empty Feeds:** Under `<Canvas frameloop="demand">`, render intervals during low-FPS sparse (`2.41 FPS`) or shuttered webcam (`0` moving tracks) streams reflect arrival gaps (`54.6 ms` / `79.9 ms` P95) rather than GPU overload (`renderMs` stayed `0.1–0.4 ms` across all fixtures).
3. **Physical Webcam Visibility & Tracking Precision:** The integrated webcam test ran against `"HP True Vision FHD Camera"` (`16.66 FPS` capture / `5.568 FPS` analyzed) under a covered shutter (`0` detections) — hardware capture, WebSocket streaming, live 3D mount, and resource stability were verified live, while real human trajectories in 3D were verified via live PETS2009, MOT20-05, and loopback RTSP MOT20-01 streams.
4. **Scientific Scope:** Live passage counters, occupancy, and directional balance operate in image-plane coordinates (`Mode A`) unless full-frame calibrated `GroundControl` points are configured; crossing metrics remain experimental observation summaries and never bridge across gaps, pauses, or tracker epoch resets.
