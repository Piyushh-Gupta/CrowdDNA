# CrowdDNA M9.8E — Real-Time Spatial Intelligence Acceptance Report

## 1. Scope & Baseline
- **Branch:** `feat/m98e-live-spatial` created from verified `origin/develop` commit `ce3ff15` (post-PR #132 M9.8D merge).
- **Status:** Accepted for integration into `develop` ([PR #133](https://github.com/Piyushh-Gupta/CrowdDNA/pull/133)) with documented limitations (RTSP warm startup retained partial failure `3/5` under `<= 2.0 s`, passive demand-rAF gaps retained alongside `6.2 ms` active drag, covered-shutter webcam `0` tracks) and four registered M9.8F requirements.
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

## 8. Acceptance Closure Remediation (Post-`51902be`)

Retaining the `51902be` registered gate evaluation and unadjusted thresholds verbatim above, the following targeted fixes were implemented and re-verified on `feat/m98e-live-spatial` (`NVIDIA GeForce RTX 5050 Laptop GPU`, CUDA `YOLOv8s` + `BoT-SORT`, stride `3`, `Edg` D3D11 WebGL 2):

### 8.1 RTSP Startup Profiling, Pre-Start & WebSocket Push (`live/sources.py`, `live/session.py`, `api/routes/live.py`)
- **Root-Cause Profile:** `ffprobe` packet inspection of the frozen benchmark clip `data/raw/mot20/mot20_01_sample_60f.mp4` (`2.400 s`, `60` frames at `25 FPS`) confirmed only **1 IDR keyframe** at frame `0`, imposing a `0–2.40 s` physical H.264 IDR wait whenever an RTSP subscriber joins mid-GOP. Warm `CrowdFlowPipeline` init + `_prepare_analysis` contributed only `0.040 s` (`0.001 s` + `0.039 s`), whereas sequential capture start plus the `0.1 s` WebSocket polling loop added unnecessary first-frame and snapshot delivery delay.
- **Changes & A/B Verification:** Overlapped `Capture.start()` ahead of pipeline setup on `rtsp`/`http`/`webcam` sources (`session.py`), replaced the `0.1 s` snapshot WebSocket sleep poll with `LiveSession.subscribe` / `asyncio.Event` push notification (`routes/live.py`), and compared unbounded default probing (`Mode B`, 5 s `analyzeduration`) vs bounded low-delay probing (`Mode A`: `-fflags nobuffer -flags low_delay -analyzeduration 250000 -probesize 262144` preserving pinned CIDR `NetworkInlet` and `-rtsp_transport tcp` in `sources.py`):
  - `Mode B` (5 warm browser RTSP trials): `[1.322, 3.552, 3.451, 3.444, 3.459]` s (**median `3.45 s`**, `min 1.322 s`, `max 3.552 s`).
  - `Mode A` (committed, 5 warm browser RTSP trials): **`[1.122, 3.460, 1.026, 3.453, 1.034]` s** (**median `1.12 s`**, `min 1.026 s`, `max/P95 3.460 s`, **`3/5` trials `<= 2.0 s`**). Because 2 of 5 trials exceeded `2.0 s` (`3.453 s`, `3.460 s`) when a mid-GOP join missed initial SPS/PPS before the next `2.4 s` IDR, **RTSP warm startup is retained as an explicit partial failure (`3/5` passed)** against the unrelaxed `<= 2.0 s` threshold.
- **Receipt-to-Display P95 Gain:** Push WebSocket delivery reduced end-to-end Receipt-to-Display P95 across every fixture: Sparse `94.34 ms` (3D Off) / `100.60 ms` (3D On), Dense `126.82 ms` (3D Off) / `143.36 ms` (3D On), RTSP `126.22 ms`, Webcam `94.95 ms`, and 30-min Soak `121.63 ms` (all well under `< 500 ms`).

### 8.2 Active Interactive Frame Timing vs Demand-Render Idle Gaps
- Retained the unadjusted passive `interactive_frame_p95_ms` readings under `<Canvas frameloop="demand">` (`47.4 ms` Sparse 3D, `12.0 ms` Dense 3D, `6.2 ms` RTSP, `90.8 ms` Webcam, `6.3 ms` Soak) alongside an isolated `60 Hz` continuous pointer-drag test (`measure_active_interaction` in `data/m98e/verify_m98e.py`) without changing the `<= 33.3 ms` threshold:
  - Sparse 3D active drag (`146` samples): **`6.1 ms` P50 / `6.2 ms` P95**.
  - Dense 3D active drag (`145` samples): **`6.1 ms` P50 / `6.2 ms` P95**.
  - RTSP 3D active drag (`143` samples): **`6.1 ms` P50 / `6.2 ms` P95**.
  - Webcam 3D active drag (`145` samples): **`6.1 ms` P50 / `6.2 ms` P95**.
  - End of 30-Min Soak active drag (`146` samples): **`6.1 ms` P50 / `6.2 ms` P95**.

### 8.3 Separated Source, Analyzed & Browser-Delivery Coverage
| Run / Mode | Warm First Result | Receipt→Display P95 | Spatial Paint P95 | Active Drag P95 (Passive rAF P95) | Source Capture vs Nominal | Analyzed Cadence Coverage | Browser Delivery Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Sparse Replay (`PETS2009`, 3D Off)** | `6.486 s` cold / `0.612 s` warm | `94.34 ms` | — | — (`248.4 ms`) | `99.4%` (`6.96 / 7 FPS`) | `100.0%` (`103 / 299`) | `99.0%` (`102 / 103`) |
| **Sparse Replay (`PETS2009`, 3D On)** | — | `100.60 ms` | `7.9 ms` | **`6.2 ms`** (`47.4 ms`) | `99.4%` (`6.96 / 7 FPS`) | `100.0%` (`104 / 303`) | `98.1%` (`102 / 104`) |
| **Dense Replay (`MOT20-05`, 3D Off)** | `0.728 s` warm | `126.82 ms` | — | — (`135.0 ms`) | `99.9%` (`24.98 / 25 FPS`) | `99.1%` (`107 / 323`) | `99.1%` (`106 / 107`) |
| **Dense Replay (`MOT20-05`, 3D On)** | — | `143.36 ms` | `13.7 ms` | **`6.2 ms`** (`12.0 ms`) | `99.7%` (`24.93 / 25 FPS`) | `100.0%` (`115 / 345`) | `92.2%` (`106 / 115`) |
| **RTSP Loopback (`MOT20-01`, 3D On)** | `1.12 s` median (`1.026–3.460 s`) | `126.22 ms` | `13.6 ms` | **`6.2 ms`** (`6.2 ms`) | `99.9%` (`24.97 / 25 FPS`) | `99.2%` (`122 / 368`) | `88.5%` (`108 / 122`) |
| **Physical Webcam (`HP True Vision FHD`)** | `1.319 s` warm | `94.95 ms` | `8.1 ms` | **`6.2 ms`** (`90.8 ms`) | `55.6%` (`16.67 / 30 FPS`) | `100.0%` (`109 / 325`) | `93.6%` (`102 / 109`) |
| **Repeated 30-Min RTSP Soak (`1,804.9 s`)** | `9.240 s` cold sandbox | **`121.63 ms`** | **`13.1 ms`** | **`6.2 ms`** (`6.3 ms`) | `99.9%` (`45,079` frames) | `97.1%` (`14,595` frames) | `97.8%` (`14,280 / 14,595`) |

*(Physical webcam signal inspection on `"HP True Vision FHD Camera"`: `mean_luma = 6.78`, `std_luma = 39.36` under covered lens / dim test bay with `0` pedestrian tracks; hardware capture, DirectShow frame cadence, pixel signal, WebSocket stream, 3D mount, and `6.2 ms` camera drag verified live.)*

### 8.4 Bounded Identity/Event Bookkeeping, Calibration Parity & Cutover Consistency
- **Bounded `PassageAccumulator` Memory (`passage_intelligence.py`, `passageAnalytics.ts`, `PassageWorkspace.tsx`):** Converted `next_segment_idx` and `seen_track_ever` into bounded LRU `OrderedDict`s (`MAX_TRACK_IDENTITY_CACHE = 4096`), evicting inactive identities first (`identity_history_evictions`), and bounded per-segment `gate_hits`, `gate_roles`, `gates_crossed`, and `line_directions` (`MAX_TRACK_EVENT_HISTORY = 256`, `track_events_truncated`). Summary payloads and CSV headers (`# track_history_truncated=...`, `# identity_cache_limit=...`, `# identity_history_evictions=...`, `# track_event_history_limit=...`, `# track_events_truncated=...`) plus the `PassageWorkspace` disclosure banner explicitly expose any truncation.
- **Repeated 30-Minute Soak (`1,804.9 s`, `soak_results.json`):** `45,104` captured frames, `14,601` analyzed frames (`14,596` valid `100.0%` coverage), `511` midpoint passages (`19.05 / min`, `25.47` mean / `32` peak occupancy), exercising **`identity_history_evictions = 10,745`**, `track_history_truncated = true` (`retained_tracks_count = 2,027`), and `series_window_truncated = true` (`1,200` retained) with **`+26.5 MiB` server RSS delta** (`1,675.3 -> 1,701.8 MiB`), `+93.0 MiB` GPU VRAM delta (`704.0 -> 797.0 MiB`), `0` console errors, and `0` failed API requests.
- **Presentation Parity & Fail-Closed Calibration (`spatialScene.ts`, `SpatialRenderer.tsx`):** `toLiveSpatialFrame()` now matches Python `footpoints()` exactly by rejecting non-finite coordinates/confidence and **excluding all occurrences of any duplicate `track_id`** in a frame, clearing tracks and `lastObserved` immediately on `valid: false`. `resolveLivePlane()` fails closed to `schematic` unless `calibration === 'PHYSICAL'` **and** `makeSpatialPlane()` validates a non-degenerate ground plane (`Calibration invalid · schematic fallback` badge in `SpatialRenderer.tsx`).
- **Revision Cutover & Live-to-Archive Parity:** Mid-stream geometry (`rev 1 -> 2`) and same-revision gate (`gate_rev 1 -> 2` with `expected_gate_revision` locking) cutovers verified cleanly in `tests/test_m98e_live_spatial.py`. Live RTSP vs Stop-to-Archive transition on disk matched consistently (`mean_occupancy` `25.44` live -> `25.50` archived, `peak_occupancy` `32` -> `32`, `reverse_passages` `4` -> `5` including final tail frames before stop, `directional_balance = -1.0`, `media_seek_supported = true`).

### 8.5 Final Post-Edit Regression Verification
Executed after all closure edits in `..\CrowdDNA\.venv` (with full test/simulation dependencies) and `frontend/`:
- **Backend Ruff (`ruff 0.3.2`):** `python -m ruff check crowdflow_dna/ tests/ training/` — **0 errors**
- **Backend Complete Suite:** `PYTHONPATH=data\m9\runtime-api;. python -m pytest tests/ -rs -q` — **`997 passed, 9 skipped`** in `132.12 s` (`9` skipped in `test_phase9_integration.py` because `deployment.pt` is absent at repository root; `tests/test_m98e_live_spatial.py` `6/6` passed, `tests/test_m98d_passage_intelligence.py` `8/8` passed)
- **Frontend Build (`npm run build`):** `tsc -b && vite build` passed in `534 ms`; lazy `SpatialRenderer-CIgD-jqA.js` chunk = **`256.15 kB` gzip** (`<= 300 kB` budget)
- **Frontend Unit & UI Tests (`npm test -- --run`):** **`22` test files passed (`123` tests passed)** including `spatialScene.test.ts` (`11` tests) and `m98e_live_spatial.test.tsx` (`1` test)
- **Frontend Lint (`npm run lint`):** `oxlint` — **0 errors** (`14` pre-existing warnings outside M9.8E)

## 9. Lifecycle & Identity Closure (`fix(m98e): guarantee capture lifecycle and bounded identity integrity`)
- **Prestarted Capture Teardown (`crowdflow_dna/live/capture.py`, `crowdflow_dna/live/session.py`):**
  - Added `Capture._close_lock` and non-blocking `Capture.interrupt()` plus exception-safe cleanup inside `Capture.start()` (`except BaseException: self.close(); raise`) so partial failures after `NetworkInlet.start()` close the pinned relay immediately.
  - Managed `LiveSession._prestarted_capture` under a full `try ... finally` guard covering initialization, pause waits, reconnect transitions, `stop()`, `pause()`, initialization errors, and `BaseException` cancellation without leaking child FFmpeg processes or `NetworkInlet` handles (`test_prestarted_capture_cleanup_on_stop_pause_init_fail_and_cancel`).
- **Non-Reusable Segment Identities & Fail-Closed Truncated Classification (`crowdflow_dna/api/passage_intelligence.py`):**
  - Added monotonic `_evicted_segment_floor` updated on every LRU pop from `next_segment_idx`, ensuring re-appearing tracks after identity eviction receive strictly higher `(epoch, track_id, segment_index)` / `trip_id` identifiers without reusing prior segment keys (`test_passage_segment_identity_never_reused_after_lru_eviction`).
  - Failed closed (`trip_status = "unavailable"`, `trip_direction = None`) whenever `seg.events_truncated` is set (`> MAX_TRACK_EVENT_HISTORY` gate or line events), preventing incomplete event histories from producing `"complete"` or `"partial"` trip classifications even when `Entry -> Midpoint -> Exit` preceded truncation (`test_passage_truncated_event_history_fails_closed`), and exposed `events_truncated` on serialized segment rows.
- **Retained Partial Gate Disclosures (Unadjusted Thresholds):**
  - **RTSP warm startup:** **Retained partial failure (`3/5` trials passed `<= 2.0 s` under Mode A: `[1.122, 3.460, 1.026, 3.453, 1.034]` s, median `1.12 s`, P95 `3.460 s`)** due to the 1-IDR `2.400 s` GOP in frozen fixture `mot20_01_sample_60f.mp4`.
  - **Passive demand-render gaps:** Retained passive `frameloop="demand"` arrival-gap readings (`47.4 ms` Sparse 3D, `90.8 ms` shuttered Webcam) alongside `6.2 ms` active drag P95 telemetry.
- **Registered M9.8F Follow-Up Scope:**
  1. Full revision-aware archive parity across multi-revision live-to-archive histories.
  2. Extreme-gap chart aggregation verification across long sparse/interrupted sequences exceeding `MAX_JSON_SERIES`.
  3. Deployment-dependent integration tests (`deployment.pt` / `tests/test_phase9_integration.py`).
  4. Populated physical webcam validation capturing visible pedestrian movement under lit hardware conditions.
- **Closure Verification (`..\CrowdDNA\.venv`):**
  - `ruff check crowdflow_dna/ tests/ training/` (`ruff 0.3.2`): **0 errors**.
  - Targeted live & spatial suite (`test_m98e_live_spatial.py` `9/9`, `test_m98d_passage_intelligence.py` `8/8`, `test_m8_live_monitoring.py`, `test_m97e_live_lab.py`): **`42 passed`** in `15.90 s`.
  - Complete backend suite (`pytest tests/ -rs -q`): **`1,000 passed, 9 skipped`** in `117.76 s` (`9` skipped in `test_phase9_integration.py` due to absent `deployment.pt`). Frontend unchanged since `08fbd90` (`npm run build` `534 ms` / `256.15 kB` gzip, `22` Vitest files / `123` tests, `oxlint` `0` errors).
