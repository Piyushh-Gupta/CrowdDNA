# CrowdDNA M9.8D — Spatial & Passage Intelligence Acceptance Report

## 1. Scope & Baseline
- **Branch:** `feat/m98d-passage-intelligence` (initial PR #132 baseline `be81e05` from verified `develop` commit `87c7985`)
- **Milestone:** M9.8D — Advanced Spatial & Passage Intelligence & Acceptance Closure inside the M9.8C.1 Digital Twin
- **Preserved Contracts:** M5 frozen YOLOv8s + BoT-SORT perception, M6/M8 scientific safeguards & calibration gating, M9 security/CSRF/ownership boundaries, and M9.8C.1 renderer & clock provenance. No live-stream 3D rendering or model tuning introduced.

## 2. Architecture & Scientific Closure Guardrails
1. **Strict Passage Semantics & Media Timestamp Reuse (`crowdflow_dna/api/passage_intelligence.py`):**
   - Drives `OperationalEvaluator` directly (`_line_state`, `_zone_side`, `_continuous_elapsed`) for exact numerical parity with `/telemetry` cumulative counters (`forward`, `reverse`, `entries`, `exits`, `person_seconds`, `peak_occupancy`) and MOT prediction tracks.
   - Track journeys split strictly across `epoch` transitions, `valid=False` frames, skipped source ordinals, or inter-observation intervals exceeding `max_gap`. Unobserved gaps and cross-epoch segments are never bridged (`gap_interrupted=True`).
   - Strict bidirectional four-state classification (`complete | partial | ambiguous | unavailable`): recognizes both valid forward (`entry -> [midpoint ->] exit`, `trip_direction="forward"`) and valid reverse (`exit -> [midpoint ->] entry`, `trip_direction="reverse"`) trips in unbroken epochs when supported by coherent non-mixed crossing directions and corridor progression (`cos_align >= -0.5`). Reverse partial sequences (`exit -> midpoint`, `midpoint -> entry`) classify as `partial` rather than false `ambiguous`. Same-timestamp multi-gate crossings require independently established, strictly separated line intersection fractions along the linear segment displacement (`segment_pos`, spacing `> 1e-6`); overlapping zones, zone+line ties, coincident X-line intersections, and edge-delayed ties reject cleanly to `ambiguous`. Unconfigured/single-line segments (`gate_mode="implicit_lines"`, `complete_trip_evidence="unavailable"`) emit `unavailable`. Summary exposes `complete_trips`, `forward_complete_trips`, and `reverse_complete_trips`.
   - Directly reuses M9.8B verified `upload_frames` and `recording_frames` media timestamp mapping; computes `media_seek_supported` from un-downsampled frames and sets `media_us=None` without guessing whenever verified PTS mapping is absent.
   - Bounds oversized JSON series (`> MAX_JSON_SERIES`) by partitioning homogeneous continuous runs (preserving `valid=False` gaps and `contiguous=False` epoch resets) and emitting self-describing time-bucket aggregates (`aggregated=True`, `ordinal=None`, `media_us=None`, `[bucket_start_s, bucket_end_s]`, `[bucket_start_ordinal, bucket_end_ordinal]`, `mean_occupancy`, `peak_occupancy`, `min_occupancy`, bucket-summed crossings, and `sample_count`) without masquerading as exact single observations.
   - Filters by `zone_id`, `direction`, `trip_status`, and `track_id` across the full track list *before* applying `limit`/`offset` pagination (`total_matching`), exports all matching unfiltered rows in `GET /passage.csv` with composite `trip_id` (`epoch:track_id:segment_index`) and `trip_direction`.
2. **Immutable Gate History, Single-Flight Probing & Bounded Caching (`operational_models.py`, `operational_store.py`, `routes/operations.py`, `spatial_archive.py`):**
   - Appends immutable gate revisions into `ops_passage_gate_history` alongside active `ops_passage_gates`, enforcing optimistic locking on both `expected_revision` and `expected_gate_revision` (`409` on conflict) and exposing revision history via `GET /passage-gates?history=true`.
   - `spatial_archive.media_index` adds thread-safe per-`(path, signature, upload)` single-flight probe deduplication and expands its LRU cache to `16` entries, eliminating concurrent `/spatial` + `/passage` double-`ffprobe` stalls (~`6.0–6.5 s` single probe -> `~12 s` eliminated on warm/concurrent reads).
   - `routes/operations.py` caches passage payloads in a bounded `12`-entry LRU keyed on `(kind, artifact, revision, gate_revision, content_sig)`.
   - Protected under ASGI `AccessBoundary` (`_OPERATIONS_ARTIFACT`): requires authenticated ownership (`401` unauthenticated, `404` wrong user), viewer write rejection (`403` on `PUT /passage-gates`), CSRF headers on `PUT`, disjoint shape validation (`422`), and spreadsheet formula neutralization (`'=`, `'+`, `'-`, `'@`) in `GET /passage.csv`.
3. **3D Scene Overlays, Low-Latency Playback & Passage UI (`frontend/src/features/product/`, `frontend/src/features/live/`):**
   - `SpatialOperationalOverlays.tsx` renders active revision counting lines (Entry `#1da87a`, Midpoint `#e49a20`, Exit `#655cf6`), zones, and server incident pins onto schematic or calibrated ground planes using pooled primitives; `SpatialConcentration.tsx` projects 24×14 server `heatmaps.concentration` (**footpoints / cell**) or `heatmaps.dwell` (**person-seconds / cell**).
   - `SceneLayoutEditor.tsx` renders 2D bounding boxes onto a lightweight `<canvas>` with coordinate `hitTestTrackBox` click selection (eliminating 151 per-frame SVG `<rect>` DOM updates); `spatialPlayback.ts` and archived live `<video>` switch from `preload="none"` to `preload="auto"` + immediate `readyState >= 2` painting so frame `0` decodes right on open without blocking on manual Play/Seek.
   - `PassageWorkspace.tsx` + `passageAnalytics.ts` keep the 4 essential KPIs and timestamp-scaled (`minTimeS..maxTimeS`) interactive charts prominent, disable seek buttons and chart clicks when `!media_seek_supported`, propagate composite `SelectedTrackIdentity` (`track_id`, `epoch`, `segment_index`) across 2D/3D/table, debounce `Track #` search (`200 ms`), wait for `telemetryReady` before fetching `/passage`, display prominent experimental crossing/proxy disclosures, and place gate configuration inside a collapsible `<details>` disclosure.

## 3. Measured Verification Results

### 3.1 Automated Suites (Post-Final-Edit)
- **Backend Ruff (`ruff 0.3.2`):** `ruff check crowdflow_dna/ tests/ training/` passed (`0` errors).
- **Backend Pytest (`pytest tests/ -rs -q`, `PYTHONPATH=data\m9\runtime-api;.` in `.venv`):** **`991 passed, 9 skipped`** (the 9 skipped cases are in `tests/test_phase9_integration.py` because `deployment.pt` is absent at repository root; `tests/test_m98d_passage_intelligence.py` passed `8/8` including forward/reverse complete trip classification, adversarial same-timestamp gate ties and corridor directionality, filter-before-pagination, M9.8B VFR duplicate-ordinal omission, downsampled time-bucket series preservation, and immutable gate history `409` checks).
- **Frontend Build (`npm run build`):** `tsc -b && vite build` passed in `453 ms`; lazy `SpatialRenderer` chunk measured **`255.77 kB` gzip** (`<= 300 kB` budget). Zero chunk bytes loaded on `/monitoring` until **Open 3D view** is clicked (`lazy_chunk_0_before_open: true`).
- **Frontend Vitest (`npm test -- --run`):** **`21` test files passed (`120` tests passed)**.
- **Frontend Lint (`npm run lint`):** `oxlint` passed (`0` errors, `14` pre-existing repo warnings outside M9.8D).

### 3.2 Real Footage Browser Hardware QA (`Edg/159.0.4402.55`, Intel(R) UHD Graphics D3D11)
Executed against isolated sandbox (`data/m98d/verify_m98d.py`) across sparse, dense, and archived live fixtures with analytical overlays (`Lines & zones`, `Incidents`, `Heatmap: Concentration/Dwell`) enabled:

| Real Footage Scene | Cold / Warm Spatial Open | Obs-to-Paint | Measured Analytical & Interactive Parity |
|---|---|---:|---|
| **Sparse (`PETS2009`, Light theme, 3 gates + 1 zone)** | `0.540 s` cold / `0.109 s` warm | `2.9 ms` | `5.13` avg / `8` peak @ `20.14 s`, `4` midpoint passages (`3 A→B`, `1 B→A`, `5.38 / min`), `1` complete (`0` fwd / `1` rev) / `26` partial / `1` ambiguous / `5` unavailable, chart seek (`0.0→28.29 s`), `3` immutable gate revisions, CSV `33/33` parity, `100%` coverage |
| **Dense (`MOT20-05`, Dark theme, 3 gates + 1 zone)** | `0.266 s` cold / `0.120 s` warm | `6.8 ms` | `120.18` avg / `151` peak @ `0.00 s`, `21` midpoint passages (`11 A→B`, `10 B→A`, balance `0.0476`, `30.09 / min`), `0` complete (`0` fwd / `0` rev) / `2189` partial / `3` ambiguous / `430` unavailable, CSV `2622/2622` all & `2189/2189` partial parity across pagination, 2D canvas click sync (`#1`), Dwell heatmap active |
| **Archived Live (`/live?session=0972091b...`)** | `2.799 s` cold / `0.134 s` warm | `2.4 ms` | `readyState=4` immediate paused decode, `clock=session_source_aligned`, `124.97` avg / `152` peak, `4` midpoint passages (`14.18 / min`), `complete_trip_evidence=unavailable` (`2094` unavail), explicit multi-epoch gap breaks without stitching |
| **API Ownership & Security** | — | — | Unauthenticated `401`, wrong owner `404` (`/passage`, `/passage.csv`), viewer `403` (`PUT /passage-gates`), unsupported seek UI buttons & static chart disabled check passed |

### 3.3 Separate Synthetic Stress & Disposal Budgets
Run independently after real footage captures using injected 1,000-marker synthetic telemetry (`sessionStorage['m98d-1000-stress']`) with active lines, zone, 24×14 concentration heatmap, and incidents:
- **Max Draw Calls:** **`11`** (`<= 50` budget)
- **Frame Interval P95:** **`6.2 ms`** (`<= 33.3 ms` budget)
- **Device Pixel Ratio (DPR):** **`1.0`** (`<= 1.5` budget)
- **WebGL Context Lifecycle:** **`20/20` contexts cleanly disposed** on repeated Open/Close cycles, **`0` console errors**, **`0` failed API requests**

Uninterrupted 1× continuous demos (`m98d-sparse-demo.mp4`, `m98d-dense-demo.mp4`, `m98d-archive-demo.mp4`) and screenshots (`m98d-twin-overlays-light.png`, `m98d-passage-charts-light.png`, `m98d-sparse-filtered-light.png`, `m98d-dense-dark-dwell.png`, `m98d-dense-dark-workspace.png`, `m98d-live-archive.png`, `m98d-stress-1000.png`) remain stored locally under `data/m98d/` outside Git.

## 4. Known Limitations
1. **Tracking Fragmentation in Extreme Occlusion:** In dense scenes like `MOT20-05` (`151` concurrent detections over `41.88 s`), identity fragmentation under heavy occlusion limits contiguous cross-scene track survival; under configured 3-gate boundaries, `complete_trips` remained `0` (`2,189` `partial`, `3` `ambiguous`, `430` `unavailable` segments) because tracks were not falsely stitched across occluded or broken intervals.
2. **Cold First-Probe Latency (`ffprobe`):** On an uncached video upload, the first `ffprobe` PTS/frame scan executes on CPU in `~6.0–6.5 s` bounded by two probe slots; single-flight deduplication ensures concurrent requests share one probe and warm repeats resolve in `< 1 ms`.
3. **Perspective & Calibration Scope:** Line crossings and zone occupancy operate on normalized image-plane footpoints (`Mode A`), whereas calibrated `Mode B` ground projection displays metric scene coordinates when homography exists without inferring physical speed/density gates beyond configured shape boundaries.
4. **Human Behavioral Validation:** Crossing, directional, and gate-passage indicators are labeled experimental and measure observed coordinate trajectories rather than ground-truth behavioral intent or crowd safety risk.
