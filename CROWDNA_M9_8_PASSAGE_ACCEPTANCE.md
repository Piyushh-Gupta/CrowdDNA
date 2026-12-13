# CrowdDNA M9.8D — Spatial & Passage Intelligence Acceptance Report

## 1. Scope & Baseline
- **Branch:** `feat/m98d-passage-intelligence` (created from verified `develop` commit `87c7985`)
- **Milestone:** M9.8D — Advanced Spatial & Passage Intelligence inside the M9.8C.1 Digital Twin
- **Preserved Contracts:** M5 frozen YOLOv8s + BoT-SORT perception, M6/M8 scientific safeguards & calibration gating, M9 security/CSRF/ownership boundaries, and M9.8C.1 renderer & clock provenance. No live-stream 3D rendering or model tuning introduced.

## 2. Architecture & Scientific Guardrails
1. **Authoritative Backend Measurement (`crowdflow_dna/api/passage_intelligence.py`):**
   - Drives `OperationalEvaluator` directly (`_line_state`, `_zone_side`, `_continuous_elapsed`) for exact numerical parity with `/telemetry` cumulative counters (`forward`, `reverse`, `entries`, `exits`, `person_seconds`, `peak_occupancy`) and MOT prediction tracks.
   - Track journeys split strictly across `epoch` transitions, `valid=False` frames, skipped source ordinals, or inter-observation intervals exceeding `max_gap`. Unobserved gaps and cross-epoch segments are never bridged (`gap_interrupted=True`).
   - `complete` trip classification is computed exclusively when at least two distinct configured gate roles (`entry`, `midpoint`, `exit`) exist in `ops_passage_gates` and the unbroken segment is observed traversing those roles in chronological forward or reverse sequence. Under single-line/unconfigured fallback (`gate_mode="implicit_lines"`), complete origin-to-destination trips remain `0` (`partial` only).
   - Missing/invalid observations emit `occupancy=None` in `series` and are rendered as explicit dashed gap bands in SVG charts rather than `0` interpolation.
2. **Configurable Gates & Ownership Isolation (`operational_models.py`, `operational_store.py`, `routes/operations.py`):**
   - `ops_passage_gates` stores immutable `(kind, artifact, revision)` gate mappings with `ON DELETE CASCADE` to `ops_revisions` and `ownership`.
   - Protected under ASGI `AccessBoundary` (`_OPERATIONS_ARTIFACT`): requires authenticated ownership (`401` unauthenticated, `404` wrong user), viewer write rejection (`403` on `PUT /passage-gates`), CSRF headers on `PUT`, optimistic `expected_revision` checks (`409` on stale revision), disjoint shape validation (`422`), and spreadsheet formula neutralization (`'=`, `'+`, `'-`, `'@`) in `GET /passage.csv`.
3. **3D Scene Overlays & Passage UI (`frontend/src/features/product/`, `frontend/src/features/live/`):**
   - `SpatialOperationalOverlays.tsx` renders active revision counting lines (colored by Entry `#1da87a`, Midpoint `#e49a20`, Exit `#655cf6`), zones, and server incident pins onto either schematic or calibrated ground planes using pooled `BufferGeometry`, `LineSegments`, and `InstancedMesh` primitives.
   - `SpatialConcentration.tsx` projects authoritative server 24×14 grids (`heatmaps.concentration` in **footpoints / cell** or `heatmaps.dwell` in **person-seconds / cell**).
   - `PassageWorkspace.tsx` renders within the Digital Twin for both completed offline jobs (`kind="job"`) and archived live recordings (`kind="live"`), providing 4 KPI cards, gate role editor, synchronized Occupancy/Midpoint & Directional Flow charts with interactive playhead and peak navigation, multi-filter Track Explorer, bidirectional selection across 2D (`SceneFootageOverlay`) ↔ 3D (`SpatialPeople`) ↔ table, and filtered CSV downloads.

## 3. Measured Verification Results

### 3.1 Automated Suites (Post-Final-Edit)
- **Backend Ruff (`ruff 0.3.2`):** `ruff check crowdflow_dna/ tests/ training/` passed (`0` errors).
- **Backend Pytest (`pytest tests/ -rs -q`, `PYTHONPATH=data\m9\runtime-api;.` in `.venv`):** **`988 passed, 9 skipped`** (the 9 skipped cases are in `tests/test_phase9_integration.py` due to `deployment.pt` not being placed at repository root; `tests/test_m98d_passage_intelligence.py` passed `5/5`).
- **Frontend Build (`npm run build`):** `tsc -b && vite build` passed in `491 ms`; lazy `SpatialRenderer` chunk measured **`255.77 kB` gzip** (`<= 300 kB` budget). Zero chunk bytes loaded on `/monitoring` until **Open 3D view** is clicked (`lazy_chunk_0_before_open: true`).
- **Frontend Vitest (`npm test -- --run`):** **`21` test files passed (`118` tests passed)**.
- **Frontend Lint (`npm run lint`):** `oxlint` finished in `29 ms` with **`0` errors** (`13` pre-existing repo warnings outside M9.8D).

### 3.2 Real Browser Hardware QA (`Edg/159.0.4402.55`, Intel(R) UHD Graphics D3D11)
Executed against isolated sandbox (`data/m98d/verify_m98d.py`) across sparse, dense, and archived live fixtures:

| Check / Scene | Measured Result |
|---|---|
| Sparse Footage (`PETS2009`, Light theme, 3 gates + 1 zone) | `5.13` avg / `8` peak occupancy @ `20.14 s`, `4` midpoint passages (`3 A→B`, `1 B→A`), `5.38 / min`, `1` complete / `32` partial trips, CSV row parity (`33` tracks), `100%` valid coverage |
| Dense Footage (`MOT20-05`, Dark theme, 3 gates + 1 zone) | `120.18` avg / `151` peak occupancy, `21` midpoint passages (`11 A→B`, `10 B→A`, directional balance `0.0476`), `30.09 / min`, `2,622` partial trips, 2D-to-3D click sync on track `#1`, Dwell heatmap active |
| Archived Live Session (`/live?session=0972091b...`) | `clock=session_source_aligned`, `124.97` avg / `152` peak, `4` midpoint passages (`14.18 / min`), multi-epoch gap breaks rendered explicitly without stitching trips |
| API Ownership & Security (`401` / `404` / `403`) | Unauthenticated `401`, wrong owner `404` (`/passage` & `/passage.csv`), viewer `403` (`PUT /passage-gates`) |
| **1,000-Marker Hardware Budget (+ lines, zone, 24×14 heatmap, incidents)** | **`11` max draw calls** (`<= 50`), **`6.2 ms` P95 frame interval** (`<= 33.3 ms`), **DPR `1.0`** (`<= 1.5`), **`20/20` canvas disposals**, **`0` console errors**, **`0` API errors** |

Local browser evidence (`m98d-twin-overlays-light.png`, `m98d-passage-charts-light.png`, `m98d-sparse-filtered-light.png`, `m98d-dense-dark-dwell.png`, `m98d-dense-dark-workspace.png`, `m98d-live-archive.png`, `m98d-stress-1000.png`, `m98d-demonstration.mp4`) is retained locally under `data/m98d/` outside Git.

## 4. Known Limitations
1. **Tracking Fragmentation in Extreme Occlusion:** In dense scenes like `MOT20-05` (`151` concurrent detections over `41.88 s`), identity fragmentation under heavy occlusion limits contiguous cross-scene track survival; under configured 3-gate boundaries, `complete_trips` remained `0` (`2,622` `partial` segments) because tracks were not falsely stitched across occluded/broken intervals.
2. **Perspective & Calibration Scope:** Line crossings and zone occupancy operate on normalized image-plane footpoints (`Mode A`), whereas calibrated `Mode B` ground projection displays metric scene coordinates when homography exists without inferring physical speed/density gates beyond configured shape boundaries.
3. **Human Behavioral Validation:** Passage metrics measure observed coordinate trajectories and boundary events rather than ground-truth behavioral intent or crowd safety risk.
