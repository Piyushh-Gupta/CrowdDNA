# CrowdDNA M9.9D — Cross-Camera Events & Coverage Analytics Acceptance Report

## 1. Executive Summary
- **Branch & Baseline:** `feat/m99d-cross-camera-analytics` branched from merged M9.9C `develop` HEAD (`2d4828fb0a6dfdfc0874ea94c9556b02b1ac7983`, PR #137).
- **Acceptance Status:** **`M9.9D_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`** — Unified authorized multi-camera timeline, rule-based temporal event correlation (`R1`, `R2`, `R3`) strictly classified as **Correlated Temporal Evidence (Not Confirmed Shared Incidents)** with explicit offline-job/stale exclusions and clock-provenance disclosures, persistent `camera_session_history` across recorded and unrecorded sessions, per-camera **Observed Monitoring Availability (Temporal Coverage)** and comparative analytics, formula-injection-safe authorized CSV/JSON exports (`events`, `correlations`, `coverage`, `combined`), and verified real-browser two-source workflow + RBAC isolation.

---

## 2. Implemented Capabilities & Scientific / Security Safeguards

| Capability | Files | Verified Guarantees |
|---|---|---|
| **Session History Persistence** | [camera_registry.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/camera_registry.py), [security.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/security.py), [session.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/session.py), [live.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/routes/live.py) | Adds SQLite `camera_session_history` (no `ON DELETE CASCADE` on `camera_id`, preserving historical deleted-camera analytics), persists `ended_at` & terminal events outside `LiveSession._lock` before transitioning observable state, records unrecorded sessions (`recording=False`), and safely normalizes partial/legacy disk `session.json` fields (`source`, `config`, `metadata`, `metrics`, `recording`). |
| **Unified Timeline & Rule Correlator** | [cross_camera_models.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/cross_camera_models.py), [cross_camera_analytics.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/cross_camera_analytics.py), [routes/cross_camera.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/routes/cross_camera.py), [app.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/app.py) | Enforces `_require_local` and `identity` (`admin` all; `operator`/`viewer` owner-only) across `ops_incidents`, `camera_session_history`, live snapshots, and `observations.jsonl`; redacts RTSP/HTTP credentials & paths; neutralizes CSV formulas (`=`, `+`, `-`, `@`, `\t`, `\r`); logs `cross_camera_exported` audits; excludes offline `job` & stale buffers from temporal correlation; emits `classification="correlated_temporal_evidence"` with Rules `R1`, `R2` (preserving exact tag label), `R3` and `/monitoring?source=local&session=...` normalization for webcams. |
| **Temporal Coverage & Comparative Analytics** | [crossCamera/api.ts](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/crossCamera/api.ts), [CrossCameraCoveragePanel.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/crossCamera/components/CrossCameraCoveragePanel.tsx), [CrossCameraTimelinePanel.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/crossCamera/components/CrossCameraTimelinePanel.tsx), [crossCamera.css](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/crossCamera/crossCamera.css) | Strictly reports **Observed Monitoring Availability (Temporal Coverage)**, `Recorded frames` vs `Unavailable (unrecorded)` freshness (no fabricated `0%` or `100%`), observation gap counts/max duration, frame yield & FPS, and strictly per-camera headcount bounds (zero cross-camera ReID or global unique occupancy sums). Recomputes `end_at` cleanly on Refresh and debounces search cleanly. |
| **Workspace Integration & Responsive Fixes** | [Product.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/product/Product.tsx), [analytics/pages/index.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/analytics/pages/index.tsx), [scms.css](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/product/scms.css), [retry.ts](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/api/retry.ts), [LiveRecordingList.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/live/components/LiveRecordingList.tsx), [live/pages/index.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/live/pages/index.tsx) | Integrates unified timeline & correlations on `/logs` alongside retained `ops_incidents` investigation note editing, adds `Cross-camera evidence exports` on `/reports`, adds `Single-session deep dive` vs `Cross-camera coverage & comparison` toggle on `/analytics` (clearing `job_id`/`session` cleanly on mode switch), adds null-safe `recording`/`source` guards across dashboards, and constrains table/grid overflow on desktop (`1440×900`) and mobile (`390×844`). |

---

## 3. Automated Test & Static Verification Results

| Suite | Command | Result |
|---|---|---|
| **Backend Lint (Ruff)** | `..\CrowdDNA\.venv\Scripts\python.exe -m ruff check crowdflow_dna/ tests/ training/` | **0 errors** (Exit `0`) |
| **Backend Complete Suite (`deployment.pt` active)** | `..\CrowdDNA\.venv\Scripts\python.exe -m pytest tests/ -rs -q` | **`1,037 passed, 0 failed, 0 skipped`** (`120.01 s`), including `tests/test_m99d_cross_camera_analytics.py` (`6/6`) |
| **Frontend Build** | `npm run build` (`tsc -b && vite build`) | **Exit `0`** (`192` modules transformed) |
| **Frontend Lint (Oxlint)** | `npm run lint` | **`0` errors** (`14` pre-existing warnings, `0` warnings in M9.9D files) |
| **Frontend Tests (Vitest)** | `npm test` | **`27` files passed, `147` tests passed** (`7.94 s`), including `tests/m99d_cross_camera_analytics.test.tsx` (`3/3`) |

---

## 4. Real-Browser Two-Source QA & Visual Evidence

- **Server & Sources:** Isolated RTX 5050 CUDA server (`CROWDDNA_MAX_LIVE_SESSIONS=2`, `CROWDDNA_SERVE_STATIC=1`) with MediaMTX TCP RTSP loopback `rtsp_mot01` (`MOT20-01`), looping `pets2009/pets09_s2l1_real_sample.mp4`, inactive unrecorded controls (`Concourse Dense Replay`, `Plaza Sample Replay`), seeded recorded sessions, cross-camera `Concourse A` / `#entry` incidents, and an offline benchmark job incident.
- **Observed Results:**
  1. Concurrent `/wall` inference (`2 / 2` active slots) -> stopped cleanly to `0 / 2`.
  2. `/logs`: Verified `Correlated Temporal Evidence` groups (`Multi-Camera Temporal Alert Co-occurrence` and `Shared Location or Tag Cluster`, `Excluded offline events: 1`), camera/severity/search filtering + `Refresh` + `Reset filters`, `PUT /api/operations/{live,job}/...` note persistence (`HTTP 204` on both live and offline incidents), CSV (`7,179` B) and JSON (`15,629` B) downloads (`HTTP 200`), and `/monitoring?source=replay&session=...` drill-down.
  3. `/analytics` (`1440×900` Light/Dark): Verified **Single-Session Deep Dive** loads cleanly (`0` runtime errors), switches smoothly to **Cross-camera coverage & comparison**, renders **Observed Monitoring Availability**, `Recorded frames` vs `Unavailable (unrecorded)` freshness, `2.8 s` max gap, `FPS` rates, Comparison table without desktop overflow (`main=944.8px`, `table=903.2px`), Camera cards in Dark mode, and `Combined CSV` (`9,518` B) / `Combined JSON` (`36,586` B) downloads (`HTTP 200`).
  4. `/`, `/reports`, & `390×844` Dark mobile: `/` and `/reports` (`Cross-camera evidence exports`) loaded cleanly without errors; mobile `/analytics?view=cross-camera` and `/logs` measured zero horizontal viewport overflow (`html=375.2px`, `main=345.2px`, `Cross-camera event filters=345.2px`, `Unified authorized event timeline=345.2px`).
  5. Viewer RBAC (`qa_viewer`): Strictly scoped to `Courtyard Sparse Replay` across `/logs` (`Correlation groups: 0`, `Excluded offline events: 0`, `0` mutation buttons) and `/analytics?view=cross-camera` (`Authorized cameras: 1`), with zero cross-user leakage.
- **Local Visual Artifacts (git-ignored under `data/m99d/`):**
  - Curated screenshots: `data/m99d/screenshots/01_overview_light.png` through `09_viewer_rbac_isolation.png`
  - Demonstration walkthrough MP4: `data/m99d/m99d_demonstration.mp4` (`760,858` bytes)

---

## 5. Retained Limitations & Deferred Scope
- Cross-camera temporal correlations rely on event ingestion/receipt clocks rather than PTP/GPS hardware-synchronized shutter timestamps; grouping reflects temporal co-occurrence only and does not establish shared physical identity (no Re-ID).
- Coverage reflects temporal monitoring availability and freshness, not multi-camera spatial ground-plane coverage or FOV overlap geometry.
- Single-stream vs dual-stream benchmarking, formal extended soak testing, failure/recovery hardening, and consolidated M9.9 system architecture & reliability closure belong to **M9.9E**.
