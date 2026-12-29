# CrowdDNA M9.9B — Persistent Camera Management & Diagnostics Acceptance Report

## 1. Executive Summary
- **Branch & Baseline:** `feat/m99b-camera-management` branched from merged M9.9A `develop` HEAD (`19c2e80d8d9a7a235341a49bf62452145fbdb718`, PR #135).
- **Acceptance Status:** **`M9.9B_ACCEPTED`** — Versioned SQLite camera registry (`schema_version = 1`), RBAC- and ownership-isolated CRUD/filtering/control APIs, enrolled-source SSRF/credential safeguards, `SessionConfig` persistence with active-session mutation/deletion locks and recording preservation, bounded connection tests (`BoundedSemaphore(2)` without touching `inference_admission` or `inference_scheduler`), explicit 9-state monitoring lifecycle distinction (`registered`, `unmonitored`, `connecting`, `streaming`, `stale`, `paused`, `reconnecting`, `failed`, `disabled`), and the responsive Light/Dark SCMS Camera Management workspace (`/cameras`) verified cleanly across automated tests and real two-source browser QA.

---

## 2. Architecture & Security Controls

| Capability | Implementation | Verified Guarantees |
|---|---|---|
| **Versioned Persistent Registry** | [crowdflow_dna/live/camera_registry.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/camera_registry.py), [crowdflow_dna/api/security.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/security.py) | Stores stable UUIDv4, monotonic `version`, `display_name`, enrolled `source_id`, `source_kind`, `location`, `tags`, `description`, `enabled`, JSON `config` validated via `SessionConfig`, `owner_username` FK to `users`, creator/updater timestamps, last session/observed/test metadata inside SQLite alongside `registry_schema_versions`. Preserves state across server restarts and rejects stale `expected_version` writes (`409 Conflict`). |
| **RBAC, Ownership & Loopback** | [crowdflow_dna/api/routes/cameras.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/routes/cameras.py), [crowdflow_dna/api/access.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/access.py) | Enforces `_require_local` loopback checks, CSRF validation, `admin`-only camera CRUD (`POST`/`PATCH`/`DELETE` return `403` for operators/viewers), `admin`/`operator` scoped control (`start`/`stop`/`pause`/`resume`/`reconnect`/`test` allowed for admin or owning operator, `404` across non-owned accounts), `viewer` read-only visibility (`resources=None`/`admission=None` withheld), and audit events across CRUD/testing/lifecycle actions. |
| **Enrolled Source & SSRF Protection** | [crowdflow_dna/live/sources.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/sources.py), [crowdflow_dna/live/network.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/network.py) | Accepts only `available_sources()` IDs; arbitrary RTSP/HTTP URLs or traversal paths fail `422`. Network credentials and filesystem locators never persist into camera rows and never appear in API responses. |
| **Active-Session Locks & Recording Integrity** | [crowdflow_dna/api/routes/cameras.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/routes/cameras.py), [crowdflow_dna/api/routes/live.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/routes/live.py), [crowdflow_dna/live/session.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/session.py) | Blocks source changes, disabling, owner reassignments, incompatible `config` changes, and camera deletion (`409 Conflict`) while an associated `LiveSession` is active (`connecting`/`streaming`/`reconnecting`/`paused`/`stopping`). Deleting an inactive camera removes only the `cameras` registry row, preserving `ownership` and `data/live/<session_id>` recordings. |
| **Bounded Connection Test** | [crowdflow_dna/live/connection_test.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/connection_test.py) | Guarded by `BoundedSemaphore(2)` (`429` on overload), zero consumption of `inference_admission` or `inference_scheduler`, zero interruption to running cameras, `NetworkInlet` cleanup guaranteed in `finally:`, timeout-bounded `ffprobe` without `stderr` leakage, redacted response payload. Disabled cameras reject probes (`409`). |
| **9-State Monitoring & Diagnostics** | [crowdflow_dna/api/routes/cameras.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/api/routes/cameras.py) | Mutually exclusive derivation of `registered` (never monitored; `connectivity_status: "unverified"`), `unmonitored` (inactive post-session), `connecting`, `streaming`, `stale`, `paused`, `reconnecting`, `failed`, and `disabled`. Reports source FPS, analyzed FPS, freshness/age, dropped/overwritten/expired counts, E2E/inference/scheduler wait latency, last observed timestamp, and `"shared_process_and_system"` host resource telemetry. |
| **Concurrent Admission Separation** | [crowdflow_dna/live/admission.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/live/admission.py) | Preserves M9.9A safe default `CROWDDNA_MAX_LIVE_SESSIONS=1` and explicit experimental cap `2`, completely independent of unlimited registered camera inventory size. |
| **Camera Management Workspace** | [frontend/src/features/cameras/pages/index.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/cameras/pages/index.tsx), [CameraDrawer.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/cameras/components/CameraDrawer.tsx), [cameras.css](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/cameras/pages/cameras.css) | SCMS-aligned `/cameras` workspace with 5 KPI cards, search & multi-filter toolbar, role-gated inventory actions, connection test & lifecycle controls, active-session drawer lock, clearly labelled shared host resource panel, loading/empty/unavailable/403/error states, Light/Dark themes, and responsive mobile layout (`390×844` without horizontal overflow). |

---

## 3. Automated Test & Static Verification Results

| Suite | Command | Result |
|---|---|---|
| **Backend Lint (Ruff)** | `..\CrowdDNA\.venv\Scripts\python.exe -m ruff check crowdflow_dna/ tests/ training/` | **0 errors** (Exit `0`) |
| **Backend Complete Suite (`deployment.pt` active)** | `..\CrowdDNA\.venv\Scripts\python.exe -m pytest tests/ -rs -q` | **`1,027 passed, 0 failed, 0 skipped`** (`135.76 s`), including `tests/test_m99b_camera_management.py` (`4/4`) and `tests/test_m99a_multicamera_foundation.py` (`10/10`) |
| **Frontend Build** | `npm run build` (`tsc -b && vite build`) | **Exit `0`** (`472 ms`; `SpatialRenderer` `256.15 kB` JS + `0.88 kB` CSS gzip) |
| **Frontend Tests (Vitest)** | `npm test -- --run` | **`25` files passed, `132` tests passed** (`6.85 s`), including `tests/m99b_camera_management.test.tsx` (`4/4`) |
| **Frontend Lint (Oxlint)** | `npm run lint` | **`0` errors** (`14` pre-existing warnings, `0` new warnings in M9.9B files) |

---

## 4. Real-Browser Two-Source QA & Visual Evidence

- **Server & Sources:** Isolated RTX 5050 CUDA server (`CROWDDNA_MAX_LIVE_SESSIONS=2`, `CROWDDNA_SERVE_STATIC=1`) with MediaMTX TCP RTSP loopback `rtsp_mot01` (`MOT20-01`, `1920×1080 @ 25 FPS`) and local replay `pets2009/pets09_s2l1_real_sample.mp4` (`768×576 @ 7 FPS`).
- **Observed Workflow Results:**
  1. Initial Light theme (`1440×900`): `0` registered cameras, `0/2 active concurrent slots`, `Offline jobs: idle`, `GPU utilization: Unavailable`.
  2. Registered `North RTSP Gate` (`rtsp_mot01`) and `Courtyard Sparse Replay` (`pets2009/pets09_s2l1_real_sample.mp4`): both initialized as `registered` + `Connectivity unverified`.
  3. Non-destructive probes: `North RTSP Gate` `1073 ms` (`Connectivity reachable`), `Courtyard Sparse Replay` `66.8 ms` (`Connectivity reachable`).
  4. Simultaneous streaming (`2/2 active concurrent slots`): Courtyard streamed `2.4–3.02 / 7 FPS` (`0` drops), North RTSP streamed `9.22 / 25 FPS`, shared host panel showed `Shared system CPU: 8.3%`, `Shared process RAM: 1657 MiB`, `Shared process VRAM: 150 / 418 MiB`.
  5. Active locks & isolation: `Delete camera` & `Disable camera` disabled while streaming; Edit drawer disabled source/owner/enable/`SessionConfig` fields; `Pause` paused only `North RTSP Gate` while Courtyard continued streaming; stopping both returned `0/2` active slots and `unmonitored` states.
  6. Filter/search, Dark theme desktop (`1440×900`), mobile (`390×844` Dark theme: `html/body width = 375.2px <= 390px`, `main x = 15px`, zero horizontal overflow after responsive fix), stacked drawer labels (`step_61_shot_1.png`), and inactive deletion of `Courtyard Sparse Replay` leaving `North RTSP Gate` intact.
  7. Network & Console: Zero unexpected authenticated HTTP `>= 400` responses; pre-existing base64 `data:font/woff2` CSP font console error on `/cameras` documented without relaxing CSP.
- **Local Visual Artifacts (git-ignored under `data/m99b/`):**
  - Curated screenshots: `data/m99b/screenshots/01_initial_light.png` through `07_drawer_stacked_fixed.png`
  - Demonstration walkthrough MP4: `data/m99b/m99b_demonstration.mp4` (`900,988` bytes)

---

## 5. Deferred Scope & Known Limitations
- **Explicitly Deferred (M9.9C+):** Multi-camera video wall grid, cross-camera ReID, globally deduplicated occupancy counts, full venue/floorplan management, and production deployment packaging.
- **Retained Constraints:** Pre-existing CSP blocks inline base64 `woff2` font loads on SCMS routes (`default-src 'self'`), `gpu_utilization_pct` reports `None`/`Unavailable` without `nvidia-ml-py`, and physical RTSP/webcam hardware availability remains environment-dependent.
