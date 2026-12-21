# CrowdDNA M9.9C — Multi-Camera Monitoring Dashboard Acceptance Report

## 1. Executive Summary
- **Branch & Baseline:** `feat/m99c-multicamera-dashboard` branched from merged M9.9B `develop` HEAD (`a1bd246e930fe3272b8969ef2dde35cd50aecf82`, PR #136).
- **Acceptance Status:** **`M9.9C_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`** — Responsive `1×1`, `1×2`, and `2×2` multi-camera monitoring wall (`/wall`), lightweight 2D canvas annotated previews, session-scoped WebSocket isolation with bounded reconnects (`MAX_RECONNECT_ATTEMPTS = 5`), independent per-tile lifecycle controls and error isolation, upgraded Command Center (`/`) live count and multi-stream summaries, webcam-to-local monitoring drill-down normalization, and strict preservation of M9.9A's safe default (`1`) and experimental (`2`) concurrent inference caps across `4` display tiles.

---

## 2. Implemented Capabilities & Architecture Controls

| Capability | Files | Verified Guarantees |
|---|---|---|
| **Session-Scoped Tile WebSockets** | [useTileSessionSocket.ts](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/wall/hooks/useTileSessionSocket.ts) | Opens `WS /api/live/sessions/{id}/ws` only for active streamable sessions, rejects mismatched `payload.id` and out-of-order sequences (`seq < lastSeq` unless version/epoch increased), degrades freshness via `heartbeat` + 250ms receipt-elapsed clock (`effectiveFresh`), stops reconnects on unmount, terminal session states (`stopped`/`completed`/`failed`), or close code `1008`, and bounds automatic retries to `5` attempts with manual `Retry stream`. |
| **Lightweight 2D Canvas Tiles** | [WallTileCanvas.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/wall/components/WallTileCanvas.tsx) | Renders decoded JPEG + deterministic track-ID boxes (`object-fit: contain`) strictly when `fresh === true && showBoxes === true`; renders zero Three.js/WebGL inside wall tiles; displays accessible placeholders (`registered`, `unmonitored`, `connecting`, `reconnecting`, `stale`, `paused`, `failed`, `disabled`, `stopping`) and withholds overlays whenever `!fresh`. |
| **Per-Tile Controls, Telemetry & Isolation** | [CameraWallTile.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/wall/components/CameraWallTile.tsx) | Independent `Start`, `Pause`, `Resume`, `Reconnect`, `Stop` scoped to `admin`/`operator` with camera-keyed `busyState` and `actionError` isolation; shows `—` (never `0`) when `!fresh` or unmonitored; exposes FPS, latency/freshness, experimental risk indicator states (`CALIBRATION_REQUIRED`, `INSUFFICIENT_DATA`, `UNAVAILABLE` preserved), recording state, `/monitoring?source=<normalized>&session=<id>` (normalizing `webcam` -> `local`), `/reports?session=<id>`, and `/cameras` navigation. |
| **Multi-Camera Wall & Shared Banner** | [index.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/wall/pages/index.tsx), [wall.css](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/wall/pages/wall.css), [routing/index.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/routing/index.tsx), [routing/lazy.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/routing/lazy.tsx) | Responsive `1×1`, `1×2`, `2×2` layouts, camera search, status quick filters, Pin & Focus mode in pure React state (never restarting backend inference); enforces `available_live_slots` disablement (`4` tiles do not authorize `4` sessions); labels CPU/RAM/VRAM explicitly as host/process shared resources; renders read-only `viewer` notice without querying `/api/live/diagnostics`. |
| **Command Center Overview Upgrade** | [Product.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/product/Product.tsx), [cameras/pages/index.tsx](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/frontend/src/features/cameras/pages/index.tsx) | Replaces hardcoded single-stream `0 | 1` counters with `GET /api/cameras` admission + inventory summary and per-session `GET /api/live/sessions/{id}` detail fetches for fresh live count aggregation (`—` when unavailable/stale), links directly to `/wall` and `/cameras`, and normalizes `/monitoring?source=webcam` to `local`. |

---

## 3. Automated Test & Static Verification Results

| Suite | Command | Result |
|---|---|---|
| **Backend Lint (Ruff)** | `..\CrowdDNA\.venv\Scripts\python.exe -m ruff check crowdflow_dna/ tests/ training/` | **0 errors** (Exit `0`) |
| **Backend Complete Suite (`deployment.pt` active)** | `..\CrowdDNA\.venv\Scripts\python.exe -m pytest tests/ -rs -q` | **`1,031 passed, 0 failed, 0 skipped`** (`183.70 s`), including `tests/test_m99c_multicamera_dashboard.py` (`4/4`) |
| **Frontend Build** | `npm run build` (`tsc -b && vite build`) | **Exit `0`** (`188` modules transformed) |
| **Frontend Lint (Oxlint)** | `npm run lint` | **`0` errors** (`14` pre-existing warnings, `0` warnings in M9.9C files) |
| **Frontend Tests (Vitest)** | `npm test` | **`26` files passed, `144` tests passed** (`7.83 s`), including `tests/m99c_multicamera_dashboard.test.tsx` (`12/12`) |

---

## 4. Real-Browser Two-Source QA & Visual Evidence

- **Server & Sources:** Isolated RTX 5050 CUDA server (`CROWDDNA_MAX_LIVE_SESSIONS=2`, `CROWDDNA_SERVE_STATIC=1`) with MediaMTX TCP RTSP loopback `rtsp_mot01` (`MOT20-01`, `1920×1080 @ 25 FPS`), looping `pets2009/pets09_s2l1_real_sample.mp4` (`768×576 @ 7 FPS`), plus enrolled inactive tiles (`m8_replays/mot20_05_native_sample.mp4`, `mot20/mot20_01_sample_60f.mp4`).
- **Observed Results:**
  1. Initial Light (`1440×900`): `2×2` wall displayed all `4` enrolled cameras with `0 / 2` active slots and `—` for count/tracks/indicators (`0` never shown); Command Center displayed `0` (`0/2 experimental cap`) and links to `/wall` and `/cameras`.
  2. Simultaneous dual streaming (`2 / 2`): `Courtyard Sparse Replay` (`count 3`, `2.4 / 7 FPS`, `94 ms · Fresh`, `Directional Flow Disorder (Polar Proxy) · ELEVATED (Experimental)`) and `North RTSP Gate` (`count 20–27`, `6.2–7.5 / 25 FPS`, `60–75 ms · Fresh`, `HIGH (Experimental)`) streamed side by side while inactive `Concourse Dense Replay` and `Plaza Sample Replay` had `Start` disabled cleanly.
  3. Non-destructive layouts, Pin & Focus, Pause isolation & Overview: Switching `2×2` -> `1×2` -> `1×1 Focus` -> `Exit focus`, toggling Bounding boxes / Track IDs, and filtering kept streams uninterrupted; pausing `North RTSP Gate` withheld boxes/counts (`—`) while Courtyard continued uninterrupted (`48 ms · Fresh`); Overview showed `Active cameras: 2` (`2/2 experimental cap`) and `Current count: 16 Across 2 fresh streams`; `Live & 3D Workspace` drill-down opened `/monitoring?source=replay&session=...` cleanly (`Open 3D view` synced to `Observed identities 2`).
  4. Dark theme (`1440×900` & mobile `390×844`): Crisp contrast and zero horizontal overflow (`375.2px <= 390px`).
  5. Viewer RBAC (`qa_viewer`): Scoped strictly to `Courtyard Sparse Replay`, displayed read-only banner, rendered `0` Start/Stop/Pause/Resume buttons, and triggered zero `403` errors.
  6. Console & Network: Known CSP inline `data:font/woff2` warning remained documented without weakening CSP; zero `403` or `5xx` errors occurred.
- **Local Visual Artifacts (git-ignored under `data/m99c/`):**
  - Curated screenshots: `data/m99c/screenshots/01_overview_initial_light.png` through `10_wall_viewer_rbac.png`
  - Demonstration walkthrough MP4: `data/m99c/m99c_demonstration.mp4` (`761,441` bytes)

---

## 5. Retained Limitations & Deferred Scope
- Multi-camera inference remains capped at experimental `2` concurrent streams (`1` default) regardless of `2×2` display layout.
- Live session drill-down to `/monitoring?source=...&session=...` issues background `/chart` and `/report` `404` checks while a session is still live before recording finalization (pre-existing `LiveMonitorPage` archive fetch behavior; harmless to live playback).
- Cross-camera temporal event correlation, coverage/downtime analytics, and cross-camera exports are deferred to **M9.9D**; single-vs-dual formal benchmarking and extended soak testing are deferred to **M9.9E**. Cross-camera ReID and globally deduplicated occupancy remain excluded.
