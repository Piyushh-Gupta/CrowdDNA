# CrowdDNA — Phase 2 Product Specification & Information Architecture

**Document ID:** `CDNA-P2-PROD-SPEC-2026-12`  
**Target Codebase:** `C:\Users\piyus\Downloads\CrowdDNA-M4`

---

## 1. Product Identity & First-Time Visitor Journey

**CrowdDNA — Video-Based Crowd Intelligence**
A local-first computer vision and crowd-dynamics platform that processes uploaded surveillance or crowd footage to extract pedestrian detections, persistent tracking trajectories, continuous occlusion-resilient density estimates (CSRNet), spatial region telemetry, and traceable heuristic risk indicators.

### Core Visitor Journey (0 to Result in < 60 Seconds)
1. **Land on Overview (`/`):** Within 5 seconds, a first-time visitor reads:
   - What CrowdDNA is and the occlusion/density problem it solves.
   - An interactive 6-stage **Pipeline Explorer** grounded strictly in M4's real stages (`Ingestion -> YOLOv8n -> ByteTrack -> CSRNet Density & Hybrid Gating -> Spatial & Temporal Measurement -> Annotated MP4 & Telemetry Export`).
   - A **Live Verified Showcase** backed by actual persisted jobs in `GET /jobs` (e.g., playing real `annotated.mp4` + telemetry from completed M4 runs on PETS09/MOT20, or an honest empty-state CTA if no jobs exist yet).
   - Real **System Health & Compute Status** queried live from `/health`, `/health/ready`, and `/system/diagnostics`.
2. **Analyze a Video (`/video-analysis`):**
   - Upload an `.mp4` or `.avi` video (or click a verified local sample if present via backend sample runner) -> Inspect client-side file metadata -> Select backend-supported mode (`discrete_tracking`, `standalone_density`, or `hybrid`) + honest calibration disclosure -> Submit `POST /inference`.
   - Watch real queued/running status polling (`GET /jobs/{id}`) with working **Cancel Job** (`DELETE /jobs/{id}`).
   - Inspect completed results directly inside the **Video Intelligence Workspace**: playable `annotated.mp4` (`GET /jobs/{id}/video`) synced with `VideoPlayerWithCanvas` telemetry HUD, interactive risk/count scrubber, per-frame `CrowdIntelligenceCard` + Fruin LoS / indicator statuses (`UNVALIDATED_EXPERIMENTAL_HEURISTIC`), and real CSV / JSON / MP4 downloads.
3. **Explore Deep Views Across Persisted Jobs (`/analytics`, `/spatial`, `/history`):**
   - Switching to `/analytics` or `/spatial` reads **actual persisted completed jobs** from `/jobs` (selected via URL `?job_id=` or job selector dropdown), computing real time-series charts, speed/density distributions, estimation method breakdowns, and real `region_measurements` / `virtual_lines` / `calibration` status—or clearly displaying what data is missing (e.g., Mode A `IMAGE_PROXY` uncalibrated vs Mode B `PHYSICAL`).
4. **Verify System Integrity (`/models`, `/live`, `/settings`):**
   - `/models` renders real device diagnostics (CUDA/CPU probe, PyTorch version, GPU name) and real on-disk checkpoint inventory alongside actual documented evaluation metrics.
   - `/live` clearly separates browser webcam preview (`getUserMedia` only — explicitly labeled **"No Server AI Inference Active on Webcam"**) from offline video pipeline analysis.
   - `/settings` runs real HTTP pings (`/health/live`, `/health/ready`, `/version`, `/system/diagnostics`), persists real preferences to `localStorage` (`defaultCountingMode`, `autoScrubVideo`, `preferredOverlayHud`), and applies them in `/video-analysis`.

---

## 2. Navigation & Page Hierarchy

Top Header Bar (responsive across `1440px`, `1280px`, `768px`, `390px` with compact spacing + mobile drawer button below `960px` so zero links clip or vanish):

| Route | Nav Label | Primary Purpose | Data Backing |
| :--- | :--- | :--- | :--- |
| `/` | **Overview** | Product introduction, problem statement, 6-stage real pipeline diagram, real persisted run showcase, live system status, primary CTA | `/health`, `/health/ready`, `/system/diagnostics`, `/jobs` |
| `/video-analysis` (aliases `/inference`) | **Video Analysis** | Upload MP4/AVI (or run verified local sample), configure mode, monitor live job progress/cancel, inspect synchronized annotated video + telemetry + CSV/JSON/MP4 exports | `POST /inference`, `GET /jobs/{id}`, `DELETE /jobs/{id}`, `/video`, `/export/{csv,json}` |
| `/analytics` | **Analytics** | Real time-series charts (headcount, CSRNet vs discrete, flow order, stagnation, counterflow, density) & risk distribution for any completed job | `GET /jobs`, `GET /jobs/{id}` |
| `/spatial` | **Spatial** | Real calibration mode badge (`IMAGE_PROXY` vs `PHYSICAL`), ROI `region_measurements`, `virtual_lines`, `measurement_summary`, and calibrated area / RMSE when present | `GET /jobs`, `GET /jobs/{id}` |
| `/models` | **Model Center** | Live hardware diagnostics, on-disk checkpoints (`yolov8n.pt`, `csrnet_shanghaitech`, `crowddna_rf_v1`), counting mode guide, honest scientific validation status | `/health/ready`, `/system/diagnostics`, `/version` |
| `/live` | **Live Monitor** | Honest browser-only camera preview (`getUserMedia`) with explicit "Preview Only — No Live Backend Inference" notice + link to Video Analysis | Local browser `MediaStream` API (no fake bounding boxes) |
| `/history` | **History** | Searchable, filterable persisted job ledger with direct "Inspect in Video Analysis / Analytics / Spatial", MP4/CSV/JSON downloads, and permanent `Purge` | `GET /jobs`, `DELETE /jobs/{id}/purge` |
| `/settings` | **Settings** | Real health & diagnostics prober, persistent `localStorage` pipeline/UI defaults, real storage & job count summary | `/health/live`, `/health/ready`, `/version`, `/system/diagnostics`, `localStorage` |

---

## 3. Reusable Design System Specification

Adapted from `www.samsara.com-DESIGN.md` with CrowdDNA's industrial engineering precision:

- **Color System:**
  - Light Operational Surfaces: `--color-canvas: #FFFFFF`, `--color-surface: #F5F4F1`, `--color-surface-raised: #ECEBE8`, `--color-border: #E0DDD5`
  - High-Contrast Ink: `--color-ink: #1C1917`, `--color-text-secondary: #5C5852`
  - Brand Focus Accent: `--color-primary: #FEAE0F` (hover `#E59C07`, active `#CC8900`, on-primary `#1C1917`)
  - Dark Visual Viewports (Video Player, Charts, Hardware Badges): `--color-viewport-bg: #0B0F19`, `--color-viewport-surface: #151B28`, `--color-viewport-border: #222738`
  - Semantic Statuses: Safe `#10B981`, Warning `#FEAE0F`, Critical `#EF4444`, Info/Calibrated `#0284C7` / `#00CEFF`
- **Typography:**
  - Headings & Body: `Space Grotesk` (clean system fallback sans-serif)
  - Telemetry, Job UUIDs, Timestamps, Metrics: `Space Mono` (`tabular-nums`)
- **Geometry & Elevation:**
  - Sharp `0px` corners on cards, tables, badges, inputs; subtle `4px` radius on interactive buttons; `1px` crisp structural borders rather than glowing neon/glass blurs.
- **Responsiveness Rules:**
  - Header uses `flex-wrap` / compact gaps at `1280px` (zero CTA/link overlap) and switches cleanly to a keyboard-accessible hamburger drawer at `<= 960px` (`768px` tablet and `390px` mobile).
  - Data tables wrap cleanly inside `overflow-x: auto` containers (`min-width: 0` on grid children) so page-level horizontal scroll never occurs.
  - Video player HUD controls sit in a dedicated bar or well-spaced header outside overlapping video boxes so no text/box collision occurs.

---

## 4. Scientific Integrity & Empty-State Contracts

1. Every macroscopic indicator card and timeline panel displays the explicit classification pill: `UNVALIDATED_EXPERIMENTAL_HEURISTIC`.
2. Uncalibrated runs explicitly display `Mode A: IMAGE_PROXY (Uncalibrated)` and explain why `density_ped_m2` and physical `m/s` are `null` / unavailable unless ground-control points are supplied.
3. No fake sample arrays are injected into History, Overview KPIs, Analytics, Spatial, or Live Monitor. Where a capability is absent (e.g., live webcam inference, multi-zone custom floorplan coordinates, unrun jobs), an explicit, helpful empty/unavailable state explains why and links to the real upload workflow.
