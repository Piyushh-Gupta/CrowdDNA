# CrowdDNA M9.10 — Venue, Floorplan & Event Management Acceptance Report

**Status:** `M9.10_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`
**Branch:** `feat/m910-venue-management` (from verified `develop` [`2c73f7d`](https://github.com/Piyushh-Gupta/CrowdDNA/commit/2c73f7d))

---

## 1. Delivered Capabilities & Architecture

### Backend (`crowdflow_dna/venues/`, `crowdflow_dna/spatial/polygon.py`, `crowdflow_dna/api/`)
- **Persistent Versioned Registry (`venues/store.py`, `api/security.py`):** Added `VENUE_SCHEMA` (`venues`, `floors`, `floorplan_images`, `floorplan_revisions`, `operational_events`, `venue_camera_assignments`, `operational_event_sessions`) with `registry_schema_versions['venue_registry'] = 1`, optimistic concurrency (`expected_version`, `expected_revision_id` → `409 Conflict`), append-only immutable `floorplan_revisions`, historical assignment retention across camera deletion (`camera_deleted: true`), and `409 Conflict` safe deletion blocking when active events or live sessions (`{"connecting", "streaming", "reconnecting", "paused", "stopping"}`) are bound.
- **Secure Floorplan Media Handling (`venues/media.py`, `api/access.py`):** Tightened `AccessBoundary.__call__` to raise the body limit (`10 MiB + 64 KiB`) exclusively on `POST /api/venues/<uuid>/floors/<uuid>/floorplan`. Validates PNG/JPEG/WebP by magic bytes and Pillow (`formats=["PNG","JPEG","WEBP"]`, `verify()`), blocks SVG/HTML/polyglots (`415`/`422`), enforces `<= 10 MiB` (`413`) and `64..8192` px (`<= 25M` pixels / decompression bombs → `422`), re-encodes via Pillow to strip EXIF/XMP/ICC/trailing bytes into path-jailed UUID storage, and serves images with `X-Content-Type-Options: nosniff` and `Cache-Control: private, no-store`.
- **APIs, Filtering, RBAC & Redaction (`api/routes/venues.py`, `routes/cameras.py`, `api/app.py`, `spatial/polygon.py`):**
  - Shared `crowdflow_dna/spatial/polygon.py` across `venues/schemas.py` and `api/operational_models.py` (cleanly severing package circular imports).
  - Enforced `_require_local`, CSRF, `CORSMiddleware` (`PUT` enabled alongside `GET/HEAD/POST/PATCH/DELETE`), admin-only CRUD/upload/assign/delete, owner-scoped operator transitions (`active`/`completed` + session bind, `403` on admin actions), read-only `viewer`, `404` cross-owner isolation, cross-owner camera metadata redaction on assignment hydration, and `venue_*` audit logging.
  - Exported `build_camera_view` in `routes/cameras.py` and added `venue_id`, `floor_id`, and `event_id` filters to `GET /api/cameras`.

### Frontend (`frontend/src/features/venues/`, `routing/`, `cameras/`, `wall/`, `product/`)
- **SCMS `/venues` Workspace (`venues/pages/index.tsx`, `FloorplanEditorCanvas.tsx`, `VenueFormsPanel.tsx`, `VenueAssignmentsPanel.tsx`, `VenueMonitoringPanel.tsx`):**
  - Full Venue/Floor CRUD, Operational Event scheduling & lifecycle transitions (`planned -> active -> completed` / `planned -> cancelled`), multipart CSRF floorplan upload, lightweight 2D SVG floorplan editor (`[0..1]` camera pins, orientation & optional symbolic FoV cone, zone polygons, portals, counting lines, keyboard Arrow/Shift+Arrow nudging + SVG focus styling, immutable revision creation, read-only historical revision selector), camera-to-floor/event assignment & session binding, and per-camera monitoring panel with bounded `5000 ms` visibility-aware polling, `1000 ms` `stale_after_s` expiry, and `"All floors"` filter preservation.
- **Navigation & Cross-Page Filtering:** Registered `/venues` in router + `ProductShell` nav and integrated URL-synced `venue_id` / `floor_id` / `event_id` dropdown filters into `/cameras` and `/wall`.

---

## 2. Scientific Integrity Safeguards
- Every camera marker and symbolic FoV cone carries `"Manual visual operator reference — not measured spatial coverage"`.
- `/api/venues/{id}/monitoring` and `VenueMonitoringPanel` enforce `VENUE_MONITORING_NOTICE` (`aggregation_policy = "per_camera_isolated"`, `summation_prohibited = true`), display each camera's independent `calibration_status` (`per_camera_ground_plane` vs `uncalibrated_image_pixels`), gate stale observations to `'—'` / `'Unavailable (stale)'`, and never sum headcounts or infer physical overlap/distances across cameras.

---

## 3. Verification Results

- **Backend Ruff:** `ruff check crowdflow_dna/ tests/ training/` → **`0` errors**
- **Standalone Module Imports:** `python -c "import crowdflow_dna.venues, crowdflow_dna.venues.schemas, crowdflow_dna.venues.media"` → **`CIRCULAR_IMPORT_FIXED_OK`**
- **Backend Pytest (authentic `deployment.pt`):** `pytest tests/ -rs -q` → **`1,063 passed, 0 failed, 0 skipped`** (`206.70 s`, including `tests/test_venue_store.py`, `tests/test_venue_api.py`, and `tests/test_venue_security_and_provenance.py`)
- **Frontend Production Build (`tsc -b && vite build`):** **`200` modules transformed, exit `0`**
- **Frontend Lint (`oxlint`):** **`0` errors** (`14` pre-existing `react(only-export-components)` warnings in legacy files)
- **Frontend Vitest (`npm test`):** **`32` test files / `174` tests passed** (`10.46 s`, including `src/features/venues/venues.test.tsx` `7/7`, `venues.integration.test.tsx` `1/1`, and `src/features/wall/wall.venueFilter.test.tsx` `2/2`)
- **Real-Browser GPU QA (`1440×900` Light/Dark & `390×844` Mobile):** Verified Venue/Floor CRUD, `m910_floorplan.png` upload (`Rev #1`), interactive camera pin + counting line + zone editing saved to `Rev #2`, read-only `Rev #1`, `planned -> active` event lifecycle (`Mark completed` only), per-camera monitoring with stale gating and `"All floors"` persistence, `/wall?venue_id=...&floor_id=...` filtering, zero `390×844` horizontal overflow, and clean `0 / 2` stream stop (`data/m910/screenshots/m910_*.png`).

---

## 4. Known Limitations
1. Floorplan camera markers, portals, zones, counting lines, and optional symbolic FoV cones are manually positioned schematic references (`uncalibrated_visual_reference`) and do not establish calibrated multi-camera spatial overlap or metric floorplan measurements.
2. Live concurrent admission remains capped at `1` default / `2` experimental streams.
3. Operator date/time scheduling inputs convert in the browser's local timezone while storage persists UTC epoch seconds.
