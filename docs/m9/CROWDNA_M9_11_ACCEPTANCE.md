# CrowdDNA M9.11 — Advanced Alerts & Incident Management Acceptance Report

**Status:** `M9.11_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`
**Branch:** `feat/m911-incident-management` (from verified `develop` [`ff8037b`](https://github.com/Piyushh-Gupta/CrowdDNA/commit/ff8037b))

---

## 1. Delivered Capabilities & Architecture

### Backend (`crowdflow_dna/alerts/`, `crowdflow_dna/api/`)
- **Persistent Alert & Incident Store (`alerts/schemas.py`, `alerts/store.py`, `api/security.py`):**
  - Added `ALERT_SCHEMA` (`alert_rules`, `alert_incidents`, `incident_audit_log`, `notification_preferences`, `in_app_notifications`) with `registry_schema_versions['alert_registry'] = 1`.
  - Unified M9.11 rule-triggered alerts, manual operator-confirmed incidents, promoted M9.9D cross-camera correlation groups, and existing `ops_incidents` geometry alerts via idempotent `UUID5` synchronization (`_sync_ops_incidents_locked`) with bidirectional note sync back to `ops_incidents`.
  - Implemented full lifecycle management (`open` → `acknowledged` → `investigating` → `resolved` / `dismissed` and reopen to `open`), mandatory resolution/dismissal reasons, assignee tracking, full investigation audit trails, logged first-response and resolution analytics (`None` when unmeasured, never fabricated zeros), and formula-safe CSV/JSON exports with locator redaction (`[redacted-source]`).
- **Deterministic Alert Evaluator & Live Wiring (`alerts/evaluator.py`, `api/routes/alerts.py`, `api/routes/live.py`, `api/app.py`):**
  - Evaluates `estimated_count`, `active_tracks`, `zone_occupancy`, and opt-in `experimental_indicator` rules strictly on `valid=True`, `fresh=True`, finite `captured_at` observations inside `LiveSession` (`_alert_sink`) and invalidates rule continuity timers on stale/disconnect/stop/pause/reconnect transitions.
  - Enforces `persistence_s`, `hysteresis_delta`, `cooldown_s`, `dedup_window_s`, `requires_calibration` fail-closed gating, and `evidence_quality == "COMPLETE"` + M6 evidence-level checks for experimental indicators.
  - Exposed authorized `/api/alerts/*` routes preserving `_require_local`, CSRF protection, RBAC (operator/admin write vs read-only `viewer` / cross-owner `404`), and per-user notification filtering (`include_experimental=False` by default, muted cameras/venues, quiet hours).

### Frontend (`frontend/src/features/alerts/`, `crossCamera/`, `product/`)
- **Unified Alerts & Incidents Workspace (`/logs` & `ProductShell` topbar):**
  - Added `IncidentInboxPanel` (multi-filter triage queue, explicit classification badges distinguishing validated rules, experimental unvalidated indicators, correlated temporal evidence, and operator-confirmed incidents, investigation drawer with lifecycle actions, assignee, note logging, audit trail, evidence drill-down links, and CSV/JSON downloads).
  - Added `AlertRulesPanel` (camera/venue/global scoped rule builder, persistence/hysteresis/cooldown settings, calibration gating toggle, enable/disable toggle, and experimental disclaimer notice).
  - Added `IncidentAnalyticsPanel` (status KPIs, unmeasured `—` response-time safeguards, and persistent notification preference controls stripping read-only server metadata on `PUT /api/alerts/preferences`).
  - Added header `NotificationBell` unread counter & popover linking directly to `/logs?incident=<id>`, plus one-click `"Promote to incident"` action on M9.9D correlation groups in `CrossCameraTimelinePanel`.

---

## 2. Scientific & Operational Safeguards
- Unvalidated behavioral alerts retain explicit `experimental_indicator` classification and `EXPERIMENTAL_ALERT_NOTICE` in rules, inbox items, API responses, exports, and preferences (`include_experimental` defaults to `false`).
- Correlated temporal groups remain labeled `correlated_temporal_evidence` (requiring human verification) without inferring shared individual identities across cameras.
- Calibration-required rules fail closed when `calibrated=False`; stale, invalid, or non-finite observations reset persistence timers and never raise actionable alerts.
- Response-time statistics omit unacknowledged/unresolved incidents and return `None` (`—` in UI) when `response_sample_count == 0` or `resolved_sample_count == 0`.

---

## 3. Verification Results

- **Backend Ruff:** `ruff check crowdflow_dna/ tests/ training/` → **`0` errors**
- **Backend Pytest (authentic `deployment.pt`):** `pytest tests/ -rs -q` → **`1,069 passed, 0 failed, 0 skipped`** (`205.91 s`, including `tests/test_m911_alerts_store_and_evaluator.py` and `tests/test_m911_alerts_api.py`)
- **Frontend Production Build (`tsc -b && vite build`):** **Exited `0`** (`0` errors)
- **Frontend Lint (`oxlint`):** **`0` errors** (`14` pre-existing `react(only-export-components)` warnings in unrelated files)
- **Frontend Vitest (`npm test`):** **`33` test files / `178` tests passed** (`10.35 s`, including `src/features/alerts/alerts.test.tsx` `4/4`)
- **Real-Browser GPU QA (`http://127.0.0.1:8012`, `1440×900` Light/Dark & `390×844` Mobile):**
  - Registered camera `Concourse North RTSP` on `rtsp_gate`, created `Concourse Live Count Rule` (`estimated_count >= 1`), verified experimental indicator notice in rule builder, streamed live RTSP footage (`~8.6 FPS`) triggering unread notification badge `1`, inspected deep-linked incident via notification bell popover, created manual confirmed incident, added note, transitioned `open -> acknowledged -> resolved` (`First response 12.2s`, `Resolve 14.5s`, `4` audit entries), caught and resolved `PUT /api/alerts/preferences` `422 extra_forbidden` metadata leak, verified `HTTP 200` + persisted checked state after reload, and verified clean `390×844` mobile stacking (`0` horizontal overflow; screenshots archived under `data/m911/screenshots/`).

---

## 4. Known Limitations
1. Experimental behavioral indicators remain unvalidated against external human ground-truth annotations (`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS` from M6).
2. Rule triggering requires live session frame processing; offline historical jobs are surfaced via `ops_incidents` sync and manual incidents rather than retrospective live rule replay.
3. Live concurrent admission remains capped at `1` default / `2` experimental streams.
