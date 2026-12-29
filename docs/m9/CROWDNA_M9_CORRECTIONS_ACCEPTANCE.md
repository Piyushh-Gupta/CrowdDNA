# CrowdDNA M9.12–M9.15 Consolidated Corrections Acceptance Report

**Branch:** `fix/m9-consolidated-corrections` (from `develop` `5a8d3a9`, containing merged PRs #144–#147)  
**Scope:** Targeted post-audit corrections across M9.12 (Predictive Analytics) and M9.14 (Historical Investigation) without altering M5/M6 frozen perception/scientific thresholds, M9.13 queue measurement math/exports, M9.15 synthetic simulation isolation, or production deployment assumptions.

## 1. Corrections Implemented

### Predictive Correctness (M9.12)
- **Strict horizon/step contract (`crowdflow_dna/predictive/forecaster.py`, `crowdflow_dna/api/routes/predictive.py`, `frontend/src/features/predictive/components/PredictiveAnalyticsPanel.tsx`):**
  - Replaced silent rounding/truncation (`max(1, min(12, int(round(horizon_s / step_s))))`) with `resolve_horizon_steps(horizon_s, step_s)` requiring positive finite inputs, exact divisibility within `1e-6`, and `1 <= steps <= 12`.
  - Unsupported parameter combinations now raise `ValueError` / HTTP `422` cleanly before inference or unlinked-camera early returns, and the final forecast point aligns strictly to `origin_timestamp_s + horizon_s`.
  - Added `Forecast step` control (`1s`, `2s`, `5s`, `10s`) and client-side validation (including empty numeric field checks and `0..60s` persistence bounds) in `PredictiveAnalyticsPanel.tsx`.
- **Occupancy measurement-basis provenance & continuity breaks (`crowdflow_dna/predictive/schemas.py`, `features.py`, `anomaly.py`, `forecaster.py`, `routes/predictive.py`):**
  - Added `normalize_occupancy_basis()` and explicit `occupancy_basis` tracking on every `TemporalFeaturePoint`, matching `DISCRETE_TRACK` vs `DENSITY_ASSISTED_HYBRID` job semantics and preventing zone-scoped runs from inheriting scene-level basis labels.
  - Added `occupancy_basis` transitions into `_source_boundary()` so mid-stream counting switches emit `gap_before=True`, reset causal rolling statistics / EMA / rate-of-change, split causal anomaly episodes across all three detectors (`occupancy_surge`, `accumulation_spike`, `movement_pattern_shift`), and constrain `_trailing_contiguous()` forecasts strictly to uniform-basis trailing history.
  - Preserved full compatibility for valid legacy artifacts whose fallback counting basis stays uniform.
- **Persistence default evaluation & experimental Holt retention (`forecaster.py`, `evaluation.py`, `routes/predictive.py`, `PredictiveAnalyticsPanel.tsx`):**
  - Promoted `last_value_persistence` (`MAE 18.395, RMSE 23.271, sMAPE 19.71%` on `6,456` chronological native samples vs `damped_holt_conformal` `MAE 22.726, RMSE 32.444, sMAPE 22.37%`) as the default forecasting method across Python helper, API, and frontend UI, using isolated one-step persistence residuals for empirical conformal intervals (`walk_forward_persistence_empirical_quantile_sqrt_steps`).
  - Kept `damped_holt_conformal` selectable and explicitly labelled experimental in UI, API responses, and disclosures, while updating `evaluation.py` limitation text accurately without retraining or altering held-out benchmarks.

### Historical Investigation & Provenance (M9.14)
- **Basis continuity breaks & export provenance (`crowdflow_dna/api/investigation_archive.py`, `crowdflow_dna/api/investigation_exports.py`, `InvestigationPlayback.tsx`):**
  - Unified occupancy basis normalization with `predictive.features.normalize_occupancy_basis` and enforced `gap_before=True` + `basis_transition` annotations whenever consecutive timeline points switch counting basis.
  - Exposed `occupancy_basis`, `source_clock`, and `counting_mode` across artifact timelines, `measurement_provenance`, linked evidence summaries, `ObservationTimeline` UI columns, CSV exports (dedicated `occupancy_basis` column plus non-empty observation `provenance`), and PDF exports (including multi-basis warnings).
  - Enforced fail-closed cross-basis comparison rejection (`_build_comparison()` and `Comparison` in `InvestigationWorkspace.tsx`, with deduplicated rejection messages) so mixed-basis, raw-detection, or incompatible counting-mode windows are never silently compared.
- **Authorized global event discovery & coverage disclosure (`investigation_archive.py`, `routes/investigation.py`, `InvestigationInventory.tsx`):**
  - Extended `/api/investigation/events` (`list_events()`) via `_queue_measurement_events()` to surface retained non-alert queue events from `queue_measurements`, preserving owner/admin RBAC isolation (including retired cameras via `queue_retired_cameras`), filters (`kind`, `camera_id`, `venue_id`, `floor_id`, `event_id`, `severity`, `from_ts`, `to_ts`, `search`), deterministic cross-source pagination, historical `queue_id` / `queue_revision` references, incident deduplication, `queue_measurement` classification, verified video seek offsets in `artifact_detail`, and exclusion of `sim_*` / synthetic simulation runs.
  - Added structured `search_coverage` metadata (`exhaustive: false`, `included_sources`, `excluded_sources`, `disclosure`) and rendered it in the Inventory Events UI so unindexed per-artifact retrospective anomalies are never misconstrued as exhaustively searched globally.

## 2. Verification & Measured Results

- **Backend Ruff (`ruff check crowdflow_dna/ tests/ training/`):** Passed (`0` errors).
- **Backend Pytest (`pytest tests/ -rs -q` with `CROWDDNA_MODEL_PATH=.../deployment.pt`):** `1,129 passed` in `318.81s` (`0` failed, `0` skipped; includes `test_m912_*.py`, `test_m913_*.py`, `test_m914_*.py`, `test_m915_*.py`, and legacy regressions).
- **Frontend Lint (`npm run lint` in `frontend/`):** `0` errors (`14` pre-existing `only-export-components` warnings in unrelated files).
- **Frontend Build (`npm run build`):** `tsc -b && vite build` succeeded cleanly.
- **Frontend Vitest (`npm test -- --run`):** `37` test files passed, `195` tests passed (`predictive.test.tsx`, `investigation.test.tsx`, `queues`, `simulation`, security, and closure regressions).
- **Authenticated Local Browser QA (`http://127.0.0.1:8012`, isolated seeded database):**
  - Verified sign-in, default `last_value_persistence` (`200 OK`), horizon/step inline validation (`+15s / 10s`), experimental `damped_holt_conformal` toggle, mixed-basis transition disclosures (`hybrid_basis_switch.mp4`), Events global search displaying `search_coverage` + `QA North Queue` retained queue events without any synthetic simulation leakage, video seeking to verified `REC 12.00s` (`2.00 s` recording time), `Basis` column + continuity break rendering, CSV (`14,001` bytes) & PDF (`31,028` bytes) downloads, and single non-duplicated withheld comparison banner after final frontend edit.
  - Local visual evidence stored under git-ignored `data/m9_corrections/screenshots/`.

## 3. Known Limitations & Boundaries

- **Epistemic / scientific status:** M11 human behavioural validation remains `PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`. Neither `last_value_persistence` nor experimental `damped_holt_conformal` constitutes validated crowd safety or incident prediction; empirical holdout coverage for the newly promoted persistence conformal intervals is not independently tabulated in the `damped_holt_conformal` MOT20/PETS2009 benchmark rows.
- **Global retrospective anomaly search:** Computing causal anomaly episodes requires per-artifact timeline extraction; global `/api/investigation/events` intentionally limits discovery to indexed `alert_incidents`, `ops_incidents`, and bounded `queue_measurements` and discloses that retrospective per-artifact anomalies are excluded globally.
- **Comparison API schema nuance:** When comparison is withheld in `artifact_detail`, `comparison` now returns `{ "available": false, "withheld_reason": ... }` rather than `null`, which all repository UI consumers and export builders handle cleanly.
