# M9 progress

## Baseline and current changes

- Branched from integrated M8 `56d3823bcac6`. Existing local media, recordings, benchmark artifacts and model test files remain in place.
- Added a server-side account and session store, explicit migration of legacy ownership, authorization for protected API and WebSocket operations, CSRF, origin controls and bounded sign-in attempts.
- Added pinned camera relay policies and bounded HTTP request and offline job admission. Settings surfaces administrator operational status, and history exposes authorized recording deletion.
- A controlled 15-second RTSP smoke run successfully delivered frames through the pinned TCP relay. A 30-minute run on the same local fixture as M8 is collecting comparison evidence.
- Security, legacy compatibility, signed-in UI, backup, scientific parity and downstream reliability checks are pending closure. Raw logs are under `data/m9`.

## Closure

- Completed 1802.97 seconds of continuous maintained-runtime RTSP worker validation. The authenticated browser role, export and offline workflow checks passed.
- Added focused frontend Vitest security tests (`frontend/tests/m9_security.test.tsx`), enumerated legacy `.venv-gpu` dependency findings and reachability, and verified 912 backend tests (9 skipped) + 87 frontend tests cleanly.
- Full backend, maintained API, frontend, scientific and parity evidence is recorded in the M9 acceptance manifest.

## Later M9 milestones

- M9.12 closure verifies continuity, observation provenance, experimental alert eligibility and the deployed occupancy forecast. The [acceptance report](CROWDNA_M9_12_ACCEPTANCE.md) includes the corrected benchmark and remaining scientific limits.
- M9.13 adds camera-local queue geometry, observed waits, and historical queue evidence. The [acceptance report](CROWDNA_M9_13_QUEUE_ACCEPTANCE.md) records controlled trajectory validation, authenticated browser QA, and the limits of the measurements.
- M9.14 adds a scoped historical evidence inventory, synchronized archive review, investigation annotations, and bounded exports. The [acceptance report](CROWDNA_M9_14_INVESTIGATION_ACCEPTANCE.md) records the retained-artifact browser verification and timing limitations.
- M9.15 adds a separate synthetic simulation workspace with seeded scenarios, playback, parameter sweeps and exports. The [acceptance report](CROWDNA_M9_15_SIMULATION_ACCEPTANCE.md) records the controlled verification and model limitations.
- M9.12–M9.15 consolidated corrections resolve predictive horizon/step divisibility and truncation, enforce `occupancy_basis` continuity breaks and provenance across predictive features and historical investigations/exports, promote `last_value_persistence` as the default forecaster while keeping Holt explicitly experimental, extend global event discovery to retained non-alert queue events with coverage disclosures, and pass all backend (1,129 tests), frontend (37 files / 195 tests), lint, build, and local browser checks. See [the corrections acceptance report](CROWDNA_M9_CORRECTIONS_ACCEPTANCE.md).
- M9.16 adds an administrator-only System Health & Governance workspace (`/admin`), health/worker/camera/database/storage/dependency telemetry APIs (`/api/admin/overview`), role and session lifecycle governance (`/api/admin/accounts`, `/api/admin/accounts/{username}/role`), searchable secret-redacted audit logs (`/api/admin/audit-logs`), safe operational maintenance actions (`/api/admin/actions/{action}`), and fails closed with `403` across APIs and direct routes for non-admin accounts (1,139 backend tests, 38 test files / 202 frontend tests, Ruff/lint/build and Windows browser QA passing). See [the M9.16 acceptance report](CROWDNA_M9_16_ADMIN_ACCEPTANCE.md).
- M9.17 adds an evidence-grounded, strictly read-only AI Assistant workspace (`/assistant`), owner-scoped evidence retrieval (`crowdflow_dna/assistant/`), REST provider abstraction with SSRF guards and dual opt-in (`provider="disabled"` default with honest deterministic fallback), prompt-injection and credential-redaction controls, epistemic separation across measured/estimated/historical/experimental/synthetic/admin evidence, bounded per-user conversations (`/api/assistant/*`), and full verification (`1,145` backend tests, `39` test files / `207` frontend tests, Ruff/lint/build, and Windows browser QA passing). See [the M9.17 acceptance report](CROWDNA_M9_17_AI_ASSISTANT_ACCEPTANCE.md).
