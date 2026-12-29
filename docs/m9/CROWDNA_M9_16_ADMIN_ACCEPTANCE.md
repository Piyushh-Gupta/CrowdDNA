# CrowdDNA M9.16 — Administration & System Health Acceptance Report

**Branch:** `feature/m9-16-admin-system-health` (from `develop` `09b42ab`)  
**Scope:** Administrator-only operational governance, database/storage/worker/camera/dependency/hardware health monitoring, RBAC user/role management, secret-redacted audit logs, and safe administrative maintenance actions.

## 1. Architecture & Implemented Modules

### Backend
- **`crowdflow_dna/api/security.py`**:
  - Added `redact_sensitive_text()` scrubbing credential-bearing URLs (`scheme://user:pass@host` → `scheme://[redacted]@host`), `token=` / `password=` pairs, and `Bearer` secrets.
  - Extended `SecurityStore` with `list_accounts()` (omitting `salt` and `password_hash`), `update_user_role()` (atomic self-demotion and last-admin protection returning `409`, automatic active session revocation when roles change, and audit logging), `prune_expired_sessions()`, parameterized `list_audit_logs()`, `database_health()` (`SELECT 1`, `PRAGMA quick_check(1)`, latency, sanitized error messages, file size, and schema versions), and `wal_checkpoint()`.
- **`crowdflow_dna/api/admin_health.py`**:
  - Reuses existing `storage_status()`, `retention_inventory()`, `get_job_manager()`, live `_sessions`, `inference_admission`, `inference_scheduler`, `probe_runtime_resources()`, `build_camera_view()`, `available_sources()`, `SimulationService`, and `system.py` probes without eager ML weight loading.
  - Aggregates `overall_status` (`healthy | degraded | critical`) and `degraded_reasons`, reporting `None` / `"unavailable"` cleanly whenever `psutil`, CUDA/NVML GPU utilization, disk telemetry, checkpoints, or simulation workers are unavailable.
- **`crowdflow_dna/api/routes/admin.py` & `crowdflow_dna/api/routes/security.py`**:
  - Registered `admin_router` (`GET /api/admin/overview`, `GET /api/admin/accounts`, `PATCH /api/admin/accounts/{username}/role`, `GET /api/admin/audit-logs`, `POST /api/admin/actions/{action}` for strictly allowlisted `prune_expired_sessions`, `cancel_offline_job`, `stop_camera_session`, `db_checkpoint`) enforcing both `AccessBoundary` middleware (`401`/`403` + CSRF) and explicit local + admin handler guards.
  - Added defense-in-depth `_require_local` and `_require_admin` guards to legacy `/api/admin/*` handlers in `crowdflow_dna/api/routes/security.py`.

### Frontend
- **`frontend/src/features/admin/` (`types.ts`, `api.ts`, `admin.css`, `AdminWorkspace.tsx`)**:
  - Dedicated responsive `/admin` workspace integrated into `routing/lazy.tsx`, `routing/index.tsx`, `Product.tsx` (admin-only sidebar entry), and `settings/pages/index.tsx` quick link.
  - Fail-closed `403 Forbidden` screen for non-admin accounts (`operator` / `viewer`) with zero privileged `/api/admin/*` requests issued.
  - Accessible tabbed views (`Overview & Health`, `Cameras & Workers`, `Users & Roles`, `Audit Logs & Errors`) with roving tab keyboard navigation, shared host/process hardware scope disclosures, `Unavailable` rendering for missing probes, live `POST /api/admin/accounts` (`201 Created`) + role management, filterable/paginated audit logs, actionable error hints, and Light/Dark theme compatibility.
  - Updated `frontend/src/api/interceptors.ts` to handle empty `201`/`202`/`204`/`205` HTTP responses cleanly without `SyntaxError`.

## 2. Verification & Measured Results

- **Backend Ruff (`ruff check crowdflow_dna/ tests/ training/`):** Passed (`0` errors).
- **Backend Pytest (`pytest tests/ -rs -q` with `CROWDDNA_MODEL_PATH=.../deployment.pt`):** **`1,139 passed`** (`0` failed, `0` skipped in `240.89s`), including `test_m916_admin_health.py` (10 tests covering RBAC, CSRF, loopback policy, secret redaction, role/last-admin guards, honest degraded telemetry, worker/camera status, and allowlisted admin actions).
- **Frontend Lint (`npm run lint`):** `0` errors (`14` pre-existing `only-export-components` warnings in unrelated files).
- **Frontend Build (`npm run build`):** `tsc -b && vite build` passed (`381ms`).
- **Frontend Vitest (`npm test -- --run`):** **`38` test files passed, `202` tests passed** (including `src/features/admin/admin.test.tsx`, 7 tests).
- **Authenticated Windows Browser QA (`http://127.0.0.1:8012`, isolated seeded DB):**
  - Verified `qa-admin` Overview & Health telemetry (`quick_check: ok`, NVIDIA GeForce RTX 5050 Laptop GPU, `Unavailable` GPU utilization, shared host/process scope notice), `Cameras & Workers` (`QA East Lobby` showing scrubbed `rtsp://[redacted]@10.0.0.8:554/live`), `Users & Roles` live `201` creation (`qa-analyst`) + `200` role upgrade (`operator`), `Audit Logs & Errors` scrubbed `login_denied` target + Dark/Light themes, and `qa-operator` sidebar hiding + direct `/admin` `403 Forbidden` isolation.
  - Visual evidence stored locally under git-ignored `data/m916_admin/screenshots/`.

## 3. Limitations & Security Notes

- **GPU utilization percentage:** Standard PyTorch/CUDA runtime probes report allocated/reserved VRAM (`process_vram_allocated_mib`, `process_vram_reserved_mib`), while host `gpu_utilization_pct` remains `Unavailable` unless an external telemetry provider populates it (`None`, never fabricated).
- **Process scope:** CPU utilization reflects host/shared runtime measurement and RAM/VRAM reflect the local Python process and host memory; they are explicitly labelled `shared_process_and_system`.
- **Safe action scope:** Destructive filesystem deletions (such as bulk pruning jobs/recordings) remain excluded from automated admin actions; `retention_candidates` is surfaced read-only for operator/admin review.
