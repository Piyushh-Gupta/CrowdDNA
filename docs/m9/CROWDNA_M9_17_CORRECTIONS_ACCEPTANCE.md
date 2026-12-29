# CrowdDNA M9.17 — Security, Grounding & Provider Corrections Acceptance Report

**Branch:** `fix/m917-security-grounding-closure` (from verified `develop` `091b9de`)  
**Scope:** Closure of M9.16–M9.17 independent audit findings across conversation authorization, LLM provider privacy & SSRF hardening, administrative/operational telemetry schema alignment, numeric & semantic claim grounding, and real LLM adapter contract verification.

## 1. Corrections Implemented

### A. Authorization & Conversation Security (`crowdflow_dna/assistant/service.py`, `crowdflow_dna/api/routes/assistant.py`, `crowdflow_dna/assistant/__init__.py`)
- **Live session & RBAC revalidation (`_revalidate_identity`):** Every context lookup, conversation retrieval (`GET /api/assistant/conversations/{id}`), export (`GET /api/assistant/conversations/{id}/export`), continuation (`POST /api/assistant/query`), deletion (`DELETE /api/assistant/conversations/{id}`), and post-synthesis persistence verifies active session token validity (`401` on revoked/expired sessions or missing accounts) and live SQLite `users.role` (`403` when an account downgrades concurrently during an in-flight privileged request).
- **Turn reauthorization & redaction (`_reauthorize_turns`, `_redact_turn`):** Stored turns containing `system_health` content for downgraded non-admin accounts, or referencing artifacts (`job_id`, `session_id`, `camera_id`, `scenario_id`, citations) whose ownership was transferred or revoked, are automatically redacted (`evidence_status="access_denied"`, citations cleared) and excluded from `history_turns` passed to prompts. Continuing against newly unauthorized explicit artifact IDs fails closed (`404`).
- **Atomic `ConversationStore` locking & lazy exports:** `get_for_owner` and `append_turn` enforce cross-user checks inside `self._lock`; [__init__.py](../../crowdflow_dna/assistant/__init__.py) uses PEP 562 lazy attribute imports so importing `crowdflow_dna.assistant` before `crowdflow_dna.api.app` never triggers circular imports.

### B. Provider Security, Privacy & Real Adapter Audit (`crowdflow_dna/assistant/provider.py`, `crowdflow_dna/assistant/schemas.py`, `docs/operations/CROWDNA_M9_OPERATIONS_GUIDE.md`)
- **Accurate `delivery_status` & `external_data_shared`:** Added `DeliveryStatus` (`"not_attempted" | "transmission_attempted" | "transmission_confirmed" | "unknown_delivery"`) to `AssistantProviderUsed`.
  - Pre-dispatch skips and SSRF/DNS/config/semaphore rejections return `delivery_status="not_attempted"`, `external_data_shared=False`.
  - Rejected remote responses (HTTP >= 400, 3xx redirects, >256 KiB payload, malformed JSON, or grounding rejection) return `delivery_status="transmission_attempted"`, `external_data_shared=True` with fallback warnings disclosing data was transmitted.
  - Timeouts and post-dispatch transport/protocol errors return `delivery_status="unknown_delivery"`, `external_data_shared=True`.
  - Clean grounded responses return `delivery_status="transmission_confirmed"` (`external_data_shared=False` only for loopback Ollama).
- **SSRF, DNS rebinding, proxy & redirect hardening:** Blocks IPv4-mapped IPv6 (`::ffff:127.0.0.1`, `::ffff:169.254.169.254`, `::ffff:10.0.0.1`, `::ffff:100.64.0.1`), CGNAT (`100.64.0.0/10`), ULA (`fc00::/7`), site-local (`fec0::/10`), loopback on cloud providers, and DNS failures/empty results fail-closed. Re-resolves DNS immediately before dispatch, pins validated IP with explicit `Host` + HTTPS `sni_hostname`, sets `trust_env=False` and `follow_redirects=False`, bounds concurrency (`_PROVIDER_SEMAPHORE = BoundedSemaphore(4)`), and suppresses `httpx`/`httpcore` `INFO` logs + scrubs credentials/endpoints from warnings, errors, and disclosures.
- **All four adapter contracts audited (`openai_compatible`, `ollama`, `anthropic`, `gemini`):** Verified auth headers, request schemas, and multi-part text extraction (safely skipping `"thinking"` blocks in Anthropic/Gemini responses); documented setup in [CROWDNA_M9_OPERATIONS_GUIDE.md](../operations/CROWDNA_M9_OPERATIONS_GUIDE.md).

### C. Telemetry Schema Accuracy, Semantic Grounding & UI Disclosure (`crowdflow_dna/assistant/retrieval.py`, `frontend/src/features/assistant/`)
- **Telemetry alignment (`retrieval.py`):** Aligned `_collect_admin_health_evidence` with [admin_health.py](../../crowdflow_dna/api/admin_health.py) (`offline_jobs.processing`, `offline_jobs.pending`, `database.status`, `latency_ms`) and updated job/live/queue/predictive/simulation collectors (`SimulationSummary` fields) so missing/`None`/`NaN` values render as `"unavailable"` instead of `"None%"` or fabricated defaults.
- **Authoritative numeric & semantic grounding (`validate_provider_claims`):** Excludes numbers from user questions, `PRIOR_TURN`, and `<UNTRUSTED_RECORD_TEXT>` fields from `allowed_numbers`; detects unit-attached and decimal numbers via `(?<!\d)(?:\d+\.\d+|\d+)(?!\d)` cleanly (blocking `"999ms"`/`"12.999s"`/`"cam_999.mp4"` while accepting valid spans like `"1.25s–4.50s"`); enforces calibration unit gates (`ped/m^2`, `m/s`), non-fabricated incident/forecast rules, synthetic-vs-operational isolation, and metric-value pairing (handling `metric mean=X, peak=Y` and parenthetical labels).
- **Frontend delivery disclosure ([AssistantWorkspace.tsx](../../frontend/src/features/assistant/AssistantWorkspace.tsx)):** Renders `Not attempted`, `Transmission attempted`, `Transmission confirmed`, `Unknown delivery`, and loopback Ollama equivalents without implying external failures remained local.

## 2. Verification & Measured Results

- **Backend Ruff (`ruff check crowdflow_dna/ tests/ training/`):** Passed (`0` errors).
- **Backend Pytest (`pytest tests/ -rs -q` with `CROWDDNA_MODEL_PATH=.../deployment.pt`):** **`1,201 passed`** (`0` failed, `0` skipped in `325.64s`), including `test_m917_ai_assistant.py` (6 passed), `test_m917_conv_auth.py` (6 passed), `test_m917_provider_security.py` (46 passed, also verified cleanly under `--log-level=INFO`), and `test_m917_grounding_telemetry.py` (4 passed).
- **Frontend Lint (`npm run lint`):** `0` errors (`14` pre-existing `only-export-components` warnings in unrelated files).
- **Frontend Build (`npm run build`):** `tsc -b && vite build` passed.
- **Frontend Vitest (`npm test -- --run`):** **`39` test files passed, `208` tests passed** (including `src/features/assistant/assistant.test.tsx`, 6 tests).
- **Authenticated Windows Browser QA (`http://127.0.0.1:8012`, 3 roles):**
  - `qa-admin`: verified `System health` `/admin` citation, accurate `Database: status=healthy, quick_check=ok`, `processing=0, pending=0`, zero `"None%"`/`"running=None"` strings, and `Not attempted` / `Local only` disclosure.
  - `qa-operator`: verified owner-scoped context, distinct `Measured` & `Estimated` badges, and `Access denied` (`0` citations) on admin-health query.
  - `qa-viewer`: verified `0` leaked artifacts (`Insufficient evidence` read-only response), `Access denied` on admin telemetry, Dark/Light themes, and `0` uncaught JS page errors ([final_step_20.png](file:///C:/Users/piyus/.gemini/antigravity/brain/45008761-7bb5-4014-a100-e275a67f0e23/browser_evidence/9b057517-5d2b-497c-b49a-73313962f0fd/final_step_20.png)).

## 3. Real LLM Verification Status & Remaining Limitations

- **Real external/local LLM verification — Blocked:** Local Ollama is not installed on this workstation (`ollama.exe` absent; `127.0.0.1:11434` unreachable) and no user-authorized live `CROWDDNA_ASSISTANT_*` external provider is configured. All four adapters and SSRF/privacy paths were verified offline against strict `httpx.MockTransport` and DNS-resolver contracts without transmitting CrowdDNA operational evidence externally.
- **Heuristic NLP boundary:** Semantic incident/forecast/metric-pairing rules reduce hallucination and cross-metric swaps cleanly but remain regex/clause-based heuristics over structured `answer_summary` strings; complex non-numeric qualitative fabrications without numeric/metric markers rely on prompt scoping plus citation inspection.
- **Conservative fallback posture:** Default runtime continues to use deterministic grounded synthesis unless an authorized local Ollama or explicitly opted-in remote HTTPS provider is configured.
