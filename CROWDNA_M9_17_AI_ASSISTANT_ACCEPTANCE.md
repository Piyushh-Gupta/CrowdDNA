# CrowdDNA M9.17 — Evidence-Grounded AI Assistant Acceptance Report

**Branch:** `feature/m9-17-ai-assistant` (from verified `develop` `22454d9`)  
**Scope:** Strictly read-only, RBAC- and owner-scoped, evidence-grounded CrowdDNA assistant with epistemic provenance separation, prompt-injection defense, bounded conversation state, and opt-in REST LLM synthesis abstraction.

## 1. Architecture & Implemented Modules

### Backend (`crowdflow_dna/assistant/`, `crowdflow_dna/api/`)
- **`crowdflow_dna/assistant/schemas.py`**: Strict `extra="forbid"` Pydantic v2 DTOs for context discovery (`AssistantContextResponse`), queries (`AssistantQueryRequest`, `AssistantQueryResponse`), structured sections/citations (`AssistantSection`, `AssistantCitation`), epistemic labels (`measured`, `estimated`, `historical`, `experimental`, `synthetic`, `system_health`, `limitation`), and bounded conversations (`AssistantConversationResponse`).
- **`crowdflow_dna/assistant/retrieval.py`**:
  - Owner- and RBAC-scoped evidence retrieval reusing `JobManager`, `security_store()`, `investigation_archive`, live session snapshots/JSONL observations, queue wait reports, alert incidents, predictive modules (`forecast_short_horizon`, `detect_temporal_anomalies`), `SimulationStore`, and administrator system health probes (`collect_admin_overview`).
  - Explicitly separates `measured` operational detections/tracks from `estimated` density-map outputs, `historical` investigation archives, `experimental` forecasts/anomalies (preserving `INSUFFICIENT_DATA` gates and M11 pending disclaimers), `synthetic` simulation scenarios, and admin-only `system_health` telemetry (`access_denied` for `operator`/`viewer` roles).
  - Prompt-injection & exfiltration controls: `sanitize_untrusted_text()`, `<UNTRUSTED_RECORD_TEXT>` delimiters, credential/URL redaction (`redact_sensitive_text`), and `detect_privileged_or_injection_attempt()` blocking instruction overrides, credential dumps, role escalations, and mutating commands cleanly.
- **`crowdflow_dna/assistant/provider.py`**:
  - Configurable provider abstraction (`disabled`, `openai_compatible`, `ollama`, `anthropic`, `gemini`) via `httpx` with SSRF URL policy (`validate_provider_url()` blocking private/link-local/metadata IPs, embedded credentials, non-HTTPS remote URLs, and non-local plain HTTP), dual opt-in gating (`CROWDDNA_ASSISTANT_ALLOW_EXTERNAL=1` + per-request `allow_external_provider=true` for cloud providers; loopback-only for `ollama`), numeric grounding check against extracted evidence numbers (`extract_numeric_tokens()`), and deterministic fallback (`provider_error`) on timeouts/errors/hallucinations.
  - Defaults to `provider="disabled"` (`grounded_deterministic`) when unconfigured and discloses transparently that no live external LLM is active.
- **`crowdflow_dna/assistant/service.py` & `crowdflow_dna/api/routes/assistant.py` & `crowdflow_dna/api/access.py`**:
  - Thread-safe bounded `ConversationStore` (`MAX_CONVERSATIONS_PER_USER = 16`, `MAX_TURNS_PER_CONVERSATION = 20`) partitioned strictly by username.
  - Endpoints `GET /api/assistant/context`, `POST /api/assistant/query` (`RateWindow` 20/60s/user), `GET /api/assistant/conversations/{conversation_id}`, and `DELETE /api/assistant/conversations/{conversation_id}`.
  - Updated `AccessBoundary` (`crowdflow_dna/api/access.py`) to permit authenticated read-only `viewer` access to `/api/assistant/*` (with full CSRF, loopback, and payload controls) while continuing to block non-assistant mutations (`403`) for viewers.

### Frontend (`frontend/src/features/assistant/`, `frontend/src/routing/`, `frontend/src/features/product/`)
- **`types.ts`, `api.ts`, `assistant.css`, `AssistantWorkspace.tsx`**:
  - Dedicated responsive `/assistant` workspace integrated into `routing/lazy.tsx`, `routing/index.tsx`, and `Product.tsx` (`AI Assistant` navigation entry).
  - Provider status & honesty banner, owner-scoped context selectors (separating `Synthetic scenario` cleanly from operational artifacts), suggested question chips, optional `allow_external_provider` toggle disabled/hidden unless configured and allowed, epistemic-badged sections, internal-only citation deep-links (blocking unsafe external/protocol paths), cancellation (`AbortController`), conversation reset, and Light/Dark theme support.

## 2. Verification & Measured Results

- **Backend Ruff (`ruff check crowdflow_dna/ tests/ training/`):** Passed (`0` errors).
- **Backend Pytest (`pytest tests/ -rs -q` with `CROWDDNA_MODEL_PATH=.../deployment.pt`):** **`1,145 passed`** (`0` failed, `0` skipped in `310.43s`), including `tests/test_m917_ai_assistant.py` (`6` comprehensive tests covering `401`/`403`/`429` boundaries, viewer read-only scope vs mutation denial, cross-user `404` isolation, admin-only health RBAC, epistemic separation & `INSUFFICIENT_DATA`, prompt-injection/secret protection, SSRF URL rejection, `httpx.MockTransport` opt-in & hallucination/error fallbacks, and bounded LRU eviction/reset).
- **Frontend Lint (`npm run lint`):** `0` errors (`14` pre-existing `only-export-components` warnings in unrelated files).
- **Frontend Build (`npm run build`):** `tsc -b && vite build` passed.
- **Frontend Vitest (`npm test -- --run`):** **`39` test files passed, `207` tests passed** (including `src/features/assistant/assistant.test.tsx`, `5` tests).
- **Authenticated Windows Browser QA (`http://127.0.0.1:8012`, isolated seeded DB, `CROWDDNA_ASSISTANT_PROVIDER=disabled`):**
  - Signed in as `qa-operator`, opened `/assistant`, confirmed honest `Grounded local synthesis` disclosure and owner-scoped context selectors (`concourse_gate_north.mp4`, `North Gate Atrium`, session recording, `Hall Evacuation What-If` visible; `qa-other`'s artifacts excluded).
  - Verified retained offline job query rendered `Grounded`, separate `Measured` (`active_tracks`, `pedestrian_count`) and `Estimated` (`density_assisted_count`, `density_map_count`) sections, uncalibrated `IMAGE_PROXY` limitations, and clickable `/analytics?job_id=...` citation navigation without error.
  - Verified synthetic scenario query rendered `Synthetic` badge + non-operational isolation notice + `/simulation` citation, non-admin admin-health query returned `Access denied` with `0` citations, `Reset conversation` restored empty state, and Dark theme + `1080x750` responsive layout rendered cleanly with `0` uncaught JS page errors.

## 3. Limitations & Disclosures

- **Default deterministic synthesis (no bundled live LLM):** Without explicit configuration (`CROWDDNA_ASSISTANT_PROVIDER`, model/credentials, and opt-in flags where applicable), responses use deterministic grounded template synthesis and must not be represented as live generative LLM reasoning.
- **Numeric grounding conservative constraint:** When an opt-in external LLM rewrites numbers into forms not verbatim present in retrieved `prompt_facts`, the grounding guardrail rejects the external text and falls back deterministically (`provider_error`) rather than risking hallucinated metrics.
- **Scientific & M11 gates preserved:** Experimental crowd indicators, forecasts (`M11` human validation pending), and uncalibrated `IMAGE_PROXY` outputs remain explicitly labelled; synthetic PySocialForce runs never constitute operational occupancy evidence.
