# CrowdDNA M9.9E — Multi-Camera Integration, Performance & Reliability Acceptance Report

**Status:** `M9.9E_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`
**Branch:** `feat/m99e-multicamera-reliability` (from `develop` [`a8b9f87`](https://github.com/Piyushh-Gupta/CrowdDNA/commit/a8b9f872c7d6ade6cbc0402c52f88605af0cbb36), post-M9.9D PR #138)
**Hardware & Model Baseline:** Windows local workstation, `NVIDIA GeForce RTX 5050 Laptop GPU` (`8,150.56 MiB` VRAM), authentic `deployment.pt` (`YOLOv8s`, `imgsz=1600`, `conf=0.12`, `nms_iou=0.65`, `max_det=1000`, `BoT-SORT`, `stride=3`)

---

## 1. Independent Audit & Hardening Fixes Implemented

An independent architecture, security, scientific-integrity, and reliability review inspected all M9.9 subsystems and verified fixes across both production paths and the reproducible benchmark/soak harness:

1. **Crash-Interrupted Session Reconciliation (`crowdflow_dna/live/camera_registry.py`, `crowdflow_dna/api/app.py`):**
   - Added atomic SQLite `CameraRegistryStore.reconcile_interrupted_sessions()` executed inside `BEGIN IMMEDIATE` on FastAPI `live_lifespan` startup. Any orphaned `connecting`, `streaming`, `reconnecting`, `paused`, or `stopping` row with `ended_at IS NULL` transitions deterministically to `failed` with `ended_at = COALESCE(last_observed_at, started_at)`, appends a capped `failed` event, and updates `cameras.last_error`.
   - Gated `w_end` extension in `compute_cross_camera_coverage()` strictly on live in-memory `is_active` state so persisted non-live SQLite rows never inflate temporal monitoring availability.
2. **Concurrent Camera Control & Atomic Start Serialization (`crowdflow_dna/api/routes/cameras.py`, `crowdflow_dna/api/routes/live.py`):**
   - Added re-entrant `_camera_control_lock` around `update_camera` (`PATCH`), `delete_camera` (`DELETE`), and `control_camera` (`POST /{action}`).
   - Added atomic `_ACTIVE_STATES` duplicate-session `409` check inside `start_session_for_camera()` under `live._lock`.
3. **Crash-Truncated Recording Resilience & Shutdown Isolation (`routes/live.py`, `cross_camera_analytics.py`, `live/recording.py`, `live/session.py`, `api/app.py`):**
   - Added `_iter_observations_jsonl()`, UTF-8 `errors="replace"`, and non-dict guards across JSON, PDF, report, chart, cross-camera scanner, and `Recorder.video()` FFmpeg concat preparation so mid-line or partial multi-byte UTF-8 crash tails never break post-crash exports.
   - Separated `stop_live_sessions()` and `stop_offline_jobs()` in independent `try/finally` blocks during FastAPI lifespan shutdown, avoided duplicate `"stopping"` history emission in `LiveSession.stop()`, logged SQLite history errors without credentials, and exposed `active_ws_connections` on `/api/live/diagnostics`.
4. **Harness Strictness & Isolation (`crowdflow_dna/benchmark/multicam_soak.py`):**
   - Moved MediaMTX startup inside `_managed_stack`'s `try/finally`, added automatic sandbox cleanup, required strict end-of-run `"streaming"` + `ws_alive` state checks for `run_soak` `passed = True`, and added a real local pausable TCP relay (`_PausableTcpRelay`) so `stale_timeout_on_stream_drop` induces a genuine live network stall over RTSP TCP without breaking MediaMTX EOF recovery checks.

---

## 2. Single-Stream vs. Experimental Dual-Stream Benchmark Results

Executed via `crowdflow_dna.benchmark.multicam_soak benchmark --duration 35.0 --warmup 10.0 --sample-interval 1.5` against the real FastAPI HTTP + WebSocket + MediaMTX + FFmpeg stack (`data/m99e/m99e_benchmark_results.json`):

### 2.1 Throughput, Latency & Resource Comparison

| Run | Mode / Cap | First Result (s) | Analyzed FPS (Mean) | E2E Latency P50 / P95 (ms) | Sched Wait P95 (ms) | Shared Tree RSS Mean / Max (MiB) | Shared CUDA Alloc / Reserved (MiB) | `nvidia-smi` Mem Mean (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `single_pets2009` (`7 FPS`) | `max=1` | `0.422` | `2.427` | `40.47 / 47.53` | `0.02` | `1,710.76 / 1,734.25` | `84.96 / 364.0` | `771.0` |
| `single_mot20_01` (`25 FPS`) | `max=1` | `0.531` | `8.035` | `41.87 / 50.26` | `0.01` | `1,849.06 / 1,901.97` | `127.57 / 418.0` | `825.0` |
| `single_rtsp_mot01` (`25 FPS`) | `max=1` | `2.781` | `8.210` | `41.09 / 49.31` | `0.01` | `1,751.52 / 1,761.01` | `85.04 / 418.0` | `825.0` |
| **Dual A (`pets2009` + `mot20_01`)** | `max=2` | `0.578` / `0.657` | `2.427` / `8.048` | `43.06 / 73.61` & `40.78 / 56.61` | `36.99` / `12.20` | `1,914.61 / 1,999.02` | `158.01 / 418.0` | `859.0` |
| **Dual B (`rtsp_mot01` + `mot20_01`)** | `max=2` | `2.125` / `0.625` | `8.059` / `7.979` | `45.22 / 75.77` & `55.78 / 75.88` | `23.16` / `33.62` | `1,973.01 / 2,045.93` | `176.42 / 418.0` | `859.0` |
| **Dual C (`rtsp_mot01` + `mot20_05`)** | `max=2` | `2.141` / `0.703` | `8.314` / `8.075` | `69.45 / 95.53` & `63.05 / 70.68` | `48.64` / `0.01` | `1,944.84 / 1,977.55` | `180.57 / 530.0` | `971.0` |

**Comparison vs. M9.9A Baseline (`docs/m9/CROWDNA_M9_9_ARCHITECTURE.md`):**
- Single-stream `mot20_01` analyzed FPS improved slightly/matched (`8.035` vs M9.9A `7.946`) with slightly lower E2E P95 (`50.26 ms` vs `64.8 ms`).
- Dual C (`rtsp_mot01` + `mot20_05` dense) remained well below M9.9A's Dual B E2E P95 tail (`95.53 / 70.68 ms` vs `158.25 / 149.68 ms`) while maintaining `>= 8.07 FPS` analyzed rate per stream and `99.45%–99.84%` temporal availability with `0` WS disconnects across all 6 runs.
- **Disclosed RTSP Startup Note:** Consistent with M9.8E/M9.9A findings, cold/warm FFmpeg RTSP stream probe latency occasionally exceeds `2.0 s` (`single_rtsp_mot01 = 2.781s`, Dual B/C RTSP = `2.125s / 2.141s`), whereas local replay sources consistently return first observations in `0.422s–0.703s`.

---

## 3. Extended Timed Dual-Stream Soak Results (`900.0 s` with Recording Enabled)

Executed via `crowdflow_dna.benchmark.multicam_soak soak --soak-seconds 900.0 --warmup-seconds 120.0 --sample-interval 15.0 --recording` (`data/m99e/m99e_soak_results.json`):
- **Configuration:** Concurrent `rtsp_mot01` + `mot20/mot20_01_sample_60f.mp4`, JPEG + JSONL disk recording enabled (`--recording`), `120.0s` warmup excluded from drift deltas (`50` post-warmup telemetry samples out of `58` total).
- **Sustained Delivery & Latency:**
  - `rtsp_mot01`: `7,351` WS snapshots (`0` disconnects), `22,329` captured / `7,348` analyzed frames (`95` overwritten before analysis, `0` expired), avg analyzed `8.17 FPS`, E2E `P50 = 53.98 ms` / `P95 = 116.52 ms`, `99.98%` availability, `100.0%` recorded-frame freshness, `0` gaps.
  - `mot20_01` replay: `7,384` WS snapshots (`0` disconnects), `21,183` captured / `7,026` analyzed frames (`35` overwritten, `0` expired), avg analyzed `7.81 FPS`, E2E `P50 = 55.02 ms` / `P95 = 100.85 ms`, `99.96%` availability, `100.0%` freshness, `0` gaps (`353` loop boundary reconnects).
- **Memory & VRAM Stability (Post-Warmup `120s` → `900s`):**
  - `tree_rss_mib`: `1,938.25 MiB` first → `1,938.36 MiB` median → `1,942.70 MiB` last (**`+4.45 MiB` delta**, `<0.25%` variance).
  - `process_rss_mib` (harness): `+0.08 MiB`.
  - `vram_allocated_mib`: `212.39 MiB` first → `173.45 MiB` median → `195.39 MiB` last (**`-17.00 MiB` delta**; `cuda_reserved_mib` flat at `418.0 MiB`).
- **Teardown & Resource Release:** `remaining_active_slots = 0`, `leaked_ws_connections = 0`, `orphan_ffmpeg_processes = 0`, **`passed = true`**.
- **Scope Disclosure:** This M9.9E soak verifies `900.0 s` (15 minutes) continuous dual-stream operation *with disk recording active*; it complements (and does not alter) M9.9A's `1,813.0 s` (30-minute) unrecorded pipeline soak.

---

## 4. Failure-Recovery & Concurrency Isolation Matrix

Executed via `crowdflow_dna.benchmark.multicam_soak failure-probes` (`data/m99e/m99e_failure_matrix.json`, **`all_passed = true`**):

| Probe | Outcome | Measured Evidence |
|---|---|---|
| `rtsp_publisher_kill_and_restart` | **PASS** | States `connecting → streaming → reconnecting → streaming`; `reconnect_count = 2`; `recovery_time_s = 2.44 s`. |
| `stale_timeout_on_stream_drop` | **PASS** | Pausable RTSP TCP relay freeze triggered `status = "stale"` (`0.62 s` elapsed) and WS heartbeat `fresh = false`. |
| `dual_camera_failure_isolation` | **PASS** | Killing shared RTSP publisher drove `cam_failing` to `reconnecting` while `cam_healthy` stayed `streaming` (`9 → 34` analyzed frames). |
| `third_camera_admission_conflict_409` | **PASS** | Starting a 3rd camera at `2/2` capacity returned HTTP `409 Conflict` with `active_live_sessions = 2`. |
| `ws_exhaustion_and_clean_release` | **PASS** | Accepted 4 subscribers, rejected 5th, cleanly freed slot upon disconnect and accepted replacement connection. |

---

## 5. Verification Results (Tests, Security & Browser QA)

- **Backend Ruff:** `ruff check crowdflow_dna/ tests/ training/` → **0 errors**.
- **Backend Pytest (authentic `deployment.pt`):** `pytest tests/ -rs -q` → **`1,049 passed, 0 failed, 0 skipped`** in `167.12 s` (includes `tests/test_m99e_reliability_security.py` and `tests/test_m99e_benchmark_smoke.py`).
- **Frontend Production Build, Oxlint & Vitest:**
  - `npm run build`: `192 modules transformed`, built in `475 ms`.
  - `npm run lint`: **0 errors**.
  - `npm test`: **`28 test files / 151 tests passed`** in `8.17 s` (includes `frontend/tests/m99e_accessibility_ui.test.tsx` `4/4`).
- **Real-Browser Theme, Responsive & Accessibility QA (`1440×900` Light/Dark & `390×844` Mobile):**
  - Verified live dual-stream workflow across `/`, `/cameras`, `/wall`, `/logs`, `/analytics?view=cross-camera`, and `/reports` on GPU build (`data/m99e/screenshots/m99e_*.png`).
  - Confirmed zero horizontal overflow at `390×844` (`html`/`body` width `375.2px <= 390px`), `Tab` keyboard reachability across workspace nav and interactive controls with visible focus rings, `Active slots: 2/2` wall cap enforcement across `1×1`/`1×2`/`2×2`, overlay withholding on reconnect, Cross-Camera Re-ID / non-aggregation notices, and `0 / 2` cleanup after stopping cameras.
  - **Disclosed Minor Browser QA Observations:**
    - Non-blocking `data:font/woff2` inline font URI load warning on `/` initial render; expected unauthenticated `401` on `/api/auth/session` before login; benign aborted in-flight fetches on rapid filter switches.
    - Light-mode login account input text renders pale against its light background; minor horizontal label truncation on dense Overview KPI sublabels and `<select>` option text in `/cameras`. None affect authentication, data integrity, or control safety.

---

## 6. Remaining Limitations & Next Boundary
1. Experimental concurrent live capacity remains strictly capped at **2 streams** (`default = 1`); raising capacity beyond `2` requires scheduler/VRAM/CPU profiling on target deployment hardware.
2. RTSP warm first-result latency can reach `2.1–2.8 s` depending on GOP/stream startup cadence.
3. Cross-camera ReID, deduplicated multi-camera occupancy, union spatial coverage, calibrated single-camera physical risk validation against external ground truth, and containerized multi-node deployment are deferred beyond M9.9.
