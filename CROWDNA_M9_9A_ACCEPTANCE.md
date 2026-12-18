# CrowdDNA M9.9A — Multi-Camera Foundation Acceptance Report

## 1. Executive Summary
- **Branch & Baseline:** `feat/m99a-multicamera-foundation` branched from verified `develop` `985a079` (post-PR #134 M9.8F integration).
- **Acceptance Status:** **`M9.9A_ACCEPTED_WITH_DISCLOSED_LIMITATIONS`** — Single-stream default preserved (`CROWDDNA_MAX_LIVE_SESSIONS=1`, bounded experimental ceiling `2`); fail-closed historical overlay/gate pairing (`observedGateRev == null` never wildcarded, `gate_unconfigured=true` JSON/CSV separation, stale report clearing); cancellation-aware `FairInferenceScheduler` and `LiveSession` stop/pause/reconnect/stale turn rechecks; explicit `"shared_process_and_system"` host/process telemetry scope; isolated tracker identities; synchronous dual-thread parity (`0.0 MAE`); repeated dual-stream RTX 5050 benchmarks + live cancellation checks ([m99a_closure_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/m99a/m99a_closure_results.json)); and baseline 30-minute dual-stream dense+dense soak (`1,813.0 s`, `28,911` observations, `-4.05 MiB` RSS drift, `0` crashes in [m99a_benchmark_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/m99a/m99a_benchmark_results.json)). Dual-stream RTSP warm startup (`2.460–3.481 s > 2.0 s`) and `Queue(maxsize=1)` dense overwrite parity (`1.7857` MAE) remain disclosed without relaxing thresholds.

---

## 2. Pre-Registered Acceptance Gates vs Measured Outcomes

Raw reproducible evidence: [data/m99a/bench_m99a.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/m99a/bench_m99a.py) and [data/m99a/m99a_benchmark_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/m99a/m99a_benchmark_results.json) (retained locally under git-ignored `data/m99a/`).

| Pre-Registered Gate | Threshold | Measured Result | Verdict |
|---|---:|---:|---|
| **Synchronous 2-thread numerical parity (`sparse` + `dense`)** | `0.0` MAE (`100%` ID/count match) | Sparse (`12/12` strided frames) `exact match = True`; Dense (`20/20` strided frames) `exact match = True` (`1`-based isolated IDs) | **PASS** |
| **Live queued `Capture` parity (`sparse` + `dense`)** | `0.0` MAE | Sparse (`12/12`): **`0.0` MAE** (`min track_id = 1`); Dense unpaced `2.4 s` (`14/20` common frames): `raw MAE = 0.0`, **`estimated_count MAE = 1.7857`** (`5` frames dropped in `Queue(maxsize=1)` changing tracker gap) | **PASS (Sparse) / PARTIAL (Queued Dense Drops)** |
| **Replay warm first-result latency** | `<= 2.0 s` | Single: Sparse `0.452 s`, MOT01 `0.550 s`, MOT05 `0.568 s`; Dual: Sparse `0.743 s`, MOT01 `0.951 s`, MOT05 `0.812 s`, Soak MOT05 `0.805 s` | **PASS** |
| **RTSP warm first-result latency** | `<= 2.0 s` | Single RTSP: **`1.177 s`**; Dual RTSP+MOT05: **`3.481 s`**; Dual 30m Soak RTSP: **`3.349 s`** (TCP single-IDR GOP wait + concurrent startup) | **PASS (Single) / FAIL (Dual RTSP)** |
| **25 FPS per-stream analyzed FPS & fairness ratio** | `>= 6.0 FPS`, ratio `>= 0.80` | Dual RTSP+MOT05: `8.160` vs `7.690` (`ratio = 0.942`); Dual 30m Soak: `8.153` vs `8.161` (`ratio = 0.999`). Note: `7 FPS` PETS2009 achieves `2.432 FPS` (`100%` of `7/3` strided cadence, `0` drops) | **PASS** |
| **Observation E2E latency P95** | `< 500 ms` | Single (`55.4`, `64.77`, `86.31`, `59.7 ms`); Dual Sparse+Dense (`84.25`, `75.72 ms`); Dual RTSP+MOT05 (`158.25`, `149.68 ms`); 30m Soak (`182.63`, `176.46 ms`) | **PASS** |
| **30-min dual-stream dense+dense soak** | `>= 1,800 s`, RSS drift `<= +250 MiB`, VRAM drift `<= +50 MiB`, `0` crashes | **`1,813.0 s`** sampled (`121` checkpoints), **`28,911`** observations (`14,576` RTSP + `14,335` MOT05), `0` WS/session failures, **`-4.05 MiB`** tree RSS drift, **`+44.04 MiB`** CUDA alloc drift (`0 MiB` reserved drift at `530.0 MiB`), clean teardown (`post_stop_active = 0`) | **PASS** |
| **Fail-closed historical geometry/gate fallback & pre-gate windows** | Withhold missing/unconfigured revisions & clear stale UI | Verified in `tests/m99a_historical_fail_closed.test.tsx` (`2/2`) & `test_historical_pre_gate_unconfigured_window_distinction_and_csv_parity`: `observedGateRev == null` never wildcards to later gates, missing geometry withholds gates, `gate_unconfigured=true` isolates pre-gate frames across JSON/CSV, stale reports clear on failed switches | **PASS** |
| **Scheduler & worker cancellation / resource cleanup** | Cancel waits cleanly on stop/pause/reconnect without starving survivors | Verified in `test_scheduler_cancellation_removes_waiter_without_starving_survivors`, `test_real_live_session_lifecycle_cancels_during_scheduler_wait_and_skips_stale_frames`, and GPU live check (`cancelled_waits = 1`, Stream B `3 -> 16` frames while Stream A paused, `post_stop_active = 0`) | **PASS** |

**Post-Closure Repeated Dual-Stream GPU Verification (`m99a_closure_results.json`, RTX 5050 after cancellation-aware scheduler/session edits):**
- **Dual Sparse + Dense (`35 s`):** Sparse PETS2009 `0.875 s` first result, `2.407 FPS` (`85` obs, `0` drops, `75.93 ms` E2E P95); Dense MOT20-01 `1.062 s` first result, `7.998 FPS` (`277` obs, `1` drop, `73.59 ms` E2E P95).
- **Dual RTSP + Dense MOT20-05 (`35 s`):** RTSP MOT20-01 `2.460 s` first result (`> 2.0 s` retained failure), `8.315 FPS` (`269` obs, `8` drops, `137.19 ms` E2E P95, `60.62 ms` sched wait P95); Dense MOT20-05 `0.762 s` first result, `8.027 FPS` (`279` obs, `1` drop, `123.95 ms` E2E P95, `36.21 ms` sched wait P95).
- **Live Concurrent Pause/Resume/Reconnect/Stop & Resource Scope Check:** `resources.scope = "shared_process_and_system"`, `Stream A` paused cleanly (`Stream B` advanced `3 -> 16` frames), `scheduler.cancelled_waits = 1`, `post_stop_active_live_sessions = 0`, `scheduler.active = 0`, `scheduler.queue_depth = 0`.
*(Note: The 30-min soak below was executed on the `42f96c3` baseline with identical perception/inference loops and retained without repeating another 30-minute run.)*

---

## 3. Detailed Benchmark Comparison (Single-Stream vs Dual-Stream & 30-Min Soak)

All runs used `NVIDIA GeForce RTX 5050 Laptop GPU`, `YOLOv8s + BoT-SORT`, `stride = 3`, `discrete_tracking`, real retained clips (`pets09_s2l1_real_sample.mp4`, `mot20_01_sample_60f.mp4`, `mot20_05_native_sample.mp4`, and MediaMTX TCP RTSP loopback `mot20_01_sample_60f.mp4`).

| Run / Stream | Warm First (s) | Analyzed FPS (Receipt FPS) | Captured / Analyzed / Dropped | E2E P50 / P95 (ms) | Infer P50 / P95 (ms) | Sched Wait P50 / P95 (ms) | Tree RSS (MiB) | CUDA Alloc / SMI GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Single: Sparse PETS2009 (`7 FPS`)** | `0.452` | `2.414` (`7.0`) | `246 / 85 / 0` | `45.5 / 55.4` | `41.0 / 48.5` | `0.01 / 0.01` | `1,685.4` | `118.8 / 801` |
| **Single: Dense MOT20-01 (`25 FPS`)** | `0.550` | `7.946` (`24.99`) | `839 / 279 / 1` | `46.7 / 64.8` | `39.3 / 50.7` | `0.00 / 0.01` | `1,673.2` | `206.6 / 876` |
| **Single: Dense MOT20-05 (`25 FPS`)** | `0.568` | `8.056` (`24.75`) | `839 / 279 / 1` | `60.5 / 86.3` | `53.5 / 73.7` | `0.00 / 0.01` | `1,823.6` | `77.2 / 850` |
| **Single: RTSP MOT20-01 (`25 FPS`)** | `1.177` | `8.177` (`25.00`) | `856 / 281 / 5` | `43.9 / 59.7` | `37.0 / 45.4` | `0.00 / 0.01` | `1,709.9` | `121.9 / 896` |
| **Dual A · Stream 0 (Sparse PETS2009)** | `0.743` | `2.432` (`7.0`) | `246 / 85 / 0` | `49.7 / 84.3` | `40.6 / 51.0` | `0.01 / 29.5` | `1,812.8` | `151.6 / 879` |
| **Dual A · Stream 1 (Dense MOT20-01)** | `0.951` | `7.942` (`24.99`) | `830 / 275 / 2` | `46.1 / 75.7` | `38.2 / 52.2` | `0.00 / 21.2` | (shared) | (shared) |
| **Dual B · Stream 0 (RTSP MOT20-01)** | `3.481` | `8.160` (`25.14`) | `809 / 255 / 15` | `86.2 / 158.3` | `41.4 / 58.8` | `37.6 / 69.4` | `1,961.8` | `153.5 / 880` |
| **Dual B · Stream 1 (Dense MOT20-05)** | `0.812` | `7.690` (`24.85`) | `836 / 277 / 2` | `75.1 / 149.7` | `61.4 / 86.8` | `0.01 / 40.1` | (shared) | (shared) |
| **30m Soak · Stream 0 (RTSP MOT20-01)** | `3.349` | `8.153` (`25.00`) | `45,302 / 14,576 / 525` | `81.1 / 182.6` | `42.1 / 57.2` | `28.1 / 72.7` | `1,961.5` | `196.3 / 873` |
| **30m Soak · Stream 1 (Dense MOT20-05)** | `0.805` | `8.161` (`25.00`) | `43,322 / 14,335 / 106` | `82.1 / 176.5` | `62.2 / 88.4` | `8.74 / 43.2` | (shared) | (shared) |

- **Live Stop & Failure Isolation:** Stopping Stream B (`MOT20-01`) mid-stream left Stream A (`PETS2009`) uninterrupted (`state = "streaming"`, analyzed frames advanced `2 -> 5` cleanly). In API regression tests, failing Stream B mid-stream released its slot while keeping Stream A streaming.

---

## 4. Automated Test & Static Check Results

| Suite | Command | Outcome |
|---|---|---|
| **Backend Lint (Ruff)** | `..\CrowdDNA\.venv\Scripts\python.exe -m ruff check crowdflow_dna/ tests/ training/` | **0 errors** (Exit `0`) |
| **Backend Complete Suite (`deployment.pt` active)** | `..\CrowdDNA\.venv\Scripts\python.exe -m pytest tests/ -rs -q` | **`1,023 passed, 0 failed, 0 skipped`** (`130.37 s`), including `tests/test_m99a_multicamera_foundation.py` (`10` test functions / `14` combined with `tests/test_m98f_final_integration.py` `4/4`), `tests/test_phase9_integration.py` (`10/10`), `tests/test_m98e_live_spatial.py` (`9/9`), `tests/test_m8_live_monitoring.py`, `tests/test_m9_security.py` (`15/15`) |
| **Frontend Build** | `npm run build` (`tsc -b && vite build`) | **Exit `0`** (`450 ms`; `SpatialRenderer` `256.15 kB` JS + `0.88 kB` CSS gzip) |
| **Frontend Tests (Vitest)** | `npm test -- --run` | **`24` files passed, `128` tests passed** (including `tests/m99a_historical_fail_closed.test.tsx` `3/3`) |
| **Frontend Lint (Oxlint)** | `npm run lint` | **`0` errors** (`14` pre-existing warnings) |

---

## 5. Known Limitations & Remaining Multi-Camera Gaps
1. **Experimental Capacity Bound (`<= 2`):** Concurrent live capacity is strictly capped at `2` streams via opt-in `CROWDDNA_MAX_LIVE_SESSIONS=2` (default `1`). Higher camera counts exceed single-GPU RTX 5050 capacity (`~62 ms + ~42 ms` per strided dual-frame pair) without frame-rate reductions or multi-GPU batching.
2. **Dual-Stream RTSP Warm Startup (`2.460–3.481 s > 2.0 s`):** Single-IDR GOP waits over TCP RTSP combined with concurrent pipeline initialization keep dual-stream RTSP startup above the `2.0 s` warm target.
3. **Real-Time Drop Sensitivity:** Under two simultaneous 25 FPS streams with `Queue(maxsize=1)` backpressure, minor frame overwrites (`0.24%–1.16%` during the 30-min soak) occur transiently during startup/GC bursts, affecting short unlooped tracker-gap counts (`estimated_count MAE = 1.7857` on 2.4 s unpaced MOT20-01 while raw detections match `0.0` MAE).
4. **Shared Resource Scope & Unsupported Hardware Telemetry:** `cpu_pct`/`system_cpu_pct`, `rss_mib`/`process_rss_mib`, and `vram_mib`/`vram_reserved_mib` reflect shared process/system host metrics (`scope = "shared_process_and_system"`), not per-camera allocations. `gpu_utilization_pct` reports `None` inside the in-process API because `nvidia-ml-py` is not installed in the runtime venv; external `nvidia-smi` confirmed `36.7%` avg GPU utilization during the 30-min soak.
5. **Deferred Capabilities:** Cross-camera ReID, globally deduplicated occupancy counts, multi-camera workspace UI (`M9.9B`), physical webcam validation (closed hardware shutter), and M6 independent human behavioral validation remain deferred.
