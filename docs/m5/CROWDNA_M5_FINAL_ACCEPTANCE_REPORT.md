# CrowdDNA M5 — Final Acceptance & Milestone Closure Report

**Branch:** `feat/m4-real-world-validation`  
**Milestone:** M5 (Detection, Tracking, Scientific Integrity, Stabilization & Closure)  
**Hardware / Runtime Verification:** Windows 11, Python `3.11.0`, PyTorch `2.11.0+cu128`, `NVIDIA GeForce RTX 5050 Laptop GPU` (`sm_120`), Node `v20.19.6`, FFmpeg `9.0.2`.

---

## 1. Frozen M5 Production Configuration

Locked across [`crowdflow_dna/config.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/config.py), [`crowdflow_dna/tracking/tracker.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/tracking/tracker.py), [`crowdflow_dna/pipeline.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/pipeline.py), and [`crowdflow_dna/benchmark/runner.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/runner.py):
- **Detector:** `yolov8s.pt` (repo-root resolved with explicit `yolov8n.pt` fallback + accurate `metadata["detector_model"]` provenance), `DETECTOR_IMGSZ = 1600` (`DETECTOR_CPU_IMGSZ = 1280`), `CONFIDENCE_THRESHOLD = 0.12`, `NMS_IOU_THRESHOLD = 0.65`, `DETECTOR_MAX_DET = 1000`, `classes = [0]` (person only).
- **Tracker:** `BoTSORTTracker` (`track_high_thresh = 0.16`, `track_low_thresh = 0.10`, `new_track_thresh = 0.14`, `track_buffer = 45`, `match_thresh = 0.88`, `fuse_score = False`, `gmc_method = "none"`), with `_ensure_lap_module()` SciPy fallback.
- **Temporal Cadence & Density:** `FRAME_SAMPLE_RATE = 3`, CSRNet `(1280, 720)` target resolution in `hybrid` and `standalone_density` modes.
- **Scientific & UI Guardrails:** Uncalibrated risk gating (`CALIBRATION_REQUIRED` — `"Safe"` labels suppressed), `has_valid_kinematics` / `has_valid_directional_flow` preventing newborn Frame-0 stagnation/divergence false alarms, exact `source_frame_index` and `timestamp_s` synchronization, `has_mot_predictions` legacy gating for pre-M5 jobs, and explicit separation of `pedestrian_count` (raw YOLOv8 detections, `MAE 5.16` on Hybrid `MOT20-01` job `684079ee`), `active_tracks` (BoT-SORT confirmed IDs, `MAE 13.38`), `density_map_count` (CSRNet integral, `MAE 7.95`), `density_assisted_count` (mode-selected final estimate, `MAE 7.90`), and `unique_identities` (cumulative unique IDs).

---

## 2. Executive Summary of Quantitative Validation

1. **Controlled Same-Frame Gain (`sr = 5`, M4 Baseline vs M5 Frozen Discrete):**
   - `MOT20-01` (`86f`): `MAE` `35.85 -> 16.19` (`WAPE` `77.42% -> 34.96%`), `AP@50` `0.2272 -> 0.6061`, `TE MOTA` `0.1811 -> 0.4553`, `TE IDF1` `0.2336 -> 0.5165`, `TE HOTA` `0.2273 -> 0.4149`, Unique IDs `206 -> 90 / 74`.
   - Held-out `MOT20-02` (`557f`): `MAE` `43.83 -> 22.25` (`WAPE` `78.83% -> 40.02%`), `AP@50` `0.2056 -> 0.5649`, `TE MOTA` `0.1592 -> 0.4292`, `TE IDF1` `0.1877 -> 0.4861`, `TE HOTA` `0.1647 -> 0.3773`, `IDSW` `1,196 -> 678`, Unique IDs `1484 -> 485 / 270`.
   - Held-out `MOT20-03` (`481f`): `MAE` `116.05 -> 36.56` (`WAPE` `89.03% -> 28.05%`), `AP@50` `0.1083 -> 0.6404`, `TE MOTA` `0.0795 -> 0.5297`, `TE IDF1` `0.1035 -> 0.6180`, `TE HOTA` `0.0889 -> 0.4111`, `IDSW` `1,297 -> 687`, Unique IDs `1769 -> 950 / 697`.
2. **Production `sr = 3` & Counting Modes Across Diverse Crowd Regimes:**
   - `MOT20-01` (`143f`): `discrete_tracking` `MAE = 14.34` (`TE MOTA = 0.4835, IDF1 = 0.5801, HOTA = 0.4551`); `hybrid` **`MAE = 7.29` (`WAPE = 15.76%`)**; `standalone_density` `MAE = 7.30`.
   - Held-out `MOT20-02` (`928f`): `discrete_tracking` `MAE = 20.29` (`TE MOTA = 0.4559, IDF1 = 0.4979, HOTA = 0.3855, IDSW/100f = 66.27`); `hybrid` **`MAE = 12.76` (`WAPE = 22.94%`)**; `standalone_density` `MAE = 13.56`.
   - Held-out `MOT20-03` (`802f`): `discrete_tracking` **`MAE = 32.05` (`WAPE = 24.58%, TE MOTA = 0.5396, IDF1 = 0.6279, HOTA = 0.4217`)**; `hybrid` safely equaled `32.05` without degradation while `standalone_density` degraded to `MAE = 73.91` (`WAPE = 56.68%`).
   - Sparse control `PETS2009 S2.L1` (`265f` full `795f`): `discrete_tracking` and gated `hybrid` identically achieved **`MAE = 0.5321` (`WAPE = 9.46%, det Recall = 0.9557, AP@50 = 0.9160, TE MOTA = 0.6591`)**, while `standalone_density` overestimated (`12.52` vs `5.62` GT, `WAPE = 122.71%`).

---

## 3. Failed & Rejected Experiments (Transparent Audit Log)

1. **`yolov8m/l/x` & `yolov9c` @ `1280px`:** Higher VRAM (`585–1021 MB`) and slower inference (`55.9 ms/f` for `yolov9c`), yet worse raw `MOT20-01` counting `MAE` (`14.01–15.91` vs `11.84` for `yolov8s@1280` and `6.17–8.09` for `yolov8s@1600`) due to steeper confidence drop under heavy overlap. **Rejected.**
2. **SAHI `960×960` Tiled Detection:** `92.10 ms/f` (`2.2×` slower than direct `yolov8s@1600`), worse `AP@50` (`0.5301` vs `0.5985`) and higher `MAE` (`14.98` vs `8.09`). **Rejected.**
3. **Aggressive `BoT-SORT` Threshold Lowering (`abl_h14_n12_fuseF_m88`):** Briefly improved `MOT20-01` `trk_MAE` (`14.15`) but pushed false positives from `455 -> 528` (tracking Precision `0.8923 -> 0.8796`) and lowered `MOTA` (`0.4851` peak on `h16`). **Rejected** in favor of balanced `h=0.16, n=0.14, m=0.88, fuse_score=False`.
4. **CSRNet `@(640, 360)` Downscaling:** Severely undercounted dense crowds (`MOT20-01 MAE = 13.70`); upgraded to `(1280, 720)` (`MAE = 7.30–7.45`). **Replaced.**
5. **`sparseOptFlow` GMC in `benchmark/runner.py`:** Unintentionally invoked via `"cmc_method"` fallback (~`25 ms/f` extra latency). **Fixed** to `"gmc_method": "none"`.
6. **Standalone CSRNet on Sparse & Ultra-Dense Perspective Extremes:** Overestimated sparse `PETS2009` (`+122.7%` WAPE) and underestimated oblique `MOT20-03` (`-56.7%` WAPE). Retained only behind explicit mode selection & gated `hybrid` residual checks.

---

## 4. End-to-End Runtime, Memory, Dependency & Compatibility Audit

- **RTX 5050 Full End-to-End Pipeline (`MOT20-01.mp4`, `17.16s` HD, `143` analyzed frames + FFmpeg annotation render):**
  - `discrete_tracking` (cold): `37.454 s` (`0.458x` realtime, `3.818 e2e fps`, peak VRAM `302.32 MB`, RSS `742.9 -> 1543.4 MB`).
  - `discrete_tracking` (warm): `38.308 s` (`0.448x` realtime, `3.733 e2e fps`, peak VRAM `345.51 MB`, RSS delta `+33.26 MB`).
  - `hybrid` (warm): `56.792 s` (`0.302x` realtime, `2.518 e2e fps`, peak VRAM `1139.48 MB`, RSS delta `+130.18 MB`).
  - `standalone_density` (warm): `58.841 s` (`0.292x` realtime, `2.430 e2e fps`, peak VRAM `1183.89 MB`, RSS delta `+6.66 MB`).
  - Post-GC RSS stabilized at `1689.82 MB` across all 4 sequential runs (zero memory leak).
- **CPU Fallback & Resilience:**
  - CPU inference (`yolov8s.pt @ imgsz=1600`) measured `316.1 ms/frame` (`3.164 fps`, `~8.5×` slower than GPU `37.36 ms/f`).
  - Simulated CUDA architecture mismatch (`sm_120` unsupported) and CUDA OOM (`torch.zeros`) in `get_device_diagnostics` / `get_safe_device` cleanly fell back to `cpu`.
  - Simulated `yolov8s.pt` failure cleanly fell back to `yolov8n.pt` and recorded `metadata["detector_model"] == "yolov8n.pt"`; corrupt/missing explicit checkpoints raised `ModelInferenceError` fail-closed.
- **Dependencies & Licenses:** `requirements-benchmark.txt` (`trackeval==1.3.0` [MIT], `lapx==0.13.1` [BSD], `scipy>=1.10.0` [BSD-3]) isolated from CI `requirements-ci.txt` (`numpy==1.26.4`), while noting `ultralytics 8.1.29` carries an `AGPL-3.0` license.
- **Backward Compatibility (`7` Historical M4 Jobs Audited):** All `7` pre-existing persisted jobs returned HTTP `200` on `/jobs/{id}`, `/export/csv`, `/export/json`, and `/video`, with pre-M5 jobs cleanly marked `has_mot_predictions = false` and displaying `LEGACY PRE-M5 RECORD (LIMITED PROVENANCE)` + `MOT Export Unavailable` in UI (eliminating 404 requests).

---

## 5. Verification & Live Browser Acceptance Matrix

- **Backend Quality & Tests:**
  - `python -m ruff check crowdflow_dna/ tests/ training/` -> **0 errors**.
  - `python -m pytest tests/ -rs -q` (Python `3.11.0`) -> **`864 passed, 9 skipped`** (the 9 skipped tests are pre-existing optional `deployment.pt` integration tests in `test_phase9_integration.py`).
  - `.venv-gpu` `pytest tests/test_m5_benchmark_and_scientific_validity.py tests/test_api_jobs.py -rs -q` -> **`47 passed`** (sampling alignment `sr=1,2,3,5`, historical legacy gating, MOT export, tracker SciPy fallback, Frame-0 indicator gating, corrupt/missing model errors).
- **Frontend Build, Unit Tests & Lint:**
  - `npm run build` (`tsc -b && vite build`) -> **passed (`141 ms`)**.
  - `npm test` (`vitest run`) -> **`10 test files, 75 tests passed`**.
  - `npm run lint` (`oxlint`) -> **0 errors** (9 pre-existing warnings).
- **Live Browser Acceptance (`http://127.0.0.1:8000`, 8 Scenarios):**
  - `/`, `/models`, unsupported `.txt` blocking, `corrupt_fake_video.mp4` clean FFprobe failure handling, sparse `pets09_s2l1_real_sample.mp4` (`discrete_tracking`, `CALIBRATION_REQUIRED`, `Explain Evidence`, `<video>` scrubbing, CSV/JSON/MOT `200 OK`), dense `mot20_01_sample_60f.mp4` sequential `hybrid` (`DENSITY_ASSISTED_HYBRID`) and `standalone_density` (`STANDALONE_DENSITY`), held-out `mot20_02_sample_150f.mp4` (`hybrid`, `60` unique IDs), mid-flight `MOT20-01.mp4` cancellation (`DELETE /jobs/{id}` -> `cancelled`), and legacy pre-M5 job `?job_id=0d66b091-b940-4c00-85bf-1cad258f51fd` all passed with **0 console errors and 0 unexpected HTTP failures**.

---

## 6. M5 Acceptance Verdict

**ACCEPTED FOR M5 CLOSURE.** All M5 scientific, accuracy, benchmark reproducibility, backward compatibility, local build/test/CI parity, and live browser acceptance gates are verified and passing, with physical calibration boundaries (`CALIBRATION_REQUIRED`), experimental heuristic labels, CSRNet domain limits, and `recommend_counting_mode` experimental guidance documented transparently.
