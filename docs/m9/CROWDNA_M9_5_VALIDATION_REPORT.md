# CrowdDNA M9.5 — Validation Report

## 1. Automated Verification Summary

| Suite / Check | Environment | Result | Details |
| --- | --- | --- | --- |
| Ruff Static Lint | `..\CrowdDNA\.venv\Scripts\ruff.exe` | Passed (`0` errors) | `ruff check --select E4,E7,E9,F crowdflow_dna/ tests/ training/` |
| Full Backend Test Suite | `..\CrowdDNA\.venv\Scripts\python.exe` | **921 passed, 9 skipped, 0 failed** | `pytest tests/ -rs` (`100.77s`); the 9 skipped cases are pre-existing optional `deployment.pt` tests in `..\CrowdDNA-M3\tests\test_phase9_integration.py`; includes 7 tests in [`tests/test_m95_intelligence.py`](../../tests/test_m95_intelligence.py) |
| M6 Scientific Test Suite | `..\CrowdDNA\.venv\Scripts\python.exe` | **88 passed, 0 failed** | `pytest tests/indicators tests/measurement tests/calibration tests/evaluation -rs -q` (`15.31s`) |
| GPU + M9 Overlay Targeted Tests | `..\CrowdDNA\.venv-gpu` + `PYTHONPATH=data/m9/runtime-api;$pwd` | **15 passed, 0 failed** | `tests/test_m95_intelligence.py` (7) + `tests/test_m9_security.py` (8) (`21.50s`) |
| Dense Hybrid M8 Parity | `..\CrowdDNA\.venv-gpu` | **Passed (`0.0` deltas)** | `scripts.check_m8_identical_frames` on `MOT20-05.mp4` (`hybrid`, 30 frames): `ap50=0.5779`, `hota=0.452`, `idf1=0.6126`, `wape_pct=41.0168`; `1.0` indicator agreement across all 8 indicators (m8_identical_mot20_05_hybrid.json — `data/m9.5/m8_identical_mot20_05_hybrid.json` (local evidence; not tracked)) |
| Sparse Discrete M8 Parity | `..\CrowdDNA\.venv-gpu` | **Passed (`0.0` deltas)** | `PETS2009.mp4` (`discrete_tracking`, 30 frames): `ap50=0.9092`, `hota=0.4729`, `idf1=0.6383`, `wape_pct=15.6863`; `1.0` indicator agreement (m8_identical_pets2009.json — `data/m9.5/m8_identical_pets2009.json` (local evidence; not tracked)) |
| Frontend Build, Test & Lint | Node / Vite `v8.4.1` / Vitest `v4.1.12` | **Build clean; 91 passed (14 files); `0` lint errors** | Includes 4 M9.5 tests in [`frontend/tests/m95_results.test.tsx`](../../frontend/tests/m95_results.test.tsx) (`oxlint` reports `0` errors and 12 pre-existing `only-export-components` warnings) |

## 2. Audit Test Coverage & Security Hardening

- **Analytical Audit Cases ([`tests/test_m95_intelligence.py`](../../tests/test_m95_intelligence.py)):** Verified contradictory indicator tension notices (`IND_DIVERGENCE` CRITICAL + `IND_COUNTER_FLOW` NORMAL, `IND_OCCUPANCY` HIGH + fast aligned order), absence of unsupported causal/safety wording, missing Mode A vs calibrated Mode B units, sampling gaps (`gaps >= 1`), zero-detection empty scenes (`EMPTY_SCENE`), warmup incomplete windows (`WARMUP_OR_GAP`), historical M4 schemas without indicators/tracks, and `standalone_density` jobs without `density_assisted_count`.
- **Auth, Cross-User Isolation & Bounded PDF Concurrency:** Verified 401 unauthenticated, 404 cross-user isolation for `owner-b` vs 200 owner access for `owner-a` across all 5 M9.5 job/live report and PDF routes, plus 4-thread parallel PDF rendering across both standard and 3,200-sample timelines under `_PDF_SEMAPHORE(2)` with zero Matplotlib cross-thread failures.

## 3. Real-Footage Intelligence, Rendered PDF & Performance Metrics

Evaluated directly against persisted jobs in `data/jobs/`, the `312`-observation live recording in `data/live/24f8f225-f31b-46e1-ae26-75b8d149a075/`, and 3-page PDF renders (data/m9.5/pdf_preview/ — `data/m9.5/pdf_preview` (local evidence; not tracked)):

| Scenario / Benchmark | Frames / Obs | Selected Mean / Peak Count | Episodes / Contradictions | Report Time (ms) | PDF Render (ms) / Size |
| --- | --- | --- | --- | --- | --- |
| Sparse (`PETS2009.mp4`, discrete) | 30 | `4.3` / `6` (Frame #43) | 9 | `3.08` | `439.38` / `60,428 B` |
| Moderate (`MOT20-01.mp4`, hybrid) | 143 | `38.44` / `45` (Frame #316) | 9 episodes / 2 tensions | `48.35` | `1,707.84` / `501,824 B` (all 3 keyframes rendered) |
| Moderate Density-Only (`mot20_01_sample_60f.mp4`) | 20 | `36.15` / `38` (Frame #22) | 4 | `2.87` | `588.33` / `60,034 B` |
| Dense (`MOT20-05-30s.mp4`, hybrid) | 250 (`29,938` MOT rows) | `119.85` / `156` (Frame #1) | 15 episodes / 3 tensions | `118.08` | `1,453.36` / `618,594 B` (all 3 keyframes rendered) |
| Empty (`gettyimages-1945046995-640_adpp.mp4`) | 239 (all empty) | `0.0` / `0` | 0 | `20.63` | `339.08` / `53,747 B` |
| Live Recording (`mot20_05_native_sample.mp4`) | 312 (with JPEGs) | `125.19` / `152` | 24 episodes | `171.63` | `1,049.00` / `586,161 B` (all 3 JPEG keyframes rendered) |
| Concurrent 4-Thread Dense PDF (`MOT20-05`) | 4 x 250 | `119.85` / `156` | — | — | `2,300.21` wall total (`70,432 B` x 4) |
| Live Streaming `explain_live_observation` | 300 calls | — | — | `2.41 ms` total (**`0.008 ms/obs`**) | — |

## 4. Visual PDF & Live Browser Verification

- **PDF Visual Inspection (data/m9.5/pdf_preview/ — `data/m9.5/pdf_preview` (local evidence; not tracked)):** Directly inspected Page 1, Page 2, and Page 3 renders for `MOT20-01` and `24f8f225` live recording. Confirmed clean pagination, unclipped headers/subtitles, clean colorbar-to-findings spacing, warmup gap omission, embedded keyframe evidence thumbnails (`Frame #316`, `#154`, `#37` after fixing `annotated.mp4` `sample_index` mapping), zero sensitive host paths, and full consistency between summary KPIs, charts, and appendix text.
- **Interactive Browser QA (data/m9.5/screenshots/ — `data/m9.5/screenshots` (local evidence; not tracked)):** Authenticated Chromium testing verified Overview (including visible `Measurement Boundaries & Key Limitations`), `Jump to Peak (#154)` landing accurately on Frame `#154` / Sample `#52` (`6.12s`), interactive chart seeking (`Frame #298`), 4x6 spatial vectors, Scientific Evidence panels, live recording insights, PDF downloads, and zero console errors.
