# CrowdDNA M6 — Final Acceptance & Live Verification Report

**Branch:** `feat/m6-scientific-validation` -> Target: `develop` (Base `2060916a4faafb1f42d58d063268e48a5f0b564a`)  
**Frozen M5 Config Hash:** `85930bb58574fed1`  
**Live Server Endpoint:** `http://127.0.0.1:8000` (NVIDIA GeForce RTX 5050 Laptop GPU, `torch 2.11.0+cu128`, CUDA `sm_120`)  
**Verdicts:** **`M6_ENGINEERING_COMPLETE`** | **`M6_INDEPENDENT_BEHAVIOURAL_VALIDATION_PENDING`**

---

## 1. Automated Verification Suites (Clean Post-Audit Runs)

| Check | Command | Outcome | Notes |
|---|---|---|---|
| Python Lint | `python -m ruff check crowdflow_dna/ tests/ training/` | **PASS** (`exit 0`) | `0` errors |
| Backend Tests | `python -m pytest tests/ -rs -q` | **PASS** (`882 passed, 9 skipped`, `58.66s`) | `9` skipped strictly due to missing optional `deployment.pt` in `test_phase9_integration.py` |
| Scientific Validation CLI | `python -m crowdflow_dna.benchmark.scientific_cli run-all` | **PASS** (`exit 0`) | Generated [`m6_validation_summary.json`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/manifests/m6_validation_summary.json) (`v2`) + annotation package |
| Frontend Clean Install | `cd frontend && npm ci` | **PASS** (`exit 0`) | `0` vulnerabilities |
| Frontend Build | `cd frontend && npm run build` | **PASS** (`exit 0`) | `tsc -b && vite build`, `✓ built in 153ms` |
| Frontend Tests | `cd frontend && npm test` | **PASS** (`78 passed` / `11` files) | Includes `m6_scientific_ui.test.tsx` & updated `results_interpretability.test.tsx` |
| Frontend Lint | `cd frontend && npm run lint` | **PASS** (`exit 0`) | `oxlint`: `0` errors (`12` existing fast-refresh export warnings) |

---

## 2. Live GPU Inference & HTTP Acceptance (`http://127.0.0.1:8000`)

- **Sparse Real Sample (`PETS2009` `91bbdd53-b358-4625-b500-797ea71e2dec`):** `12` sampled frames, `union_cov = 0.0135`, `sum_cov = 0.0112`, graduated evidence verified (`IND_OCCUPANCY = REFERENCE_MEASUREMENT_EVALUATED`, `IND_BOTTLENECK = CONTROLLED_SCENARIO_VERIFIED`, `IND_COMBINED_CONGESTION = UNVALIDATED_EXPERIMENTAL_HEURISTIC`), all exports/video routes `200 OK`.
- **Dense Real Sample (`MOT20-01` `c8a17287-7cc4-4873-8220-81ebe211626e`):** `20` sampled frames, `union_cov = 0.1618`, `sum_cov = 0.1832`, `IND_OCCUPANCY` consuming union (`0.1618`, `m6.v2.union_bbox_coverage`), all exports (`export/csv`, `export/json`, `export/mot`, `video/source`, `video/annotated`) `200 OK`.
- **Historical M5 Compatibility (`MOT20-05` `503f936f-4380-43df-b85c-e80add2774d6`):** Renders `250` sampled frames, legacy fields & video playback with zero console or HTTP errors.

---

## 3. Live Visual Browser QA Acceptance (`1440×900`, Zero Console/Network Errors)

Host-verified origin `http://127.0.0.1:8000` (`blocked_origins: none`):
- **`/models` (`24` requests, `0` failed, `0` console errors):** Verified `PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`, graduated indicator evidence levels (`5` `REFERENCE_MEASUREMENT_EVALUATED`, `2` `CONTROLLED_SCENARIO_VERIFIED`, `1` `UNVALIDATED_EXPERIMENTAL_HEURISTIC`), and `PETS2009 S2.L1 3D Calibration Audit (Tsai Camera Projection Consistency)` footer (`0.0452m`, RMSE `0.0499m`, speed MAE `0.1323 m/s`, Git SHA `2060916a4faa`).
- **`/dashboard?job_id=c8a17287-7cc4-4873-8220-81ebe211626e` (`41` requests, `0` failed, `0` console errors):** Verified `BBox Union Coverage` (`13.2%` / `Sum 13.8% (not silhouette or ped/m²)` -> `14.6%` / `Sum 15.6%`), `Explain Evidence` (`m6.v2.union_bbox_coverage`, `m6.v3.ema_polar_disorder_with_axial_audit`), all 3 canvas overlay modes (`Track ID Colours`, `Detection Confidence`, `Experimental Crowd Indicators`), `BOXES` toggle, smooth synchronized playback over unannotated source stream, and CSV/JSON/MOT/MP4 export links.
- **`/spatial` (`c8a17287`) & `/analytics` (`91bbdd53`) & historical `/dashboard` (`503f936f`) (`50` requests, `0` failed, `0` console errors):** Verified `Union / Sum Coverage` table, sparse PETS09 analytics, and M5 backward compatibility (host-verified screenshot [`final_step_20.png`](file:///C:/Users/piyus/.gemini/antigravity/brain/45008761-7bb5-4014-a100-e275a67f0e23/browser_evidence/d62db37f-78e2-4a98-a8c2-5dd1c46f0e23/final_step_20.png)).
