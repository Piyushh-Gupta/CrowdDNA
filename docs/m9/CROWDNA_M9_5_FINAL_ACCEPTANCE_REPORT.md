# CrowdDNA M9.5 — Final Acceptance Report

M9.5 transforms CrowdDNA into a cohesive, evidence-backed crowd intelligence application featuring a deterministic Python analytical engine aligned with frontend offline synthesis, explicit contradiction and epistemic disclosures, a 5-section Results workspace, low-latency live telemetry explanations, and thread-safe multi-page PDF diagnostic reports.

## Acceptance Matrix

| Gate | Status | Verified Result |
| --- | --- | --- |
| Ruff CI Checks | Pass | `0` errors (`ruff check --select E4,E7,E9,F crowdflow_dna/ tests/ training/`) |
| Full Backend Regression | Pass | `921 passed, 9 skipped` (`deployment.pt` absent in optional `test_phase9_integration.py`) under `.venv` |
| M6 Scientific Checks | Pass | `88 passed` (`tests/indicators`, `tests/measurement`, `tests/calibration`, `tests/evaluation`) |
| GPU + M9 Overlay M9.5/M9 Tests | Pass | `15 passed` (`tests/test_m95_intelligence.py` + `tests/test_m9_security.py`) under `.venv-gpu` + `data/m9/runtime-api` |
| M8 Dense & Sparse Parity | Pass | `0.0` deltas (`MOT20-05` hybrid & `PETS2009` discrete), `1.0` indicator agreement across all 8 indicators |
| Frontend Build, Tests & Lint | Pass | `tsc -b && vite build` clean (`243ms`), `91 passed` (14 Vitest files), `oxlint` `0` errors (`12` pre-existing warnings) |
| PDF Visual, Concurrency & Latency Audit | Pass | 3-page PDFs verified across sparse, moderate, dense, empty, and live JPEG sessions; `48–172 ms` report time; `1.05–1.71 s` PDF render (`2.30 s` for 4 concurrent threads); `0.008 ms/obs` live overhead |
| Security, Isolation & Browser QA | Pass | 401/404 cross-user isolation enforced; live Chromium QA verified all 5 sections, chart seeking, `Jump to Peak`, limitations strip, and PDF downloads with zero console errors |

## Known Scientific & Operational Limitations

1. **Calibration boundary (Mode A vs Mode B):** Uncalibrated jobs (`Mode A IMAGE_PROXY`) remain viewpoint-dependent pixel proxies (`px/s`, bounding-box union `%`) and intentionally gate out physical crowd density (`ped/m²`), physical speed (`m/s`), and crowd pressure inference.
2. **Experimental behavioral heuristics (`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`):** All eight indicators remain unvalidated against independent human consensus behavioral labels. Documented M6 limitations apply (`IND_DIVERGENCE` computes polar `1 - Phi` rather than `div(v)`, `IND_COMBINED_CONGESTION` `32.79%` heuristic precision, dense-crowd `YOLOv8s` occlusion undercounting and foreground speed bias).
3. **Dense real-time latency / FPS trade-off:** Live explanation generation adds `<0.01 ms/obs`, whereas underlying dense MOT20 inference throughput remains constrained by YOLOv8s/BoT-SORT/CSRNet frame cadence.

## Deliverables Index

- [Implementation Progress](M9.5_PROGRESS.md)
- [Explainability & Reporting Architecture](CROWDNA_M9_5_EXPLAINABILITY_ARCHITECTURE.md)
- [Validation Report](CROWDNA_M9_5_VALIDATION_REPORT.md)
- M9.5 Validation Evidence & Previews — `data/m9.5/validation_summary.json` (local evidence; not tracked)
