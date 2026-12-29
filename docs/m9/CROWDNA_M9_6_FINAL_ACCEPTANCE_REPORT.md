# M9.6 final acceptance

Runtime verification used `feat/m96-product-transformation` based on `origin/develop` at `b688ea4d8ab14bf55b2daec473c2a2ffc14cd693`. The test run used the M9.6 working tree before these report edits. Its file manifest has SHA-256 `3b6d84b0601af61d0c6672f943a2501c9d7c158b867adcb95679e6ca0c028de1`, and the served `index-g6g8n5n_.js` bundle has SHA-256 `98d8933479dedaf84c5a96ccbd84cf3160bc0d4fbc06a9e49a26fe33d9ef9769`. Single-stream admission and the frozen M5–M9 algorithms are unchanged. The review app is available at [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Visual acceptance closure summary

Following failed initial visual review (mixed dark/light panels, uppercase legacy boxes, dense `#ID` box clutter, `YOLOv8n + ByteTrack` label drift, buried video stages, stubbed Reports), all nine product interiors and core CSS/chart layers were refactored into one cohesive design system:

- **Unified Theme & Design System:** Switched default theme to Light (`ThemeProvider.tsx`), consolidated Light/Dark CSS tokens and interactive SVG chart colors in `tokens.css`, `components.css`, `InteractiveChartsSection.tsx`, and `SpatialAnalysisSection.tsx`, and eliminated legacy uppercase square boxes across `SubBar.tsx`, `InferencePage.css`, `live.css`, `index.css`, and `product.css`.
- **Video Prominence & Dense Overlays:** Refined `ObservationStage.tsx` and `VideoPlayerWithCanvas.tsx` with thin `1.15px–1.9px` bounding boxes, automatic suppression/decimation of `#ID` tags in dense crowds (`>25` tracks), crisp top-left HUD chips, compacted header bars so video results sit higher at `1080×750` and `1440×900`, and compact single-row live controls with collapsible secondary settings.
- **Complete Page Interiors:** Upgraded `Reports` into an analytical studio with KPI cards, trend preview, experimental operational counts, limitations disclosure, and `PDF`/`CSV`/`JSON`/`MOT`/`MP4`/`TXT` exports; added category filter pills and plain `Experimental` notices on `Events`; unified live recordings and window presets into `Analytics`; updated `Settings` from `YOLOv8n + ByteTrack` to `YOLOv8s + BoT-SORT` with a theme switcher.
- **Preserved Scientific & Calibration Guarantees:** Mode A (`IMAGE_PROXY`) vs Mode B (`PHYSICAL`) calibration gating, duration-aware occupancy vs unique-ID semantics, explicit `Experimental` labels on virtual counting lines/zones, and `PENDING_INDEPENDENT_HUMAN_ANNOTATIONS` disclosures remain intact without fabrication.

## Fresh runtime verification on 10 December 2026

Browser checks ran from 20:04:09 to 20:07:16 IST against a fresh production build, isolated security, jobs, recordings, and a dedicated Edge profile. The workstation used the launcher’s Python 3.11 GPU environment, CUDA on an RTX 5050 Laptop GPU, and the existing `data/m9/runtime-api` overlay. These measurements are from this run.

| Measure | Target | Observed | Scope |
| --- | --- | --- | --- |
| Cached navigation | <200 ms | 33.3 ms P95 | 18 warmed client-route transitions in Edge, click to heading paint |
| Overlay switch | <100 ms | 34.4 ms P95 | 12 tracking toggles confirmed by canvas paint |
| Metadata read | <200 ms P95 | 3.2 ms P95 | 20 authenticated job-summary reads |
| Warm first upload result | 2 s | 1.076 s | Second browser upload of the MOT20 replay clip through first provisional canvas paint. The first upload took 1.619 s |
| Supported live display | <500 ms P95 | 181.99 ms P95 | 95 distinct Edge paints with fixed-sampling replay and recording. Timing starts at decoded receipt |
| Representative PDF export | <3 s | 1.088 s live, 1.109 s offline | Browser request through full response read. The live report included operational evidence |

Browser QA verified route and theme persistence after reload, sidebar collapse/expand, and 36 page views across both themes and both desktop viewports with zero horizontal overflow. Two fresh uploads completed, and the archived analysis exposed charts, a spatial heatmap, and scientific evidence. Live QA saved a line and a zone, painted the concentration and dwell layers with nonempty server grids, and verified capacity and restricted-zone alerts, a bookmark with JPEG evidence, and restoration after reload. PDF, CSV, JSON, MOT and MP4 exports returned data. The browser downloaded a 1,946-byte TXT summary. The browsers reported zero uncaught exceptions.

### Commands and verification

- `npm --prefix frontend run build`, `npm --prefix frontend test`, `npm --prefix frontend run lint`, and `python -m ruff check crowdflow_dna/ tests/ training/` passed. Vitest ran **98 tests in 17 files**. Oxlint reported 12 existing Fast Refresh warnings.
- The full pytest suite passed on the launcher interpreter with **928 tests and 9 optional skips**. The launcher’s API overlay and CUDA environment retained precedence. The test process appended the workstation’s existing site-packages so it could import PySocialForce and its test dependencies. A separate `python -m pytest tests/ -rs -q` run with the overlay produced the same counts. The skips require the optional `deployment.pt` checkpoint.
- The QA harness reused the existing M9.6 browser script with isolated paths and current selectors. An initial generated copy failed Python parsing at the quoted heatmap selector. The next execution found two retired DOM selectors, `main h1` on pages using a shared subheading and `.m96-event-list` on the redesigned Events page. The isolated retry resolved both and reran the affected gates through the active headings and paginated Events cards.

```powershell
./start.ps1 -NoBrowser -AllowUnbootstrapped -Port 8096
& ../CrowdDNA/.venv-gpu/Scripts/python.exe -u data/m96/final-runtime-check/fresh_qa.py
& ../CrowdDNA/.venv-gpu/Scripts/python.exe -u data/m96/final-runtime-check/qa_selector_retry.py
& ../CrowdDNA/.venv-gpu/Scripts/python.exe -u data/m96/final-runtime-check/exports_browser.py
```

## Remaining acceptance limits

Full real-world field parity remains open: loopback RTSP/HTTP and a short physical webcam run succeeded, while physical RTSP hardware recovery, held-out crossing accuracy (`53.3% F1` due to gate-boundary track drops/fragmentation), adaptive-sampling dense parity, and independent human behavioral validation (`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`) remain open research/field items outside this milestone.

## Evidence

- [Architecture](CROWDNA_M9_6_ARCHITECTURE.md) · [SCMS feature matrix](CROWDNA_M9_6_FEATURE_PARITY.md) · [Operational validation](CROWDNA_M9_6_OPERATIONAL_VALIDATION.md) · [UI review](CROWDNA_M9_6_UI_UX_REPORT.md)
- Fresh local evidence under `data/m96/final-runtime-check/` includes `tested-state.json`, `browser-results.json`, screenshots, suite logs, and the verified TXT download.
- Earlier visual evidence includes the normal-speed demo — `data/m96/scms-equivalent-demo.mp4` (local evidence; not tracked) and contact sheet — `data/m96/scms-equivalent-contact.jpg` (local evidence; not tracked).
