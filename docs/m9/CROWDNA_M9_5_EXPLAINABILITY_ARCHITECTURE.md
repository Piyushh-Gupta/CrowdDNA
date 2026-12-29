# CrowdDNA M9.5 — Explainability & Reporting Architecture

## 1. Design Principles

M9.5 establishes `crowdflow_dna/intelligence/` as the authoritative backend analytical engine paired with an aligned TypeScript offline/demo synthesis fallback ([insightSynthesis.ts](../../frontend/src/features/results/insightSynthesis.ts)) and a consolidated 5-section Results workspace:

- **Pipe-and-filter decoupling:** `crowdflow_dna.intelligence` consumes normalized offline job timelines, MOT trajectories, live `observations.jsonl` streams, and M6 validation registry metadata (`crowdflow_dna.indicators.validation_registry.load_validation_records`) without importing API routes or inference runners at runtime.
- **Epistemic separation & contradiction disclosure:** Every report and frame explanation distinguishes `measured_fact`, `supported_interpretation`, `possible_cause`, and `unknown`, while `_detect_indicator_contradictions` flags measurable tensions (such as high polar `IND_DIVERGENCE` co-occurring with calm `IND_COUNTER_FLOW`, or high `IND_OCCUPANCY` during fast aligned flow).
- **Zero-interpolation missing-data fidelity:** Unobserved intervals and warmup frames are surfaced explicitly (`WARMUP_OR_GAP`, `EMPTY_SCENE`, broken polylines) rather than zero-filled.
- **Counting-field strictness (M5/M6 preservation):**
  - `pedestrian_count` — raw detector box count,
  - `active_tracks` — simultaneous active tracked identities,
  - `density_map_count` — standalone CSRNet headcount estimate,
  - `density_assisted_count` — canonical mode-selected simultaneous headcount (with `density_map_count` fallback for historical `standalone_density` artifacts),
  - `unique_identities` — cumulative distinct tracker IDs seen across the clip (never simultaneous occupancy).

## 2. Backend Module Structure

| Symbol / File | Responsibility |
| --- | --- |
| [`schemas.py`](../../crowdflow_dna/intelligence/schemas.py) | Strict Pydantic v2 models (`ConfigDict(extra="forbid")`): `FrameExplanation`, `TemporalEpisode`, `SpatialAnalysisSummary`, `ChartSeriesInsight`, `QuantitativeFindings`, `CombinedDiagnosticReport`, `LiveObservationInsight`. |
| [`engine.py`](../../crowdflow_dna/intelligence/engine.py) | `analyze_job`, `analyze_live_recording`, `explain_job_frame`, `explain_live_observation`, `active_alerts_ids`, `_detect_indicator_contradictions`: episode extraction with `gap_tolerance=1`, duration-weighted aggregation, timestamp-gap detection (`dt > 1.8 * nominal_dt`), 4x6 grid spatial flow aggregation, historical M4/M5 schema compatibility, and sub-millisecond live telemetry summaries. |
| [`pdf_report.py`](../../crowdflow_dna/intelligence/pdf_report.py) | `render_diagnostic_pdf`: thread-safe pure OO `matplotlib.figure.Figure` + `PdfPages` protected by `_PDF_SEMAPHORE = threading.BoundedSemaphore(2)`, `O(1)` frame-indexed MOT lookup, `>2500`-point curve striding, Page 1 vertical overflow clipping guard, Page 2 charts & spatial flow map, and Page 3 keyframe extraction supporting both source streams (`frame_index_1based - 1`) and sampled `annotated.mp4` (`sample_index`) or live JPEGs without writing local user paths. |

## 3. API & Live Session Integration

All M9.5 endpoints enforce M9 `AccessBoundary` middleware (authenticated session cookie, per-artifact ownership verification, CSRF/origin policy, loopback host check):

- `GET /jobs/{job_id}/report` -> `CombinedDiagnosticReport` ([`inference.py`](../../crowdflow_dna/api/routes/inference.py))
- `GET /jobs/{job_id}/explain/{frame_index}` -> `FrameExplanation` ([`inference.py`](../../crowdflow_dna/api/routes/inference.py))
- `GET /jobs/{job_id}/export/pdf` -> formatted PDF attachment (`application/pdf`) ([`inference.py`](../../crowdflow_dna/api/routes/inference.py))
- `GET /api/live/sessions/{session_id}/report` -> `CombinedDiagnosticReport` for completed live recordings ([`live.py`](../../crowdflow_dna/api/routes/live.py))
- `GET /api/live/sessions/{session_id}/export/pdf` -> formatted PDF attachment for live recordings ([`live.py`](../../crowdflow_dna/api/routes/live.py))
- Live streaming row enrichment in [`crowdflow_dna/live/session.py`](../../crowdflow_dna/live/session.py) attaches `row["insight"]` via `explain_live_observation`.

## 4. Frontend Results Architecture

Consolidated inside [`IntelligentResultsWorkspace.tsx`](../../frontend/src/features/results/components/IntelligentResultsWorkspace.tsx) for [`DashboardPage`](../../frontend/src/features/dashboard/pages/index.tsx) and [`InferencePage`](../../frontend/src/features/inference/pages/index.tsx):

1. **Overview (`OverviewSection.tsx`)**: Calibration regime + counting mode banner, 4-card simultaneous-vs-cumulative quantitative strip, clickable Significant Event Intervals (`Jump to Peak`), narrative flow/spatial summary, recommendations, and compact `Measurement Boundaries & Key Limitations` strip always visible in the default view.
2. **Frame Analysis (`FrameAnalysisSection.tsx`)**: Synchronized [`VideoPlayerWithCanvas`](../../frontend/src/features/dashboard/components/VideoPlayerWithCanvas.tsx), [`RiskTimeline`](../../frontend/src/features/dashboard/components/RiskTimeline.tsx), and grounded `FrameExplanation` panel with word-wrapped supporting measurements and limitations.
3. **Graphs & Trends (`InteractiveChartsSection.tsx`)**: Zoomable/seekable SVG telemetry charts preserving warmup/sampling gaps, with episode highlight bands and plain-language contextual notes.
4. **Spatial Analysis (`SpatialAnalysisSection.tsx`)**: 4x6 grid concentration heatmap with net image-space flow vectors (`IND_OCCUPANCY` box-union caveats retained), hotspots, and ROI table.
5. **Scientific Evidence (`ScientificEvidenceSection.tsx`)**: Mode A (`IMAGE_PROXY`) vs Mode B (`PHYSICAL`) disclosure, M6 documented failure modes, RandomForest Tier-2 scope, raw metrics, and [`CrowdIntelligenceCard`](../../frontend/src/features/dashboard/components/CrowdIntelligenceCard.tsx) per-indicator auditability.
