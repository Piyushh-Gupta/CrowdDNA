# CrowdDNA M6 — Human Behavioural Annotation Protocol

**Implementation:** [`crowdflow_dna/annotation/behavioral_protocol.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/annotation/behavioral_protocol.py)  
**Exported Package (gitignored working data):** `data/annotations/m6/m6_behavioral_annotation_package.json`

> **Current Status:** `PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`. CrowdDNA refuses to fabricate human ratings, generate synthetic reviewer identities, or substitute LLM/indicator outputs as human ground truth.

---

## 1. Blinding & Multi-Rater Integrity Rules

1. **Strict Blinding:** Reviewers view clean unannotated source clips (`GET /jobs/{id}/video/source` or raw image sequences) with **all model predictions, indicators, track IDs, and risk badges hidden**.
2. **Independent Identifiers:** Minimum 2 independent human reviewers per clip (`rater_id`), submitted in separate files before agreement scoring.
3. **Explicit Abstention / Inapplicability:**
   - `UNKNOWN_INSUFFICIENT_VISIBILITY`: severe glare, heavy foreground occlusion, or compression blur prevents visual judgement.
   - `NOT_APPLICABLE`: scene physics cannot exhibit the phenomenon (e.g., `IND_BOTTLENECK` in open sparse courtyard `PETS2009 S2.L1` without architectural constrictions).
4. **Prohibited Labeling:** Reviewers must never be asked to predict future injuries, fatalities, or psychological panic from silent surveillance video alone.

---

## 2. Operational Definitions for All Eight Indicators

| Indicator ID | Observable Visual Behaviour | Spatial Extent Field | Onset / End Criterion | Ambiguous / Exclusion Cases |
|---|---|---|---|---|
| `IND_OCCUPANCY` | Dense body packing & visual screen crowding within ROI | Polygon ROI or `global_scene` | Onset when tight personal spacing begins; end when spacing opens | Foreground one-person close pass near lens (flag `ambiguity_flag=true`) |
| `IND_ACCUMULATION` | Sustained net visual growth in active crowd size inside ROI | Target corridor / plaza ROI | Onset of clear inflow surplus; end when count plateaus or drains | Sudden camera exposure recovery (not real arrival) |
| `IND_MOVEMENT_REDUCTION` | Majority of visible pedestrians slow markedly or halt together | Affected queue / ROI | Frame timestamp when walking stalls; end on queue dissipation | Intentional traffic-signal waiting, vendor stops (mark cue in `notes`) |
| `IND_COUNTER_FLOW` | Significant stream walking directly against dominant corridor flow | Corridor segment | Simultaneous opposing stream entry; end on uni-directional return | Calm 2-lane sidewalk vs disorganized head-on friction (record severity difference) |
| `IND_DIVERGENCE` | Chaotic multi-directional scattering or abrupt outward/inward dispersion | Intersection / plaza | Break from laminar lanes; end when coherent stream resumes | **CRITICAL EXCLUSION:** Do *not* mark calm orderly two-way streams as disorderly turbulence |
| `IND_BOTTLENECK` | Fan-shaped upstream buildup + slowdown directly entering a visible geometric constriction (gate/door/stair) | Upstream funnel zone | Queue buildup behind narrow throat; end when throat clears | Open stationary waiting crowd with no physical constriction (`NOT_APPLICABLE`) |
| `IND_FLOW_INSTABILITY` | Visible oscillatory stop-and-go braking/surging waves across a crowd stream | Corridor lane | First observable braking wave; end when uniform gait resumes | Camera frame drops / encoding stutter |
| `IND_COMBINED_CONGESTION` | Simultaneous high crowding + slowed progression + flow conflict degrading traversal | Region / full scene | Multi-factor congestion onset; end upon free flow restoration | Single-factor busy steady walking with smooth progression stays `NORMAL` |

---

## 3. Severity Scale & Record Format (JSON / CSV)

Severity tiers (`IndicatorSeverityLabel`):
- `NORMAL` (`0`), `ELEVATED` (`1`), `HIGH` (`2`), `CRITICAL` (`3`), plus `UNKNOWN_INSUFFICIENT_VISIBILITY` and `NOT_APPLICABLE`.

Required fields per record (`IndicatorIntervalAnnotation`, exportable via `export_annotations_csv` / `import_annotations_csv`):
- `annotation_id`, `sequence_id`, `clip_id`, `indicator_id`, `rater_id`, `observable_behaviour`, `spatial_extent`, `onset_time_s`, `end_time_s`, `severity`, `confidence` (`0.0–1.0`), `ambiguity_flag` (`bool`), `notes`.

---

## 4. Clip Selection Manifest (`build_default_clip_manifest`)

1. `MOT20-01_CLIP_01` (`0.0–17.16s`, elevated indoor concourse)
2. `MOT20-02_CLIP_01` (`0.0–20.0s`, outdoor station ingress)
3. `MOT20-03_CLIP_01` (`0.0–20.0s`, nighttime oblique wide area; `IND_COUNTER_FLOW` marked N/A)
4. `MOT20-05_CLIP_01` (`0.0–30.0s`, bidirectional dense outdoor street)
5. `PETS09-S2L1_CLIP_01` (`0.0–30.0s`, calibrated sparse courtyard; `IND_BOTTLENECK` marked N/A)

---

## 5. Agreement Metrics & Disagreement Resolution

- **Ordinal Severity Agreement:** Quadratic/Linear **Weighted Cohen's Kappa** (`calculate_weighted_cohens_kappa`) and **Ordinal Krippendorff's Alpha** (`calculate_krippendorffs_alpha`, naturally supporting missing/`N/A` items).
- **Acceptance Target for Human Corpus:** Planned for **at least three independent human reviewers** (`reviewer_1`, `reviewer_2`, `reviewer_3`; minimum overlapping pairs $\ge 2$) targeting ordinal Krippendorff's $\alpha_{\text{ordinal}} \ge 0.67$; intervals with $> 1$ tier discrepancy or ties are flagged in `disagreements` for an independent third-party adjudicator (`adjudicator_id`).
- **No-Coding Annotation Files Exported Under `data/annotations/m6/` (Outside Git):**
  - Blank master spreadsheet: `m6_annotation_template.csv`
  - Individual empty reviewer sheets: `submissions/reviewer_{1,2,3}_submission.csv`
  - Standalone zero-coding HTML annotation worksheet: `m6_blind_annotation_tool.html`
  - Blind instructions & clip manifest: `m6_blind_reviewer_instructions.md`, `m6_behavioral_annotation_package.json`
- **Maintainer Commands:**
  ```powershell
  python -m crowdflow_dna.benchmark.scientific_cli export-annotation-package
  python -m crowdflow_dna.benchmark.scientific_cli import-annotations --dir data/annotations/m6/submissions
  ```
