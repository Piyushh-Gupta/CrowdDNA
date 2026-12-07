"""M6 Human Behavioural Annotation Protocol, Agreement & Adjudication Tools.

Supports independent multi-rater interval annotations across all 8 CrowdDNA
indicators, blind to model predictions. Computes Krippendorff's alpha (nominal
and ordinal), weighted Cohen's kappa (linear and quadratic), Cohen's kappa,
event disagreement flags, and JSON/CSV serialization without fabricating ratings.
"""

from __future__ import annotations

import csv
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


class IndicatorSeverityLabel(str, Enum):
    """Operational severity taxonomy for human video annotation (blind to model)."""

    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    UNKNOWN_INSUFFICIENT_VISIBILITY = "UNKNOWN_INSUFFICIENT_VISIBILITY"
    NOT_APPLICABLE = "NOT_APPLICABLE"


ORDINAL_SEVERITY_SCORE: Dict[IndicatorSeverityLabel, int] = {
    IndicatorSeverityLabel.NORMAL: 0,
    IndicatorSeverityLabel.ELEVATED: 1,
    IndicatorSeverityLabel.HIGH: 2,
    IndicatorSeverityLabel.CRITICAL: 3,
}

ALL_INDICATOR_IDS: Tuple[str, ...] = (
    "IND_OCCUPANCY",
    "IND_ACCUMULATION",
    "IND_MOVEMENT_REDUCTION",
    "IND_COUNTER_FLOW",
    "IND_DIVERGENCE",
    "IND_BOTTLENECK",
    "IND_FLOW_INSTABILITY",
    "IND_COMBINED_CONGESTION",
)


class IndicatorIntervalAnnotation(BaseModel):
    """Single blinded human observation interval for one CrowdDNA indicator."""

    model_config = ConfigDict(extra="ignore")

    annotation_id: str = Field(..., description="Unique interval annotation identifier")
    sequence_id: str = Field(..., description="Video sequence or clip identifier")
    clip_id: str = Field(..., description="Clip boundary identifier")
    indicator_id: str = Field(..., description="Target indicator ID")
    rater_id: str = Field(..., description="Independent reviewer identifier (blinded)")
    observable_behaviour: str = Field(..., description="Visible crowd behaviour observed")
    spatial_extent: str = Field(
        default="global_scene",
        description="Observed spatial extent (e.g. 'global_scene', 'north_corridor', 'chokepoint')",
    )
    onset_time_s: float = Field(..., ge=0.0, description="Event onset timestamp (seconds)")
    end_time_s: float = Field(..., ge=0.0, description="Event end timestamp (seconds)")
    severity: IndicatorSeverityLabel = Field(
        default=IndicatorSeverityLabel.UNKNOWN_INSUFFICIENT_VISIBILITY
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ambiguity_flag: bool = Field(default=False)
    notes: str = Field(default="")

    @field_validator("indicator_id")
    @classmethod
    def _validate_indicator_id(cls, value: str) -> str:
        if value not in ALL_INDICATOR_IDS:
            raise ValueError(f"Unsupported indicator_id '{value}'; expected one of {ALL_INDICATOR_IDS}")
        return value

    @field_validator("end_time_s")
    @classmethod
    def _validate_span(cls, v: float, info: Any) -> float:
        onset = info.data.get("onset_time_s")
        if onset is not None and v < onset:
            raise ValueError(f"end_time_s ({v}) cannot be earlier than onset_time_s ({onset})")
        return v


class ClipReviewManifestEntry(BaseModel):
    """Blinded clip assignment specification for human reviewers."""

    clip_id: str
    sequence_id: str
    start_time_s: float
    end_time_s: float
    fps: float
    camera_viewpoint: str
    calibration_available: bool
    recommended_indicators: List[str]
    not_applicable_indicators: List[str] = Field(default_factory=list)


class IndicatorAnnotationPackage(BaseModel):
    """Complete multi-rater behavioural annotation package for M6 validation."""

    protocol_version: str = Field(default="m6.annotation.v1")
    status: str = Field(default="PENDING_INDEPENDENT_HUMAN_ANNOTATIONS")
    blinded_from_model_predictions: bool = Field(default=True)
    clips: List[ClipReviewManifestEntry] = Field(default_factory=list)
    annotations: List[IndicatorIntervalAnnotation] = Field(default_factory=list)
    adjudications: List[Dict[str, Any]] = Field(default_factory=list)
    payload_sha256: Optional[str] = Field(default=None)

    def compute_sha256(self) -> str:
        """Compute deterministic content checksum excluding payload_sha256 field."""
        body = self.model_dump(exclude={"payload_sha256"})
        serialized = json.dumps(body, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def calculate_weighted_cohens_kappa(
    labels_a: Sequence[int],
    labels_b: Sequence[int],
    num_classes: int = 4,
    weights: str = "quadratic",
) -> float:
    """Calculate linearly or quadratically weighted Cohen's kappa for ordinal labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"Mismatched sequence lengths: {len(labels_a)} vs {len(labels_b)}")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute weighted kappa on empty sequences.")
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    obs = np.zeros((num_classes, num_classes), dtype=np.float64)
    hist_a = np.zeros(num_classes, dtype=np.float64)
    hist_b = np.zeros(num_classes, dtype=np.float64)
    for a, b in zip(labels_a, labels_b):
        if not (0 <= a < num_classes and 0 <= b < num_classes):
            raise ValueError(f"Label out of range [0, {num_classes - 1}]: ({a}, {b})")
        obs[a, b] += 1.0
        hist_a[a] += 1.0
        hist_b[b] += 1.0

    obs /= float(n)
    exp = np.outer(hist_a / float(n), hist_b / float(n))

    w_mat = np.zeros((num_classes, num_classes), dtype=np.float64)
    denom_norm = float((num_classes - 1) ** 2 if weights == "quadratic" else (num_classes - 1))
    for i in range(num_classes):
        for j in range(num_classes):
            diff = abs(i - j)
            w_mat[i, j] = (diff ** 2 if weights == "quadratic" else diff) / denom_norm

    d_obs = float(np.sum(w_mat * obs))
    d_exp = float(np.sum(w_mat * exp))
    if abs(d_exp) < 1e-12:
        return 1.0 if abs(d_obs) < 1e-12 else 0.0
    return float(max(-1.0, min(1.0, 1.0 - (d_obs / d_exp))))


def calculate_krippendorffs_alpha(
    reliability_matrix: Sequence[Sequence[Optional[int]]],
    level_of_measurement: str = "ordinal",
) -> float:
    """Calculate Krippendorff's alpha across R raters x U units (allows missing None values).

    Args:
        reliability_matrix: Shape (n_raters, n_units) with integer labels or ``None`` for missing.
        level_of_measurement: ``"nominal"`` or ``"ordinal"``.

    Returns:
        Krippendorff's alpha in [-1.0, 1.0].
    """
    if not reliability_matrix or not reliability_matrix[0]:
        raise ValueError("Reliability matrix must be non-empty.")

    n_raters = len(reliability_matrix)
    n_units = len(reliability_matrix[0])
    if any(len(row) != n_units for row in reliability_matrix):
        raise ValueError("All rows in reliability_matrix must have equal length.")

    paired_units: List[List[int]] = []
    all_values: List[int] = []
    for u in range(n_units):
        vals = [int(reliability_matrix[r][u]) for r in range(n_raters) if reliability_matrix[r][u] is not None]
        if len(vals) >= 2:
            paired_units.append(vals)
            all_values.extend(vals)

    if not paired_units:
        raise ValueError("At least one unit must be rated by >= 2 raters.")

    categories = sorted(set(all_values))
    if len(categories) == 1:
        return 1.0

    cat_to_idx = {c: idx for idx, c in enumerate(categories)}
    k = len(categories)
    n_total = len(all_values)

    # Compute metric distance squared delta^2(c, g)
    delta_sq = np.zeros((k, k), dtype=np.float64)
    if level_of_measurement == "nominal":
        delta_sq = np.ones((k, k), dtype=np.float64) - np.eye(k, dtype=np.float64)
    elif level_of_measurement == "ordinal":
        n_c = np.zeros(k, dtype=np.float64)
        for v in all_values:
            n_c[cat_to_idx[v]] += 1.0
        for i in range(k):
            for j in range(i + 1, k):
                mid = float(np.sum(n_c[i : j + 1])) - 0.5 * (n_c[i] + n_c[j])
                d2 = mid * mid
                delta_sq[i, j] = d2
                delta_sq[j, i] = d2
    else:
        raise ValueError(f"Unsupported level_of_measurement '{level_of_measurement}'")

    # Observed disagreement D_o across coincidence pairs within each unit
    do_num = 0.0
    for vals in paired_units:
        m_u = len(vals)
        unit_sum = 0.0
        for i in range(m_u):
            ci = cat_to_idx[vals[i]]
            for j in range(m_u):
                if i != j:
                    cj = cat_to_idx[vals[j]]
                    unit_sum += delta_sq[ci, cj]
        do_num += unit_sum / float(m_u - 1)
    d_o = do_num / float(n_total)

    # Expected disagreement D_e across marginal category frequencies
    n_c = np.zeros(k, dtype=np.float64)
    for v in all_values:
        n_c[cat_to_idx[v]] += 1.0
    de_num = 0.0
    for i in range(k):
        for j in range(k):
            if i != j:
                de_num += n_c[i] * n_c[j] * delta_sq[i, j]
    d_e = de_num / float(n_total * (n_total - 1))

    if d_e <= 1e-12:
        return 1.0 if d_o <= 1e-12 else 0.0
    return float(max(-1.0, min(1.0, 1.0 - (d_o / d_e))))


def build_default_clip_manifest() -> List[ClipReviewManifestEntry]:
    """Create reproducible clip review manifest covering sparse, moderate, dense, and bidirectional footage."""
    return [
        ClipReviewManifestEntry(
            clip_id="MOT20-01_CLIP_01",
            sequence_id="MOT20-01",
            start_time_s=0.0,
            end_time_s=17.16,
            fps=25.0,
            camera_viewpoint="Elevated oblique indoor transit concourse",
            calibration_available=False,
            recommended_indicators=list(ALL_INDICATOR_IDS),
            not_applicable_indicators=[],
        ),
        ClipReviewManifestEntry(
            clip_id="MOT20-02_CLIP_01",
            sequence_id="MOT20-02",
            start_time_s=0.0,
            end_time_s=20.0,
            fps=25.0,
            camera_viewpoint="Elevated oblique outdoor station plaza ingress",
            calibration_available=False,
            recommended_indicators=list(ALL_INDICATOR_IDS),
            not_applicable_indicators=[],
        ),
        ClipReviewManifestEntry(
            clip_id="MOT20-03_CLIP_01",
            sequence_id="MOT20-03",
            start_time_s=0.0,
            end_time_s=20.0,
            fps=25.0,
            camera_viewpoint="Steep oblique wide entrance nighttime concourse",
            calibration_available=False,
            recommended_indicators=["IND_OCCUPANCY", "IND_ACCUMULATION", "IND_MOVEMENT_REDUCTION", "IND_BOTTLENECK", "IND_COMBINED_CONGESTION"],
            not_applicable_indicators=["IND_COUNTER_FLOW"],
        ),
        ClipReviewManifestEntry(
            clip_id="MOT20-05_CLIP_01",
            sequence_id="MOT20-05",
            start_time_s=0.0,
            end_time_s=30.0,
            fps=25.0,
            camera_viewpoint="Elevated narrow outdoor street bidirectional crowd",
            calibration_available=False,
            recommended_indicators=list(ALL_INDICATOR_IDS),
            not_applicable_indicators=[],
        ),
        ClipReviewManifestEntry(
            clip_id="PETS09-S2L1_CLIP_01",
            sequence_id="PETS09-S2L1",
            start_time_s=0.0,
            end_time_s=30.0,
            fps=7.0,
            camera_viewpoint="Elevated campus courtyard (calibrated Tsai / ground-plane)",
            calibration_available=True,
            recommended_indicators=["IND_OCCUPANCY", "IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW", "IND_DIVERGENCE"],
            not_applicable_indicators=["IND_BOTTLENECK"],
        ),
    ]


def export_annotation_package_json(pkg: IndicatorAnnotationPackage, path: str | Path) -> Path:
    """Serialize M6 annotation package with integrity SHA-256 checksum."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stamped = pkg.model_copy(update={"payload_sha256": pkg.compute_sha256()})
    out.write_text(json.dumps(stamped.model_dump(), indent=2), encoding="utf-8")
    return out


def export_annotations_csv(annotations: Sequence[IndicatorIntervalAnnotation], path: str | Path) -> Path:
    """Export interval annotations into flat UTF-8 CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "annotation_id",
        "sequence_id",
        "clip_id",
        "indicator_id",
        "rater_id",
        "observable_behaviour",
        "spatial_extent",
        "onset_time_s",
        "end_time_s",
        "severity",
        "confidence",
        "ambiguity_flag",
        "notes",
    ]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for ann in annotations:
            row = ann.model_dump()
            row["severity"] = ann.severity.value
            writer.writerow(row)
    return out


def import_annotations_csv(path: str | Path) -> List[IndicatorIntervalAnnotation]:
    """Load and validate M6 interval annotations from CSV."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {src}")
    loaded: List[IndicatorIntervalAnnotation] = []
    with open(src, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            loaded.append(
                IndicatorIntervalAnnotation(
                    annotation_id=row["annotation_id"],
                    sequence_id=row["sequence_id"],
                    clip_id=row["clip_id"],
                    indicator_id=row["indicator_id"],
                    rater_id=row["rater_id"],
                    observable_behaviour=row["observable_behaviour"],
                    spatial_extent=row.get("spatial_extent", "global_scene"),
                    onset_time_s=float(row["onset_time_s"]),
                    end_time_s=float(row["end_time_s"]),
                    severity=IndicatorSeverityLabel(row["severity"]),
                    confidence=float(row.get("confidence", 0.0)),
                    ambiguity_flag=str(row.get("ambiguity_flag", "false")).lower() == "true",
                    notes=row.get("notes", ""),
                )
            )
    return loaded


def export_blank_reviewer_templates(
    pkg: IndicatorAnnotationPackage,
    output_dir: str | Path,
    reviewer_ids: Sequence[str] = ("reviewer_1", "reviewer_2", "reviewer_3"),
) -> Dict[str, Any]:
    """Export blank spreadsheet templates, markdown guide, and standalone HTML blind UI requiring no coding."""
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    sub_dir = base / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)

    cols = [
        "annotation_id",
        "sequence_id",
        "clip_id",
        "indicator_id",
        "rater_id",
        "observable_behaviour",
        "spatial_extent",
        "onset_time_s",
        "end_time_s",
        "severity",
        "confidence",
        "ambiguity_flag",
        "notes",
    ]
    template_path = base / "m6_annotation_template.csv"
    with open(template_path, "w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=cols).writeheader()

    submission_paths: List[str] = []
    for rid in reviewer_ids:
        r_path = sub_dir / f"{rid}_submission.csv"
        with open(r_path, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=cols).writeheader()
        submission_paths.append(str(r_path))

    # Operational definitions and blinding rules guide
    guide_lines = [
        "# CrowdDNA M6 Blinded Human Reviewer Instructions",
        "",
        "## Blinding & Submission Rules",
        "- View **unannotated** source video clips (`video/source` or raw frames) only. NEVER view CrowdDNA annotated overlays or indicator scores before submitting.",
        "- Work strictly independently across at least 3 human reviewers (`reviewer_1`, `reviewer_2`, `reviewer_3`).",
        "- Valid severity values: `NORMAL`, `ELEVATED`, `HIGH`, `CRITICAL`, `UNKNOWN_INSUFFICIENT_VISIBILITY`, `NOT_APPLICABLE`.",
        "- Do NOT label crowd panic psychology or forecast injuries from video.",
        "",
        "## Assigned Clips",
    ]
    for clip in pkg.clips:
        guide_lines.append(
            f"- **{clip.clip_id}** (`{clip.sequence_id}`, `{clip.start_time_s}s–{clip.end_time_s}s`, `{clip.fps} FPS`): {clip.camera_viewpoint} | Recommended: {', '.join(clip.recommended_indicators)} | N/A: {', '.join(clip.not_applicable_indicators) or 'None'}"
        )
    guide_lines.extend(
        [
            "",
            "## Importing & Evaluating Agreement (Maintainer CLI)",
            "```powershell",
            "python -m crowdflow_dna.benchmark.scientific_cli import-annotations --dir data/annotations/m6/submissions",
            "```",
        ]
    )
    guide_path = base / "m6_blind_reviewer_instructions.md"
    guide_path.write_text("\n".join(guide_lines), encoding="utf-8")

    # Zero-coding self-contained HTML annotation interface (outputs CSV matching import_annotations_csv)
    clips_json = json.dumps([c.model_dump() for c in pkg.clips])
    inds_json = json.dumps(list(ALL_INDICATOR_IDS))
    sev_json = json.dumps([s.value for s in IndicatorSeverityLabel])
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CrowdDNA M6 Blind Human Annotation Tool</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; color: #1f2937; }}
  .warn {{ background: #fef3c7; border: 1px solid #f59e0b; padding: 12px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }}
  label {{ display: flex; flex-direction: column; font-size: 13px; font-weight: 600; gap: 4px; }}
  input, select, textarea {{ padding: 6px 8px; font-size: 14px; border: 1px solid #d1d5db; }}
  button {{ padding: 8px 14px; font-weight: 600; cursor: pointer; margin-right: 8px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 6px 8px; text-align: left; }}
</style>
</head>
<body>
  <h1>CrowdDNA M6 — Blind Crowd Behaviour Annotation Worksheet</h1>
  <div class="warn"><strong>BLINDING NOTICE:</strong> Score only from raw unannotated video. Zero CrowdDNA predictions or risk thresholds are shown or prefilled here.</div>
  <div class="grid">
    <label>Reviewer ID <input id="rater_id" value="reviewer_1" /></label>
    <label>Clip <select id="clip_id"></select></label>
    <label>Indicator <select id="indicator_id"></select></label>
    <label>Severity <select id="severity"></select></label>
    <label>Onset Time (s) <input id="onset_time_s" type="number" step="0.1" min="0" value="0.0" /></label>
    <label>End Time (s) <input id="end_time_s" type="number" step="0.1" min="0" value="5.0" /></label>
    <label>Spatial Extent <input id="spatial_extent" value="global_scene" /></label>
    <label>Reviewer Confidence (0-1) <input id="confidence" type="number" step="0.05" min="0" max="1" value="0.8" /></label>
  </div>
  <label style="margin-bottom:10px;">Observable Behaviour Summary <input id="observable_behaviour" placeholder="Describe visible movement/packing cue without inferring panic" /></label>
  <label style="margin-bottom:10px;">Notes / Ambiguity Explanation <textarea id="notes" rows="2"></textarea></label>
  <label style="flex-direction:row;align-items:center;gap:8px;margin-bottom:12px;"><input id="ambiguity_flag" type="checkbox" /> Mark interval as visually ambiguous</label>
  <button onclick="addRow()">Add Interval</button>
  <button onclick="downloadCsv()">Export Independent CSV</button>
  <table><thead><tr><th>Clip</th><th>Indicator</th><th>Onset–End</th><th>Severity</th><th>Rater</th><th>Action</th></tr></thead><tbody id="rows"></tbody></table>
<script>
const CLIPS = {clips_json};
const INDS = {inds_json};
const SEVS = {sev_json};
const entries = [];
const clipSel = document.getElementById('clip_id');
CLIPS.forEach(c => {{ const o = document.createElement('option'); o.value = c.clip_id; o.textContent = `${{c.clip_id}} (${{c.sequence_id}} ${{c.start_time_s}}-${{c.end_time_s}}s)`; clipSel.appendChild(o); }});
const indSel = document.getElementById('indicator_id');
INDS.forEach(i => {{ const o = document.createElement('option'); o.value = i; o.textContent = i; indSel.appendChild(o); }});
const sevSel = document.getElementById('severity');
SEVS.forEach(s => {{ const o = document.createElement('option'); o.value = s; o.textContent = s; sevSel.appendChild(o); }});
function addRow() {{
  const clipObj = CLIPS.find(c => c.clip_id === clipSel.value) || CLIPS[0];
  entries.push({{
    annotation_id: `ann_${{entries.length + 1}}`,
    sequence_id: clipObj.sequence_id,
    clip_id: clipSel.value,
    indicator_id: indSel.value,
    rater_id: document.getElementById('rater_id').value.trim() || 'reviewer_1',
    observable_behaviour: document.getElementById('observable_behaviour').value.trim() || 'Visual observation',
    spatial_extent: document.getElementById('spatial_extent').value.trim() || 'global_scene',
    onset_time_s: parseFloat(document.getElementById('onset_time_s').value || '0'),
    end_time_s: parseFloat(document.getElementById('end_time_s').value || '0'),
    severity: sevSel.value,
    confidence: parseFloat(document.getElementById('confidence').value || '0.5'),
    ambiguity_flag: document.getElementById('ambiguity_flag').checked,
    notes: document.getElementById('notes').value.trim(),
  }});
  render();
}}
function render() {{
  const tb = document.getElementById('rows'); tb.innerHTML = '';
  entries.forEach((e, idx) => {{
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${{e.clip_id}}</td><td>${{e.indicator_id}}</td><td>${{e.onset_time_s}}-${{e.end_time_s}}s</td><td>${{e.severity}}</td><td>${{e.rater_id}}</td><td><button onclick="entries.splice(${{idx}},1);render()">Remove</button></td>`;
    tb.appendChild(tr);
  }});
}}
function downloadCsv() {{
  const cols = ['annotation_id','sequence_id','clip_id','indicator_id','rater_id','observable_behaviour','spatial_extent','onset_time_s','end_time_s','severity','confidence','ambiguity_flag','notes'];
  const esc = v => `"${{String(v ?? '').replace(/"/g,'""')}}"`;
  const lines = [cols.join(',')].concat(entries.map(r => cols.map(c => esc(r[c])).join(',')));
  const blob = new Blob([lines.join('\\n')], {{type:'text/csv;charset=utf-8;'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = `${{document.getElementById('rater_id').value.trim() || 'reviewer'}}_submission.csv`; a.click();
}}
</script>
</body>
</html>"""
    html_path = base / "m6_blind_annotation_tool.html"
    html_path.write_text(html, encoding="utf-8")

    return {
        "template_csv": str(template_path),
        "submission_templates": submission_paths,
        "instructions_md": str(guide_path),
        "blind_html_tool": str(html_path),
    }


def resolve_adjudicated_consensus(
    annotations: Sequence[IndicatorIntervalAnnotation],
    adjudicator_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit multi-rater agreement and report disagreement pairs without fabricating consensus.

    Returns ``PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`` if fewer than 2 distinct raters
    with non-UNKNOWN labels exist.
    """
    valid = [
        a
        for a in annotations
        if a.severity
        not in (
            IndicatorSeverityLabel.UNKNOWN_INSUFFICIENT_VISIBILITY,
            IndicatorSeverityLabel.NOT_APPLICABLE,
        )
    ]
    raters = sorted({a.rater_id for a in valid})
    if len(raters) < 2:
        return {
            "status": "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS",
            "distinct_raters": raters,
            "annotated_intervals": len(valid),
            "weighted_kappa_quadratic": None,
            "krippendorff_alpha_ordinal": None,
            "disagreements": [],
        }

    # Align by (clip_id, indicator_id, round(onset_time_s, 1), round(end_time_s, 1))
    grouped: Dict[Tuple[str, str, float, float], Dict[str, int]] = {}
    for a in valid:
        key = (a.clip_id, a.indicator_id, round(a.onset_time_s, 2), round(a.end_time_s, 2))
        grouped.setdefault(key, {})[a.rater_id] = ORDINAL_SEVERITY_SCORE[a.severity]

    mat: List[List[Optional[int]]] = [
        [grouped[k].get(r) for k in sorted(grouped.keys())] for r in raters
    ]
    multi_keys = [k for k in sorted(grouped.keys()) if len(grouped[k]) >= 2]
    if not multi_keys:
        return {
            "status": "INSUFFICIENT_OVERLAPPING_RATINGS",
            "distinct_raters": raters,
            "annotated_intervals": len(valid),
            "weighted_kappa_quadratic": None,
            "krippendorff_alpha_ordinal": None,
            "disagreements": [],
        }

    alpha_ord = calculate_krippendorffs_alpha(mat, level_of_measurement="ordinal")
    kappa_quad = None
    if len(raters) >= 2:
        r0, r1 = raters[0], raters[1]
        pair_keys = [k for k in multi_keys if r0 in grouped[k] and r1 in grouped[k]]
        if pair_keys:
            kappa_quad = calculate_weighted_cohens_kappa(
                [grouped[k][r0] for k in pair_keys],
                [grouped[k][r1] for k in pair_keys],
                num_classes=4,
                weights="quadratic",
            )

    disagreements = []
    for k in multi_keys:
        vals = set(grouped[k].values())
        if len(vals) > 1:
            disagreements.append(
                {
                    "clip_id": k[0],
                    "indicator_id": k[1],
                    "onset_time_s": k[2],
                    "end_time_s": k[3],
                    "rater_scores": grouped[k],
                    "adjudicator_id": adjudicator_id,
                    "adjudication_required": True,
                }
            )

    return {
        "status": "EVALUATED",
        "distinct_raters": raters,
        "overlapping_units": len(multi_keys),
        "weighted_kappa_quadratic": round(kappa_quad, 4) if kappa_quad is not None else None,
        "krippendorff_alpha_ordinal": round(alpha_ord, 4),
        "disagreements": disagreements,
    }
