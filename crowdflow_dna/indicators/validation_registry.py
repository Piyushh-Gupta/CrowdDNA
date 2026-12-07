"""Structured per-indicator scientific validation registry for CrowdDNA M6.

Maps each implemented crowd behaviour indicator to its graduated scientific evidence level,
formula/threshold versions, evaluated datasets, reported metrics, known failure conditions,
calibration requirements, and independent human annotation gate status.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from crowdflow_dna.indicators.schemas import EvidenceLevel, ScientificValidationRecord

DEFAULT_MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmark"
    / "manifests"
    / "m6_validation_summary.json"
)

FORMULA_VERSIONS: Dict[str, str] = {
    "IND_OCCUPANCY": "m6.v2.union_bbox_coverage",
    "IND_ACCUMULATION": "m6.v2.regional_ols_slope",
    "IND_MOVEMENT_REDUCTION": "m6.v2.ema_valid_kinematics_stagnation",
    "IND_COUNTER_FLOW": "m6.v2.ema_cosine_opposing_stream",
    "IND_DIVERGENCE": "m6.v3.ema_polar_disorder_with_axial_audit",
    "IND_BOTTLENECK": "m6.v3.union_concentration_slowdown",
    "IND_FLOW_INSTABILITY": "m6.v2.ema_window_speed_cv_with_indiv_audit",
    "IND_COMBINED_CONGESTION": "m6.v2.union_renormalized_composite",
}

THRESHOLD_VERSIONS: Dict[str, str] = {
    "IND_OCCUPANCY": "m6.union.0.28_0.45_0.62",
    "IND_ACCUMULATION": "m5.default.1.0_2.5_4.0",
    "IND_MOVEMENT_REDUCTION": "m5.default.0.40_0.65_0.85",
    "IND_COUNTER_FLOW": "m5.default.0.20_0.35_0.50",
    "IND_DIVERGENCE": "m5.default.0.40_0.60_0.80",
    "IND_BOTTLENECK": "m6.union.0.18_0.30_0.48",
    "IND_FLOW_INSTABILITY": "m5.default.0.30_0.50_0.70",
    "IND_COMBINED_CONGESTION": "m6.union.0.35_0.60_0.80",
}

_DEFAULT_FAILURE_CONDITIONS: Dict[str, List[str]] = {
    "IND_OCCUPANCY": [
        "Uncalibrated image-space proxy: sum of bounding boxes exceeds union pixel area by 1.2x-1.7x under oblique overlap.",
        "Foreground perspective foreshortening inflates box coverage near bottom frame edges.",
    ],
    "IND_ACCUMULATION": [
        "Track fragmentation or detector recovery after heavy occlusion mimics positive inflow slope dN/dt.",
        "Unscaled ped/s rates differ across small chokepoints versus large concourses.",
    ],
    "IND_MOVEMENT_REDUCTION": [
        "Fixed 5.0 px/s stagnation cutoff shrinks in physical m/s equivalence for distant small pedestrians near horizon.",
        "Cannot distinguish benign signal waiting/queuing from forced gridlock.",
    ],
    "IND_COUNTER_FLOW": [
        "Symmetric 50/50 opposing lanes collapse ||mean(unit_v)|| <= 0.1, causing ratio under-reporting.",
        "Requires calibrated scene context to separate normal corridor traffic from disruptive counter-flow.",
    ],
    "IND_DIVERGENCE": [
        "Computes 1 - Phi (polar directional disorder), NOT spatial divergence div(v).",
        "Calm bidirectional corridors (e.g. MOT20-01/05) yield Phi -> 0 and 1 - Phi -> CRITICAL despite laminar walking.",
    ],
    "IND_BOTTLENECK": [
        "Measures visual concentration x slowness without identifying physical walls or upstream/downstream constriction.",
        "False alarms possible on calm stationary plaza gatherings if coverage is high.",
    ],
    "IND_FLOW_INSTABILITY": [
        "Frame-averaged speed CV dampens intra-crowd individual stop-and-go variance in dense 150-pedestrian scenes.",
        "Does not measure physical crowd pressure (kg/m/s^2) or biomechanical shockwaves.",
    ],
    "IND_COMBINED_CONGESTION": [
        "Hand-authored linear weights (0.30/0.25/0.25/0.20) remain uncalibrated against human consensus event labels.",
        "Occupancy-heavy weighting can elevate composite scores in steady high-density laminar streams.",
    ],
}


def _default_record(indicator_id: str) -> ScientificValidationRecord:
    return ScientificValidationRecord(
        indicator_id=indicator_id,
        evidence_level=EvidenceLevel.IMPLEMENTATION_VERIFIED,
        achieved_dimensions=["mathematical_correctness"],
        formula_version=FORMULA_VERSIONS.get(indicator_id, "m6.v1"),
        threshold_version=THRESHOLD_VERSIONS.get(indicator_id, "m5.default"),
        dataset_coverage=[],
        evaluation_methodology="Unit-verified deterministic implementation; run M6 scientific CLI to populate benchmark metrics.",
        sample_size={"sequences": 0, "frames": 0},
        reported_metrics={},
        known_failure_conditions=_DEFAULT_FAILURE_CONDITIONS.get(indicator_id, []),
        calibration_requirements=(
            "Mode A pixel proxy by default; verified Mode B planar homography required for physical ped/m^2 or m/s equivalence."
        ),
        human_validation_status="PENDING_INDEPENDENT_HUMAN_ANNOTATIONS",
        last_evaluation_provenance="Default code metadata (pre-benchmark)",
    )


@lru_cache(maxsize=4)
def load_validation_records(manifest_path: Optional[str] = None) -> Dict[str, ScientificValidationRecord]:
    """Load per-indicator validation records from persisted M6 manifest if available."""
    path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
    records: Dict[str, ScientificValidationRecord] = {
        iid: _default_record(iid) for iid in FORMULA_VERSIONS
    }
    if not path.is_file():
        return records

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_inds = payload.get("indicator_validation_records", {})
        provenance = payload.get("provenance_summary", "M6 scientific validation manifest")
        for iid, entry in raw_inds.items():
            lvl_str = entry.get("evidence_level", EvidenceLevel.IMPLEMENTATION_VERIFIED.value)
            try:
                lvl = EvidenceLevel(lvl_str)
            except ValueError:
                lvl = EvidenceLevel.UNVALIDATED_EXPERIMENTAL_HEURISTIC
            records[iid] = ScientificValidationRecord(
                indicator_id=iid,
                evidence_level=lvl,
                achieved_dimensions=list(entry.get("achieved_dimensions", ["mathematical_correctness"])),
                formula_version=str(entry.get("formula_version", FORMULA_VERSIONS.get(iid, "m6.v1"))),
                threshold_version=str(entry.get("threshold_version", THRESHOLD_VERSIONS.get(iid, "m5.default"))),
                dataset_coverage=list(entry.get("dataset_coverage", [])),
                evaluation_methodology=str(entry.get("evaluation_methodology", "")),
                sample_size=dict(entry.get("sample_size", {})),
                reported_metrics=dict(entry.get("reported_metrics", {})),
                known_failure_conditions=list(
                    entry.get("known_failure_conditions", _DEFAULT_FAILURE_CONDITIONS.get(iid, []))
                ),
                calibration_requirements=str(
                    entry.get("calibration_requirements", _default_record(iid).calibration_requirements)
                ),
                human_validation_status=str(
                    entry.get("human_validation_status", "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS")
                ),
                last_evaluation_provenance=str(entry.get("last_evaluation_provenance", provenance)),
            )
    except Exception:
        return records

    return records


def clear_validation_registry_cache() -> None:
    """Clear cached M6 validation records (e.g., after regenerating the manifest)."""
    load_validation_records.cache_clear()


def get_indicator_metadata(indicator_id: str) -> Dict[str, Any]:
    """Return compact per-frame IndicatorResult.metadata provenance without bloating timelines."""
    records = load_validation_records()
    rec = records.get(indicator_id, _default_record(indicator_id))
    return {
        "formula_version": rec.formula_version,
        "threshold_version": rec.threshold_version,
        "evidence_level": rec.evidence_level.value,
        "achieved_dimensions": list(rec.achieved_dimensions),
        "human_validation_status": rec.human_validation_status,
    }
