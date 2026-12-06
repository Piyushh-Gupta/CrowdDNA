"""M4.4 Indicator Human-Consensus Annotation & Grounding CLI.

Generates blank window annotation templates from video sequences or manifest
specifications, or evaluates completed independent human-rater interval label
JSON files against CrowdDNA indicator timelines using
``crowdflow_dna.indicators.grounding.evaluate_indicator_against_labels``.

When no human annotation file is supplied (or ``intervals`` is empty), the
evaluator explicitly outputs ``PENDING_HUMAN_LABELS`` and refuses to fabricate
validation metrics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.indicators.engine import IndicatorEngine
from crowdflow_dna.indicators.grounding import (
    INDICATOR_AUDIT_CATALOG,
    GroundTruthIntervalLabel,
    evaluate_indicator_against_labels,
)
from crowdflow_dna.indicators.schemas import IndicatorResult, IndicatorState


def create_annotation_template(
    sequence_id: str,
    duration_s: float,
    fps: float,
    window_step_s: float = 5.0,
) -> Dict[str, Any]:
    """Build a blank multi-rater annotation template for an evaluation sequence.

    Args:
        sequence_id: Canonical sequence identifier (e.g. ``MOT20-02``).
        duration_s: Sequence duration in seconds.
        fps: Frame rate of the sequence.
        window_step_s: Suggested candidate interval step in seconds.

    Returns:
        Dictionary ready to serialize as a human-annotation JSON template.
    """
    windows: List[Dict[str, Any]] = []
    t = 0.0
    while t < duration_s:
        end_t = min(duration_s, t + window_step_s)
        windows.append(
            {
                "sequence_id": sequence_id,
                "start_time_s": round(t, 3),
                "end_time_s": round(end_t, 3),
                "condition_type": "UNLABELED",
                "severity_is_positive": None,
                "rater_labels": [],
                "annotator_agreement_kappa": None,
                "notes": "Fill severity_is_positive (true/false) after independent dual-rater review.",
            }
        )
        t += window_step_s

    return {
        "schema_version": "m4.4-indicator-annotation-v1",
        "sequence_id": sequence_id,
        "duration_s": round(float(duration_s), 3),
        "fps": round(float(fps), 3),
        "status": "PENDING_HUMAN_LABELS",
        "instructions": (
            "Independent raters must label intervals blind to CrowdDNA predictions. "
            "Set condition_type in {NORMAL, CONGESTION, STAGNATION, COUNTER_FLOW, SHOCKWAVE} "
            "and severity_is_positive as boolean consensus."
        ),
        "indicators_catalogued": sorted(INDICATOR_AUDIT_CATALOG.keys()),
        "intervals": [],
        "suggested_review_windows": windows,
    }


def load_ground_truth_intervals(path: Path) -> List[GroundTruthIntervalLabel]:
    """Load validated human interval labels from JSON, skipping unlabeled entries."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels: List[GroundTruthIntervalLabel] = []
    for item in payload.get("intervals", []):
        if item.get("severity_is_positive") is None:
            continue
        labels.append(
            GroundTruthIntervalLabel(
                sequence_id=str(item["sequence_id"]),
                start_time_s=float(item["start_time_s"]),
                end_time_s=float(item["end_time_s"]),
                condition_type=str(item.get("condition_type", "CONGESTION")),
                severity_is_positive=bool(item["severity_is_positive"]),
                annotator_agreement_kappa=(
                    float(item["annotator_agreement_kappa"])
                    if item.get("annotator_agreement_kappa") is not None
                    else None
                ),
                notes=str(item.get("notes", "")),
            )
        )
    return labels


def evaluate_predictions_file(
    predictions_path: Path,
    labels_path: Optional[Path] = None,
    fps: float = 25.0,
) -> Dict[str, Any]:
    """Evaluate serialized IndicatorResult records against human interval labels."""
    raw_preds = json.loads(predictions_path.read_text(encoding="utf-8"))
    records = raw_preds.get("indicators", raw_preds if isinstance(raw_preds, list) else [])

    timeline: List[IndicatorResult] = []
    for row in records:
        timeline.append(
            IndicatorResult(
                indicator_id=str(row["indicator_id"]),
                name=str(row.get("name", row["indicator_id"])),
                description=str(row.get("description", "")),
                state=IndicatorState(str(row["state"])),
                value=float(row["value"]) if row.get("value") is not None else None,
                unit=str(row.get("unit", "")),
                region_id=str(row.get("region_id", "global_scene")),
                timestamp_s=float(row["timestamp_s"]),
                window_duration_s=float(row.get("window_duration_s", 3.0)),
                input_measurements=list(row.get("input_measurements", [])),
                calculation_method=str(row.get("calculation_method", "")),
                evidence=dict(row.get("evidence", {})),
                explanation=str(row.get("explanation", "")),
                confidence=float(row.get("confidence", 0.0)),
            )
        )

    gt_labels = load_ground_truth_intervals(labels_path) if labels_path else []
    engine = IndicatorEngine()
    results = {}
    for ind in engine._indicators:
        metrics = evaluate_indicator_against_labels(
            indicator_id=ind.indicator_id,
            indicator_timeline=timeline,
            gt_intervals=gt_labels,
            fps=fps,
        )
        results[ind.indicator_id] = asdict(metrics)

    return {
        "schema_version": "m4.4-grounding-evaluation-v1",
        "predictions_file": str(predictions_path),
        "labels_file": str(labels_path) if labels_path else None,
        "human_labels_loaded": len(gt_labels),
        "metrics_by_indicator": results,
    }


def main() -> None:
    """CLI entrypoint for M4.4 annotation template generation and grounding evaluation."""
    parser = argparse.ArgumentParser(description="M4.4 Indicator Annotation & Grounding Tool")
    sub = parser.add_subparsers(dest="command", required=True)

    tpl = sub.add_parser("template", help="Generate blank human annotation template JSON")
    tpl.add_argument("--sequence-id", required=True)
    tpl.add_argument("--duration-s", type=float, required=True)
    tpl.add_argument("--fps", type=float, default=25.0)
    tpl.add_argument("--window-step-s", type=float, default=5.0)
    tpl.add_argument("--output", type=Path, required=True)

    ev = sub.add_parser("evaluate", help="Evaluate indicator timeline against human label JSON")
    ev.add_argument("--predictions", type=Path, required=True)
    ev.add_argument("--labels", type=Path, default=None)
    ev.add_argument("--fps", type=float, default=25.0)
    ev.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "template":
        payload = create_annotation_template(
            sequence_id=args.sequence_id,
            duration_s=args.duration_s,
            fps=args.fps,
            window_step_s=args.window_step_s,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote M4.4 annotation template to {args.output}")
    elif args.command == "evaluate":
        report = evaluate_predictions_file(
            predictions_path=args.predictions,
            labels_path=args.labels,
            fps=args.fps,
        )
        rendered = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
            print(f"Wrote M4.4 grounding evaluation to {args.output}")
        else:
            print(rendered)


if __name__ == "__main__":
    main()
