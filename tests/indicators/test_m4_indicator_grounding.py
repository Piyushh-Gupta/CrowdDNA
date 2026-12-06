"""Tests for M4.4 indicator scientific audit catalog and grounding evaluation harness."""

from __future__ import annotations

from crowdflow_dna.indicators.engine import IndicatorEngine
from crowdflow_dna.indicators.grounding import (
    INDICATOR_AUDIT_CATALOG,
    GroundTruthIntervalLabel,
    evaluate_indicator_against_labels,
)
from crowdflow_dna.indicators.schemas import IndicatorResult, IndicatorState


def test_audit_catalog_covers_all_eight_indicators() -> None:
    """All 8 registered IndicatorEngine indicators must have full audit specs."""
    engine = IndicatorEngine()
    engine_ids = {ind.indicator_id for ind in engine._indicators}
    assert set(INDICATOR_AUDIT_CATALOG.keys()) == engine_ids

    for spec in INDICATOR_AUDIT_CATALOG.values():
        assert spec.formula
        assert len(spec.input_features) >= 1
        assert spec.unit
        assert len(spec.assumptions) >= 1
        assert len(spec.known_failure_cases) >= 1
        assert len(spec.literature_references) >= 1
        assert "UNVALIDATED" in spec.validation_status or "EXPERIMENTAL" in spec.threshold_provenance


def test_grounding_evaluator_pending_when_no_human_labels() -> None:
    """When human labels are absent, grounding evaluation must mark PENDING_HUMAN_LABELS."""
    timeline = [
        IndicatorResult(
            indicator_id="IND_OCCUPANCY",
            name="High Local Occupancy",
            description="...",
            state=IndicatorState.HIGH,
            value=0.60,
            unit="ratio",
            region_id="r1",
            timestamp_s=float(i) * 0.1,
            window_duration_s=3.0,
            input_measurements=["region_measurement.bbox_coverage_proxy"],
            calculation_method="ratio",
            evidence={},
            explanation="test",
            confidence=0.9,
        )
        for i in range(10)
    ]
    res = evaluate_indicator_against_labels("IND_OCCUPANCY", timeline, gt_intervals=[])
    assert res.validation_state == "PENDING_HUMAN_LABELS"
    assert res.f1 == 0.0
    assert res.total_evaluated_frames == 10


def test_grounding_evaluator_exact_metrics_with_reference_labels() -> None:
    """Verify TP, FP, FN, TN, Precision, Recall, FPR, Delay, and transitions."""
    states = [
        IndicatorState.NORMAL,   # t=0.0 (GT normal) -> TN
        IndicatorState.NORMAL,   # t=1.0 (GT positive starts at 1.0 -> FN)
        IndicatorState.HIGH,     # t=2.0 (GT positive -> TP, delay=1.0s)
        IndicatorState.HIGH,     # t=3.0 (GT positive -> TP)
        IndicatorState.ELEVATED, # t=4.0 (GT normal -> FP)
        IndicatorState.NORMAL,   # t=5.0 (GT normal -> TN)
    ]
    timeline = [
        IndicatorResult(
            indicator_id="IND_OCCUPANCY",
            name="High Local Occupancy",
            description="...",
            state=st,
            value=0.5,
            unit="ratio",
            region_id="r1",
            timestamp_s=float(t),
            window_duration_s=3.0,
            input_measurements=["region_measurement.bbox_coverage_proxy"],
            calculation_method="ratio",
            evidence={},
            explanation="test",
            confidence=0.9,
        )
        for t, st in enumerate(states)
    ]
    gt = [
        GroundTruthIntervalLabel(
            sequence_id="test_seq",
            start_time_s=1.0,
            end_time_s=3.0,
            condition_type="CONGESTION",
            severity_is_positive=True,
        )
    ]
    m = evaluate_indicator_against_labels("IND_OCCUPANCY", timeline, gt_intervals=gt, fps=1.0)
    assert m.validation_state == "EVALUATED_WITH_HUMAN_LABELS"
    assert m.tp_frames == 2
    assert m.fp_frames == 1
    assert m.fn_frames == 1
    assert m.tn_frames == 2
    assert m.precision == round(2 / 3, 4)
    assert m.recall == round(2 / 3, 4)
    assert m.false_positive_rate == round(1 / 3, 4)
    assert m.mean_detection_delay_s == 1.0
    assert m.alert_flicker_transitions == 3


def test_annotation_cli_template_and_pending_evaluation(tmp_path) -> None:
    """Annotation helper must emit blank human templates and refuse fake metrics."""
    import json
    from scripts.annotate_m4_indicators import (
        create_annotation_template,
        evaluate_predictions_file,
    )

    tpl = create_annotation_template("MOT20-02", duration_s=10.0, fps=25.0, window_step_s=5.0)
    assert tpl["status"] == "PENDING_HUMAN_LABELS"
    assert tpl["intervals"] == []
    assert len(tpl["suggested_review_windows"]) == 2
    assert len(tpl["indicators_catalogued"]) == 8

    tpl_path = tmp_path / "labels_blank.json"
    tpl_path.write_text(json.dumps(tpl), encoding="utf-8")

    preds_path = tmp_path / "preds.json"
    preds_path.write_text(
        json.dumps(
            {
                "indicators": [
                    {
                        "indicator_id": "IND_OCCUPANCY",
                        "state": "HIGH",
                        "value": 0.65,
                        "timestamp_s": 1.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    ev = evaluate_predictions_file(preds_path, labels_path=tpl_path, fps=25.0)
    assert ev["human_labels_loaded"] == 0
    assert ev["metrics_by_indicator"]["IND_OCCUPANCY"]["validation_state"] == "PENDING_HUMAN_LABELS"

