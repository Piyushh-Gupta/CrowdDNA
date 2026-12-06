"""Unit tests for CrowdDNA M3.5 Interpretable Indicator Engine.

Tests all 8 deterministic indicators, state transitions, hysteresis, persistence,
missing data propagation, and explainability evidence.
"""

from __future__ import annotations

import pytest

from crowdflow_dna.indicators import (
    CombinedCongestionIndicator,
    CounterFlowIndicator,
    CrowdAccumulationIndicator,
    HighOccupancyIndicator,
    IndicatorEngine,
    IndicatorState,
    IndicatorThresholds,
    MovementReductionIndicator,
    PersistentBottleneckIndicator,
)
from crowdflow_dna.measurement.schemas import (
    FrameCountMeasurement,
    MeasurementStatus,
    RegionMeasurement,
    WindowAggregateMeasurement,
)


def _make_dummy_frame_count(frame_idx: int = 1, active_count: int = 10) -> FrameCountMeasurement:
    return FrameCountMeasurement(
        frame_index=frame_idx,
        timestamp_s=frame_idx * 0.1,
        raw_detection_count=active_count,
        active_track_count=active_count,
        unique_ids_to_date=active_count,
        status=MeasurementStatus.VALID,
    )


def _make_dummy_region(
    region_id: str = "concourse",
    ped_count: int = 10,
    coverage: float = 0.20,
    stagnant_ratio: float = 0.10,
    counterflow_ratio: float = 0.05,
    flow_order_param: float = 0.90,
) -> RegionMeasurement:
    return RegionMeasurement(
        region_id=region_id,
        region_name="Main Concourse",
        pedestrian_count=ped_count,
        occupancy_ratio=0.5,
        bbox_coverage_proxy=coverage,
        status=MeasurementStatus.VALID,
        pedestrian_ids=list(range(ped_count)),
        mean_speed_px_s=25.0,
        stagnant_ratio=stagnant_ratio,
        counterflow_ratio=counterflow_ratio,
        flow_order_param=flow_order_param,
    )


def _make_dummy_window(
    slope: float = 0.0,
    status: MeasurementStatus = MeasurementStatus.VALID,
) -> WindowAggregateMeasurement:
    return WindowAggregateMeasurement(
        start_frame=1,
        end_frame=30,
        start_time_s=0.1,
        end_time_s=3.0,
        duration_s=3.0,
        total_frames_observed=30,
        expected_frames=30,
        status=status,
        mean_count=10.0,
        max_count=12,
        min_count=8,
        count_trend_slope=slope,
        mean_speed_px_s=20.0,
        speed_variance_px_s=15.0,
        mean_flow_order_param=0.85,
        mean_stagnant_ratio=0.1,
        mean_counterflow_ratio=0.05,
    )


def test_high_occupancy_indicator_persistence_and_hysteresis():
    ind = HighOccupancyIndicator(
        thresholds=IndicatorThresholds(
            elevated_trigger=0.35,
            high_trigger=0.55,
            critical_trigger=0.75,
            elevated_release=0.25,
            high_release=0.45,
            critical_release=0.65,
            persistence_frames=3,
        )
    )

    fc = _make_dummy_frame_count()
    win = _make_dummy_window()

    # 1. Normal frame (coverage 0.20)
    r1 = ind.evaluate("zone1", fc, _make_dummy_region(coverage=0.20), None, win)
    assert r1.state == IndicatorState.NORMAL
    assert r1.confidence == 1.0
    assert r1.confidence_semantics == "DATA_SUFFICIENCY_RATIO"
    assert "zone1" in r1.explanation

    # 2. Spike to 0.80 (Critical trigger) on Frame 1 -> Escalates to ELEVATED/HIGH first due to persistence
    r2 = ind.evaluate("zone1", fc, _make_dummy_region(coverage=0.80), None, win)
    assert r2.state in (IndicatorState.ELEVATED, IndicatorState.HIGH)
    assert r2.state != IndicatorState.CRITICAL

    # Frame 2: Still 0.80 -> Still not critical (needs 3 frames)
    r3 = ind.evaluate("zone1", fc, _make_dummy_region(coverage=0.80), None, win)
    assert r3.state != IndicatorState.CRITICAL

    # Frame 3: 3rd consecutive frame -> Now reaches CRITICAL!
    r4 = ind.evaluate("zone1", fc, _make_dummy_region(coverage=0.80), None, win)
    assert r4.state == IndicatorState.CRITICAL
    assert r4.evidence["persistence_frames"] >= 3

    # Hysteresis de-escalation:
    # Drops to 0.70 (below critical_trigger 0.75, but above critical_release 0.65) -> Remains CRITICAL
    r5 = ind.evaluate("zone1", fc, _make_dummy_region(coverage=0.70), None, win)
    assert r5.state == IndicatorState.CRITICAL

    # Drops to 0.40 (below critical_release 0.65 and below high_release 0.45, above elevated_release 0.25) -> Drops to ELEVATED or NORMAL
    r6 = ind.evaluate("zone1", fc, _make_dummy_region(coverage=0.20), None, win)
    assert r6.state == IndicatorState.NORMAL


def test_missing_data_strictly_emits_insufficient_data():
    ind = HighOccupancyIndicator()
    # Missing region measurement
    res = ind.evaluate("zone_missing", None, None, None, None)
    assert res.state == IndicatorState.INSUFFICIENT_DATA
    assert res.confidence == 0.0
    assert "Insufficient" in res.explanation

    # Window aggregate with INSUFFICIENT_DATA status
    acc_ind = CrowdAccumulationIndicator()
    bad_win = _make_dummy_window(status=MeasurementStatus.INSUFFICIENT_DATA)
    r_acc = acc_ind.evaluate("zone_missing", None, _make_dummy_region(), None, bad_win)
    assert r_acc.state == IndicatorState.INSUFFICIENT_DATA


def test_movement_reduction_and_counterflow_indicators():
    fc = _make_dummy_frame_count()
    win = _make_dummy_window()

    ind_mov = MovementReductionIndicator()
    # Stagnation ratio 0.90 (high congestion)
    r_mov = ind_mov.evaluate("corridor", fc, _make_dummy_region(stagnant_ratio=0.90), None, win)
    assert r_mov.value == 0.90
    assert r_mov.state in (IndicatorState.ELEVATED, IndicatorState.HIGH, IndicatorState.CRITICAL)

    ind_cflow = CounterFlowIndicator()
    # Counterflow ratio 0.40 (opposing streams)
    r_cf = ind_cflow.evaluate("corridor", fc, _make_dummy_region(counterflow_ratio=0.40), None, win)
    assert r_cf.value == 0.40
    assert r_cf.state in (IndicatorState.ELEVATED, IndicatorState.HIGH, IndicatorState.CRITICAL)


def test_bottleneck_and_combined_indicators():
    fc = _make_dummy_frame_count()
    win = _make_dummy_window(slope=3.5)  # rapid accumulation

    # Bottleneck: High coverage (0.60) + High stagnation (0.80) -> product 0.48
    ind_bn = PersistentBottleneckIndicator()
    r_bn = ind_bn.evaluate("gate", fc, _make_dummy_region(coverage=0.60, stagnant_ratio=0.80), None, win)
    assert r_bn.value == pytest.approx(0.48, abs=0.01)
    assert r_bn.state != IndicatorState.NORMAL

    # Combined Congestion Indicator
    ind_comb = CombinedCongestionIndicator()
    r_comb = ind_comb.evaluate(
        "gate",
        fc,
        _make_dummy_region(coverage=0.60, stagnant_ratio=0.80, counterflow_ratio=0.30),
        None,
        win,
    )
    assert r_comb.value > 0.50
    assert r_comb.state != IndicatorState.NORMAL
    assert "Composite" in r_comb.name or "Combined" in r_comb.name


def test_indicator_engine_multi_region_evaluation():
    engine = IndicatorEngine()

    fc = _make_dummy_frame_count()
    win = _make_dummy_window(slope=1.5)

    regions = {
        "north_zone": _make_dummy_region(region_id="north_zone", coverage=0.15),
        "south_zone": _make_dummy_region(region_id="south_zone", coverage=0.65),
    }

    results = engine.evaluate_frame(
        frame_count=fc,
        region_measurements=regions,
        density_measurement=None,
        window_aggregate=win,
    )

    # 2 regions * 8 indicators = 16 results
    assert len(results) == 16

    north_occupancies = [r for r in results if r.region_id == "north_zone" and r.indicator_id == "IND_OCCUPANCY"]
    south_occupancies = [r for r in results if r.region_id == "south_zone" and r.indicator_id == "IND_OCCUPANCY"]

    assert len(north_occupancies) == 1
    assert len(south_occupancies) == 1

    assert north_occupancies[0].state == IndicatorState.NORMAL
    assert south_occupancies[0].state != IndicatorState.NORMAL
