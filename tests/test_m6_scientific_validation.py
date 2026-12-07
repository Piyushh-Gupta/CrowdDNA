"""Deterministic CI tests for CrowdDNA M6 Scientific Validation & Crowd Behaviour Intelligence."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from crowdflow_dna.annotation.behavioral_protocol import (
    IndicatorAnnotationPackage,
    IndicatorIntervalAnnotation,
    IndicatorSeverityLabel,
    build_default_clip_manifest,
    calculate_krippendorffs_alpha,
    calculate_weighted_cohens_kappa,
    export_annotations_csv,
    export_blank_reviewer_templates,
    import_annotations_csv,
    resolve_adjudicated_consensus,
)
from crowdflow_dna.api.app import create_app
from crowdflow_dna.benchmark.dataset_registry import (
    enforce_sequence_partition,
    load_gt_trajectories_unified,
)
from crowdflow_dna.benchmark.scenarios import (
    ALL_CONTROLLED_SCENARIOS,
    generate_controlled_scenario,
)
from crowdflow_dna.benchmark.scientific_validation import (
    audit_pets2009_spatial_calibration,
    run_sequence_through_engines,
)
from crowdflow_dna.calibration import CalibrationConfig, MetricCalibrator
from crowdflow_dna.calibration.validator import (
    check_point_in_calibration_hull,
    evaluate_checkpoint_accuracy,
)
from crowdflow_dna.indicators.definitions import (
    CombinedCongestionIndicator,
    CrowdAccumulationIndicator,
    HighOccupancyIndicator,
    MovementDivergenceIndicator,
    PersistentBottleneckIndicator,
)
from crowdflow_dna.indicators.engine import IndicatorEngine
from crowdflow_dna.indicators.schemas import EvidenceLevel, IndicatorState
from crowdflow_dna.indicators.validation_registry import (
    FORMULA_VERSIONS,
    clear_validation_registry_cache,
    load_validation_records,
)
from crowdflow_dna.measurement.engine import MeasurementEngine
from crowdflow_dna.measurement.region import PolygonRegion, RegionManager
from crowdflow_dna.measurement.schemas import FrameCountMeasurement, RegionMeasurement
from crowdflow_dna.schemas import TrackItem


def test_union_coverage_eliminates_overlap_double_counting() -> None:
    """Overlapping pedestrian boxes must not exceed 1.0 in geometric union coverage."""
    roi = PolygonRegion("roi", "Square", [(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)])
    mgr = RegionManager([roi])
    # Two identical overlapping 150x160 boxes inside 200x200 ROI (sum=48000 > 40000 -> 1.0 clipped, union=24000/40000=0.60)
    tracks = [
        TrackItem(track_id=1, bbox=(25.0, 20.0, 175.0, 180.0), centroid=(100.0, 100.0), velocity=(1.0, 0.0)),
        TrackItem(track_id=2, bbox=(25.0, 20.0, 175.0, 180.0), centroid=(100.0, 100.0), velocity=(1.0, 0.0)),
    ]
    res = mgr.measure_regions(tracks, total_frame_count=2, fps=10.0, velocity_valid_track_ids={1, 2})["roi"]
    assert res.bbox_coverage_proxy == pytest.approx(1.0, abs=1e-4)
    assert 0.55 <= res.bbox_union_coverage_proxy <= 0.65


def test_bidirectional_flow_axial_order_vs_polar_disorder() -> None:
    """Calm 50/50 opposing streams give low polar Phi (high disorder) but high nematic axial alignment."""
    roi = PolygonRegion("roi", "Corridor", [(0.0, 0.0), (800.0, 0.0), (800.0, 400.0), (0.0, 400.0)])
    mgr = RegionManager([roi])
    tracks = [
        TrackItem(1, (100, 100, 140, 200), (120, 150), (5.0, 0.0)),
        TrackItem(2, (200, 100, 240, 200), (220, 150), (5.0, 0.0)),
        TrackItem(3, (300, 220, 340, 320), (320, 270), (-5.0, 0.0)),
        TrackItem(4, (400, 220, 440, 320), (420, 270), (-5.0, 0.0)),
    ]
    rm = mgr.measure_regions(tracks, 4, fps=10.0, velocity_valid_track_ids={1, 2, 3, 4})["roi"]
    assert rm.flow_order_param == pytest.approx(0.0, abs=1e-4)
    assert rm.axial_order_param == pytest.approx(1.0, abs=1e-4)

    div_ind = MovementDivergenceIndicator()
    fc = FrameCountMeasurement(frame_index=1, timestamp_s=0.2, raw_detection_count=4, active_track_count=4, unique_ids_to_date=4)
    res = div_ind.evaluate("roi", fc, rm, None, None)
    assert "Polar Proxy" in res.name
    assert res.evidence["nematic_disorder"] == pytest.approx(0.0, abs=1e-4)
    assert res.evidence["disorder_index"] == pytest.approx(1.0, abs=1e-4)


def test_regional_accumulation_uses_region_slope_not_global_leakage() -> None:
    """CrowdAccumulationIndicator must read region-specific slope when region_id != 'global'."""
    r1 = PolygonRegion("left", "Left Zone", [(0, 0), (400, 0), (400, 400), (0, 400)])
    r2 = PolygonRegion("right", "Right Zone", [(400, 0), (800, 0), (800, 400), (400, 400)])
    m_eng = MeasurementEngine(fps=5.0, image_width=800, image_height=400, regions=[r1, r2], window_duration_s=2.0)
    i_eng = IndicatorEngine([CrowdAccumulationIndicator()])

    # Keep Left Zone empty while Right Zone ramps +1 ped per frame (5 ped/s > Critical 4.0)
    last_inds = []
    for f in range(10):
        tracks = [
            TrackItem(i + 1, (500 + i * 10, 150, 530 + i * 10, 250), (515 + i * 10, 200), (0.0, 0.0))
            for i in range(f + 1)
        ]
        cm, rm, dm, _, win = m_eng.process_frame(f, [], tracks, timestamp_s=f * 0.2, velocity_valid_track_ids=set())
        last_inds = i_eng.evaluate_frame(cm, rm, dm, win)

    by_reg = {ind.region_id: ind for ind in last_inds}
    assert by_reg["left"].value == pytest.approx(0.0, abs=1e-3)
    assert by_reg["left"].state == IndicatorState.NORMAL
    assert by_reg["right"].value > 4.0


def test_controlled_scenarios_all_run_deterministically_and_disjoin_splits() -> None:
    """All 9 controlled scenarios execute cleanly across dev/val/held_out without leakage."""
    for sc in ALL_CONTROLLED_SCENARIOS:
        s_dev = generate_controlled_scenario(sc, split="dev", duration_s=8.0)
        s_ho = generate_controlled_scenario(sc, split="held_out", duration_s=8.0)
        assert s_dev.seed != s_ho.seed
        assert len(s_dev.frames_tracks) == 80
        recs, _ = run_sequence_through_engines(s_dev)
        assert len(recs) == 80

    # Radial scenario distinguishes expansion (+) from contraction (-) spatial divergence
    rad = generate_controlled_scenario("radial_expansion_contraction", split="held_out", fps=10.0, duration_s=20.0)
    recs_r, _ = run_sequence_through_engines(rad)
    exp_div = float(np.mean([r["spatial_divergence_per_s"] for r in recs_r if 1.0 <= r["timestamp_s"] < 9.5]))
    con_div = float(np.mean([r["spatial_divergence_per_s"] for r in recs_r if 11.0 <= r["timestamp_s"] <= 19.5]))
    assert exp_div > 0.0
    assert con_div < 0.0


def test_sequence_partition_enforcement_rejects_cross_split_leakage() -> None:
    """Partition validator must reject held-out MOT20 sequences inside dev split."""
    enforce_sequence_partition(["MOT20-01"], "dev")
    enforce_sequence_partition(["MOT20-03", "MOT20-05"], "held_out")
    with pytest.raises(ValueError, match="Partition leakage violation"):
        enforce_sequence_partition(["MOT20-05"], "dev")


def test_unified_gt_loader_supports_mot20_and_pets3d_formats(tmp_path: Path) -> None:
    """Loader parses 9-col MOT20 (with distractors) and 10-col PETS2009 3D world coords."""
    mot_file = tmp_path / "mot20_gt.txt"
    mot_file.write_text("1,1,10,20,30,80,1,1,0.9\n1,2,50,20,30,80,1,7,0.9\n", encoding="utf-8")
    recs = load_gt_trajectories_unified(mot_file)
    assert len(recs) == 2
    assert recs[0].ignore is False
    assert recs[1].ignore is True

    pets_file = tmp_path / "pets_gt.txt"
    pets_file.write_text("1,9,499,158,31.03,75.17,1,-4.1554,-7.3591,0\n", encoding="utf-8")
    p_recs = load_gt_trajectories_unified(pets_file)
    assert len(p_recs) == 1
    assert p_recs[0].ignore is False
    assert p_recs[0].world_xy_m == pytest.approx((-4.1554, -7.3591))


def test_behavioral_annotation_protocol_agreement_and_pending_gate(tmp_path: Path) -> None:
    """Protocol computes Krippendorff alpha, weighted kappa, CSV roundtrip, and refuses fake consensus."""
    assert calculate_weighted_cohens_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)
    assert calculate_weighted_cohens_kappa([0, 1, 2, 3], [0, 1, 2, 2]) > 0.7

    alpha = calculate_krippendorffs_alpha([[0, 1, 2, 3], [0, 1, 2, 3], [0, None, 2, 3]], level_of_measurement="ordinal")
    assert alpha == pytest.approx(1.0)

    # Empty human package fails closed to PENDING_INDEPENDENT_HUMAN_ANNOTATIONS
    pkg = IndicatorAnnotationPackage(clips=build_default_clip_manifest())
    assert len(pkg.clips) == 5
    consensus = resolve_adjudicated_consensus(pkg.annotations)
    assert consensus["status"] == "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS"

    # CSV round-trip with valid rater rows & disagreement resolution
    a1 = IndicatorIntervalAnnotation(
        annotation_id="ann_1",
        sequence_id="MOT20-02",
        clip_id="MOT20-02_CLIP_01",
        indicator_id="IND_OCCUPANCY",
        rater_id="RATER_A",
        observable_behaviour="Dense queue formation",
        onset_time_s=0.0,
        end_time_s=5.0,
        severity=IndicatorSeverityLabel.HIGH,
        confidence=0.85,
    )
    a2 = a1.model_copy(update={"annotation_id": "ann_2", "rater_id": "RATER_B", "severity": IndicatorSeverityLabel.ELEVATED})
    csv_path = tmp_path / "ann.csv"
    export_annotations_csv([a1, a2], csv_path)
    reloaded = import_annotations_csv(csv_path)
    assert len(reloaded) == 2
    res = resolve_adjudicated_consensus(reloaded, adjudicator_id="EXPERT_1")
    assert res["status"] == "EVALUATED"
    assert len(res["disagreements"]) == 1


def test_calibration_checkpoint_split_and_out_of_hull_warning() -> None:
    """Calibration validation separates fit error from held-out checkpoints and detects extrapolation."""
    img_pts = [(0.0, 0.0), (200.0, 0.0), (200.0, 200.0), (0.0, 200.0)]
    wld_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    cal = MetricCalibrator(CalibrationConfig(enabled=True, image_points=img_pts, world_points_m=wld_pts))
    assert cal.H is not None
    chk = evaluate_checkpoint_accuracy(
        cal.H,
        checkpoint_img_pts=[(100.0, 100.0), (300.0, 300.0)],
        checkpoint_world_pts=[(5.0, 5.0), (15.0, 15.0)],
        calibration_hull_img_pts=img_pts,
    )
    assert chk["in_hull_count"] == 1
    assert chk["out_of_hull_count"] == 1
    assert chk["mean_error_m"] == pytest.approx(0.0, abs=1e-4)
    assert check_point_in_calibration_hull((100.0, 100.0), img_pts) is True
    assert check_point_in_calibration_hull((250.0, 100.0), img_pts) is False


def test_pets2009_real_3d_calibration_audit_if_present() -> None:
    """When local PETS2009 3D GT exists, empirical held-out checkpoint audit executes cleanly."""
    pets_gt = Path("data/raw/pets2009/gt/gt.txt")
    if not pets_gt.is_file():
        pytest.skip("Optional local PETS2009 gt.txt absent in CI environment.")
    rep = audit_pets2009_spatial_calibration(pets_gt)
    assert rep["independent_checkpoint_error"]["mean_error_m"] < 1.5
    assert rep["metric_velocity_validation_mps"]["speed_mae_mps"] < 0.5
    assert all(rep["degenerate_calibration_rejections"].values())


def test_scientific_evidence_registry_and_system_validation_endpoint() -> None:
    """Validation registry attaches versioned graduated evidence levels and exposes /system/validation API."""
    clear_validation_registry_cache()
    records = load_validation_records()
    assert set(records.keys()) == set(FORMULA_VERSIONS.keys())
    for rec in records.values():
        assert isinstance(rec.evidence_level, EvidenceLevel)
    assert records["IND_OCCUPANCY"].evidence_level == EvidenceLevel.REFERENCE_MEASUREMENT_EVALUATED
    assert records["IND_BOTTLENECK"].evidence_level == EvidenceLevel.CONTROLLED_SCENARIO_VERIFIED
    assert records["IND_FLOW_INSTABILITY"].evidence_level == EvidenceLevel.CONTROLLED_SCENARIO_VERIFIED
    assert records["IND_COMBINED_CONGESTION"].evidence_level == EvidenceLevel.UNVALIDATED_EXPERIMENTAL_HEURISTIC

    app = create_app()
    client = TestClient(app)
    resp = client.get("/system/validation")
    assert resp.status_code == 200
    body = resp.json()
    assert "indicator_validation_records" in body
    assert len(body["indicator_validation_records"]) == 8
    assert body["human_behavioural_validation_gate"]["status"] == "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS"


def test_union_coverage_used_by_indicators_with_legacy_fallback() -> None:
    """M6 indicators use union bbox coverage when provided and preserve fallback when omitted."""
    fc = FrameCountMeasurement(frame_index=1, timestamp_s=0.1, raw_detection_count=10, active_track_count=10, unique_ids_to_date=10)
    # 1. With overlap inflation: sum=0.70 (high under M5) while union=0.22 (normal under m6.union 0.28)
    rm_union = RegionMeasurement(
        region_id="r",
        region_name="ROI",
        pedestrian_count=10,
        occupancy_ratio=1.0,
        bbox_coverage_proxy=0.70,
        bbox_union_coverage_proxy=0.22,
        stagnant_ratio=0.80,
    )
    occ = HighOccupancyIndicator().evaluate("r", fc, rm_union, None, None)
    assert occ.value == pytest.approx(0.22, abs=1e-4)
    assert occ.state == IndicatorState.NORMAL
    assert occ.evidence["coverage_metric_source"] == "bbox_union_coverage_proxy"

    bn = PersistentBottleneckIndicator().evaluate("r", fc, rm_union, None, None)
    assert bn.value == pytest.approx(0.22 * 0.80, abs=1e-4)
    assert bn.state == IndicatorState.NORMAL

    comb = CombinedCongestionIndicator().evaluate("r", fc, rm_union, None, None)
    assert comb.evidence["coverage_metric_source"] == "bbox_union_coverage_proxy"

    # 2. Legacy caller omitting bbox_union_coverage_proxy falls back cleanly to sum coverage
    rm_legacy = RegionMeasurement(
        region_id="r",
        region_name="ROI",
        pedestrian_count=10,
        occupancy_ratio=1.0,
        bbox_coverage_proxy=0.70,
        stagnant_ratio=0.80,
    )
    occ_leg = HighOccupancyIndicator().evaluate("r", fc, rm_legacy, None, None)
    assert occ_leg.value == pytest.approx(0.70, abs=1e-4)
    assert occ_leg.evidence["coverage_metric_source"] == "bbox_coverage_proxy_fallback"


def test_stationary_jitter_does_not_hallucinate_counterflow() -> None:
    """Tiny oscillating stationary localization noise (<5 px/s) must emit zero directional counter-flow."""
    roi = PolygonRegion("roi", "Plaza", [(0, 0), (600, 0), (600, 400), (0, 400)])
    mgr = RegionManager([roi], velocity_ema_tau_s=0.25)
    # Slow jitter <= 2.5 px/s (below 5.0 px/s moving threshold) -> zero directional heading hallucination
    tracks = [
        TrackItem(1, (100, 100, 140, 200), (120, 150), (0.2, 0.0)),
        TrackItem(2, (200, 100, 240, 200), (220, 150), (0.2, 0.0)),
        TrackItem(3, (300, 100, 340, 200), (320, 150), (-0.15, 0.0)),
    ]
    rm = mgr.measure_regions(tracks, 3, fps=10.0, velocity_valid_track_ids={1, 2, 3})["roi"]
    assert rm.moving_track_count == 0
    assert rm.has_valid_directional_flow is False
    assert rm.counterflow_ratio == 0.0


def test_expanded_occupancy_congestion_and_blank_annotation_export(tmp_path: Path) -> None:
    """Positive & hard-negative scenarios exist for occupancy/congestion and export no-code reviewer sheets."""
    assert "dense_orderly_transit" in ALL_CONTROLLED_SCENARIOS
    assert "multi_factor_congestion_onset" in ALL_CONTROLLED_SCENARIOS

    sc_dense_ho = generate_controlled_scenario("dense_orderly_transit", split="held_out", duration_s=8.0)
    sc_dense_dev = generate_controlled_scenario("dense_orderly_transit", split="dev", duration_s=8.0)
    assert len(sc_dense_ho.frames_tracks[60]) != len(sc_dense_dev.frames_tracks[60])  # Distinct conditions across splits
    assert any(e.indicator_id == "IND_OCCUPANCY" and e.is_positive for e in sc_dense_ho.event_labels)
    assert any(e.indicator_id == "IND_COMBINED_CONGESTION" and not e.is_positive for e in sc_dense_ho.event_labels)

    sc_cong = generate_controlled_scenario("multi_factor_congestion_onset", split="held_out", duration_s=18.0)
    assert any(e.indicator_id == "IND_COMBINED_CONGESTION" and e.is_positive for e in sc_cong.event_labels)

    pkg = IndicatorAnnotationPackage(clips=build_default_clip_manifest())
    exported = export_blank_reviewer_templates(pkg, tmp_path / "ann")
    assert Path(exported["template_csv"]).is_file()
    assert Path(exported["blind_html_tool"]).is_file()
    assert len(exported["submission_templates"]) == 3
    for sub_csv in exported["submission_templates"]:
        assert import_annotations_csv(sub_csv) == []  # Blank templates contain zero pre-populated labels
