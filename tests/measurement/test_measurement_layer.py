"""Unit tests for CrowdDNA M3.4 Measurement Layer.

Tests pedestrian counting, region containment, density mode gating,
virtual counting lines, flow analytics, and temporal aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pytest

from crowdflow_dna.measurement import (
    DensityEstimator,
    DensityMode,
    FlowAnalytics,
    FrameCountMeasurement,
    MeasurementEngine,
    MeasurementStatus,
    PedestrianCounter,
    PolygonRegion,
    RegionManager,
    TemporalWindowAggregator,
    VirtualCountingLine,
)


@dataclass
class DummyTrack:
    track_id: int
    bbox: Tuple[float, float, float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)


def test_pedestrian_counter_basics():
    counter = PedestrianCounter(fps=25.0)

    # Frame 1: 3 detections, 2 active tracks (IDs 1, 2)
    dets_f1 = [
        (100.0, 100.0, 150.0, 200.0, 0.90, 0),
        (200.0, 100.0, 250.0, 200.0, 0.85, 0),
        (300.0, 100.0, 350.0, 200.0, 0.40, 1),  # class 1: vehicle, should be ignored
    ]
    tracks_f1 = [
        DummyTrack(track_id=1, bbox=(100.0, 100.0, 150.0, 200.0)),
        DummyTrack(track_id=2, bbox=(200.0, 100.0, 250.0, 200.0)),
    ]

    m1 = counter.count_frame(1, dets_f1, tracks_f1)
    assert m1.raw_detection_count == 2
    assert m1.active_track_count == 2
    assert m1.unique_ids_to_date == 2
    assert m1.status == MeasurementStatus.VALID
    assert m1.quality_score == pytest.approx(0.875, abs=0.01)

    # Frame 2: Track 2 disappeared, Track 3 appeared
    dets_f2 = [
        (105.0, 100.0, 155.0, 200.0, 0.92, 0),
        (500.0, 100.0, 550.0, 200.0, 0.88, 0),
    ]
    tracks_f2 = [
        DummyTrack(track_id=1, bbox=(105.0, 100.0, 155.0, 200.0)),
        DummyTrack(track_id=3, bbox=(500.0, 100.0, 550.0, 200.0)),
    ]
    m2 = counter.count_frame(2, dets_f2, tracks_f2)
    assert m2.raw_detection_count == 2
    assert m2.active_track_count == 2
    assert m2.unique_ids_to_date == 3  # IDs 1, 2, 3 seen so far

    # Frame 3: Missing frame
    m3 = counter.count_frame(3, [], [], is_missing_frame=True)
    assert m3.status == MeasurementStatus.MISSING_DATA
    assert m3.quality_score == 0.0
    assert m3.unique_ids_to_date == 3


def test_region_manager_containment_and_metrics():
    # Define a rectangular region from (100, 100) to (300, 300)
    region = PolygonRegion(
        region_id="reg_a",
        name="Lobby",
        polygon_points=[(100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)],
    )
    assert region.pixel_area == pytest.approx(40000.0, rel=1e-3)

    rm = RegionManager([region])

    # Track 1: feet at (150, 200) -> inside region
    # Track 2: feet at (500, 500) -> outside region
    tracks = [
        DummyTrack(track_id=10, bbox=(120.0, 100.0, 180.0, 200.0), velocity=(10.0, 0.0)),
        DummyTrack(track_id=20, bbox=(480.0, 400.0, 520.0, 500.0), velocity=(0.0, 5.0)),
    ]

    res = rm.measure_regions(tracks, total_frame_count=2)
    assert "reg_a" in res
    reg_m = res["reg_a"]
    assert reg_m.pedestrian_count == 1
    assert reg_m.pedestrian_ids == [10]
    assert reg_m.occupancy_ratio == 0.5
    # bbox area = 60 * 100 = 6000 px^2. Region area = 40000 px^2 -> coverage = 0.15
    assert reg_m.bbox_coverage_proxy == pytest.approx(0.15, abs=0.01)


def test_density_estimator_fail_closed_mode_b():
    # 1. Uncalibrated: Must return CALIBRATION_REQUIRED and None for physical density
    de_uncalibrated = DensityEstimator(image_width=1000, image_height=1000)
    tracks = [
        DummyTrack(track_id=1, bbox=(0, 0, 100, 100)),
        DummyTrack(track_id=2, bbox=(200, 200, 300, 300)),
    ]
    dm1 = de_uncalibrated.estimate_density(1, tracks)
    assert dm1.mode == DensityMode.IMAGE_PROXY
    assert dm1.status == MeasurementStatus.CALIBRATION_REQUIRED
    assert dm1.physical_density_m2 is None
    assert dm1.global_bbox_coverage == pytest.approx(0.02, abs=0.005)

    # 2. Calibrated: Valid homography and area
    de_calibrated = DensityEstimator(
        image_width=1000,
        image_height=1000,
        calibrated_homography=np.eye(3),
        calibrated_area_m2=50.0,
        calibration_provenance="Survey 2026-Test",
    )
    dm2 = de_calibrated.estimate_density(1, tracks)
    assert dm2.mode == DensityMode.PHYSICAL
    assert dm2.status == MeasurementStatus.VALID
    # 2 pedestrians / 50 m^2 = 0.04 ped/m^2
    assert dm2.physical_density_m2 == pytest.approx(0.04, abs=0.001)
    assert dm2.error_bounds_m2 is not None


def test_flow_virtual_line_crossing():
    # Vertical line along x=100 from y=0 to y=200
    line = VirtualCountingLine(
        line_id="line_v",
        name="Corridor Gate",
        start_point=(100.0, 0.0),
        end_point=(100.0, 200.0),
    )
    flow = FlowAnalytics(fps=10.0, virtual_lines=[line])

    # Pedestrian 1 crosses left to right: (80, 50) -> (120, 50)
    trk_f1 = [DummyTrack(track_id=1, bbox=(70.0, 30.0, 90.0, 50.0))]  # feet at (80, 50)
    flow.update_frame(1, trk_f1, timestamp_s=0.1)

    trk_f2 = [DummyTrack(track_id=1, bbox=(110.0, 30.0, 130.0, 50.0))]  # feet at (120, 50)
    events = flow.update_frame(2, trk_f2, timestamp_s=0.2)

    assert len(events) == 1
    ev = events[0]
    assert ev.track_id == 1
    assert ev.line_id == "line_v"
    assert ev.direction == 1  # Forward crossing

    m = line.get_measurement(time_window_s=1.0)
    assert m.in_count == 1
    assert m.out_count == 0
    assert m.net_flow == 1


def test_temporal_window_aggregator_missing_data_propagation():
    agg = TemporalWindowAggregator(window_duration_s=1.0, fps=10.0, min_observations_ratio=0.50)
    # Expected frames = 10. Required >= 5.

    # Provide only 3 valid frames and 7 missing frames
    frames = []
    for i in range(1, 11):
        is_miss = i > 3
        frames.append(
            FrameCountMeasurement(
                frame_index=i,
                timestamp_s=i * 0.1,
                raw_detection_count=5 if not is_miss else 0,
                active_track_count=5 if not is_miss else 0,
                unique_ids_to_date=5,
                status=MeasurementStatus.MISSING_DATA if is_miss else MeasurementStatus.VALID,
            )
        )

    res = agg.aggregate_window(frames)
    # Since only 3/10 frames were valid (< 5), status must be INSUFFICIENT_DATA
    assert res.status == MeasurementStatus.INSUFFICIENT_DATA
    assert res.total_frames_observed == 3
    assert res.expected_frames == 10
    # Mean count should only average the 3 valid frames (5.0), NEVER treat missing as 0
    assert res.mean_count == 5.0


def test_measurement_engine_integration():
    engine = MeasurementEngine(
        fps=10.0,
        image_width=640,
        image_height=480,
        window_duration_s=0.5,  # 5 frames
    )

    for f in range(1, 6):
        dets = [(50.0, 50.0, 100.0, 150.0, 0.90, 0)]
        tracks = [DummyTrack(track_id=1, bbox=(50.0, 50.0, 100.0, 150.0), velocity=(2.0, 1.0))]
        count_m, reg_m, density_m, crossings, window_agg = engine.process_frame(
            frame_index=f,
            detections=dets,
            tracks=tracks,
        )
        assert count_m.active_track_count == 1
        assert density_m.mode == DensityMode.IMAGE_PROXY
        assert density_m.status == MeasurementStatus.CALIBRATION_REQUIRED

    # Window aggregate should now be available
    assert window_agg is not None
    assert window_agg.status == MeasurementStatus.VALID
    assert window_agg.mean_count == 1.0


def test_gated_hybrid_count_sparse_vs_dense():
    from crowdflow_dna.measurement.counter import compute_gated_hybrid_count

    dets = [
        (0.0, 0.0, 50.0, 100.0, 0.90, 0),    # Matched to track 1
        (100.0, 0.0, 150.0, 100.0, 0.50, 0),  # Unmatched high-conf orphan
        (200.0, 0.0, 250.0, 100.0, 0.25, 0),  # Below orphan_conf_thresh
    ]
    tracks = [DummyTrack(track_id=1, bbox=(1.0, 1.0, 49.0, 99.0))]

    # Sparse scene (coverage below gate 0.10): strictly track count, 0 orphans added
    c_sparse, o_sparse = compute_gated_hybrid_count(dets, tracks, bbox_coverage_proxy=0.05)
    assert c_sparse == 1
    assert o_sparse == 0

    # Dense scene (coverage >= 0.10): adds 1 unmatched high-conf orphan without double counting
    c_dense, o_dense = compute_gated_hybrid_count(dets, tracks, bbox_coverage_proxy=0.15)
    assert c_dense == 2
    assert o_dense == 1

