"""End-to-End Pipeline Integration Tests for CrowdDNA M3.

Validates the full perception-to-indicator pipeline:
Detections -> TwoStageByteTracker -> MeasurementEngine -> IndicatorEngine -> API DTOs.
Covers empty scenes, missing frames, uncalibrated feeds, stagnation, counterflow,
and failure propagation.
"""

from __future__ import annotations

import numpy as np

from crowdflow_dna.api.schemas.inference import (
    IndicatorDTO,
    RegionMeasurementDTO,
    TimelineEntryDTO,
)
from crowdflow_dna.indicators.engine import IndicatorEngine
from crowdflow_dna.indicators.schemas import IndicatorState
from crowdflow_dna.measurement import (
    MeasurementEngine,
    MeasurementStatus,
    PolygonRegion,
    VirtualCountingLine,
)
from crowdflow_dna.tracking.tracker import TwoStageByteTracker


def test_m3_end_to_end_pipeline_execution():
    # 1. Initialize complete pipeline components
    # Regions
    reg_corridor = PolygonRegion(
        region_id="corridor",
        name="Main Transit Corridor",
        polygon_points=[(50, 50), (450, 50), (450, 450), (50, 450)],
    )
    # Virtual Line
    line_mid = VirtualCountingLine(
        line_id="midline",
        name="Mid-Corridor Line",
        start_point=(250, 50),
        end_point=(250, 450),
    )

    measurement_engine = MeasurementEngine(
        fps=10.0,
        image_width=500,
        image_height=500,
        regions=[reg_corridor],
        virtual_lines=[line_mid],
        window_duration_s=1.0,  # 10 frames
    )
    indicator_engine = IndicatorEngine()
    tracker = TwoStageByteTracker(
        track_high_thresh=0.40,
        track_low_thresh=0.10,
        track_buffer=15,
        frame_rate=10,
    )

    timeline_dtos: list[TimelineEntryDTO] = []

    # 2. Simulate 20 frames with evolving crowd dynamics:
    # Frames 1-5: Low density, pedestrians moving west-to-east (cross line)
    # Frames 6-10: Stagnation & accumulation (pedestrians stop moving)
    # Frames 11-12: Dropped/missing frames
    # Frames 13-20: Opposing stream (counter-flow)
    for frame_idx in range(1, 21):
        t_s = frame_idx * 0.1
        is_missing = (frame_idx in (11, 12))

        if is_missing:
            raw_dets = []
            tracks = []
        else:
            # Generate synthetic detections
            if frame_idx <= 5:
                # 2 pedestrians moving smoothly across x=250 from x=225 to x=240
                x_pos = 225.0 + (frame_idx - 1) * 4.0
                raw_dets = [
                    (x_pos, 100.0, x_pos + 40.0, 160.0, 0.90, 0),
                    (x_pos + 5.0, 250.0, x_pos + 45.0, 310.0, 0.88, 0),
                ]
            elif 6 <= frame_idx <= 10:
                # 8 pedestrians stationary in corridor (stagnation)
                raw_dets = [
                    (150.0 + (i % 3) * 50.0, 100.0 + (i // 3) * 60.0,
                     190.0 + (i % 3) * 50.0, 160.0 + (i // 3) * 60.0, 0.92, 0)
                    for i in range(8)
                ]
            else:
                # 2 pedestrians: 1 moving East, 1 moving West (counterflow)
                raw_dets = [
                    (100.0 + (frame_idx - 13) * 3.0, 150.0, 140.0 + (frame_idx - 13) * 3.0, 210.0, 0.91, 0),
                    (400.0 - (frame_idx - 13) * 3.0, 250.0, 440.0 - (frame_idx - 13) * 3.0, 310.0, 0.89, 0),
                ]

            tracks = tracker.update(raw_dets)

        # 3. Process frame through MeasurementEngine
        count_m, reg_m, density_m, crossings, window_agg = measurement_engine.process_frame(
            frame_index=frame_idx,
            detections=raw_dets,
            tracks=tracks,
            timestamp_s=t_s,
            is_missing_frame=is_missing,
        )

        # 4. Evaluate through IndicatorEngine
        indicators = indicator_engine.evaluate_frame(
            frame_count=count_m,
            region_measurements=reg_m,
            density_measurement=density_m,
            window_aggregate=window_agg,
        )

        # 5. Convert to API DTOs
        reg_dtos = [
            RegionMeasurementDTO(
                region_id=rm.region_id,
                region_name=rm.region_name,
                pedestrian_count=rm.pedestrian_count,
                occupancy_ratio=rm.occupancy_ratio,
                bbox_coverage_proxy=rm.bbox_coverage_proxy,
                stagnant_ratio=rm.stagnant_ratio,
                counterflow_ratio=rm.counterflow_ratio,
                flow_order_param=rm.flow_order_param,
                mean_speed_px_s=rm.mean_speed_px_s,
                status=rm.status.value,
            )
            for rm in reg_m.values()
        ]

        ind_dtos = [
            IndicatorDTO(
                indicator_id=ind.indicator_id,
                name=ind.name,
                state=ind.state.value,
                value=ind.value,
                unit=ind.unit,
                region_id=ind.region_id,
                timestamp_s=ind.timestamp_s,
                window_duration_s=ind.window_duration_s,
                explanation=ind.explanation,
                confidence=ind.confidence,
                evidence=ind.evidence,
            )
            for ind in indicators
        ]

        entry_dto = TimelineEntryDTO(
            frame_index=frame_idx,
            predictions=[],
            status=count_m.status.value,
            pedestrian_count=count_m.raw_detection_count,
            active_tracks=count_m.active_track_count,
            unique_identities=count_m.unique_ids_to_date,
            bbox_coverage_proxy=density_m.global_bbox_coverage,
            density_mode=density_m.mode.value,
            region_measurements=reg_dtos,
            indicators=ind_dtos,
        )
        timeline_dtos.append(entry_dto)

    # 6. Comprehensive Pipeline Assertions
    assert len(timeline_dtos) == 20

    # Frames 1-5: Line crossings occurred
    line_m = measurement_engine.flow_analytics.get_line_measurements(duration_s=2.0)
    assert line_m["midline"].in_count >= 1

    # Frames 11-12: Missing frame status propagation
    f11 = timeline_dtos[10]
    assert f11.status == "MISSING_DATA"
    assert f11.pedestrian_count == 0

    # Indicators evaluated on frame 20
    f20_indicators = timeline_dtos[-1].indicators
    assert len(f20_indicators) >= 8
    # No indicator crashed or produced NaN
    for ind in f20_indicators:
        assert isinstance(ind.value, (int, float))
        assert not np.isnan(ind.value)
        assert len(ind.explanation) > 0


def test_empty_scene_handling():
    engine = MeasurementEngine(fps=10.0, image_width=640, image_height=480)
    count_m, reg_m, density_m, crossings, win_agg = engine.process_frame(
        frame_index=1,
        detections=[],
        tracks=[],
    )
    assert count_m.raw_detection_count == 0
    assert count_m.active_track_count == 0
    assert count_m.status == MeasurementStatus.VALID
    assert density_m.global_bbox_coverage == 0.0
    assert density_m.status == MeasurementStatus.CALIBRATION_REQUIRED


def test_failure_propagation_never_invents_measurements():
    engine = MeasurementEngine(fps=10.0, image_width=640, image_height=480)
    # Corrupt/missing frame
    count_m, reg_m, density_m, crossings, win_agg = engine.process_frame(
        frame_index=5,
        detections=[],
        tracks=[],
        is_missing_frame=True,
    )
    assert count_m.status == MeasurementStatus.MISSING_DATA
    assert count_m.quality_score == 0.0

    # Indicator must be INSUFFICIENT_DATA
    ind_engine = IndicatorEngine()
    indicators = ind_engine.evaluate_frame(
        frame_count=count_m,
        region_measurements=reg_m,
        density_measurement=density_m,
        window_aggregate=win_agg,
    )
    for ind in indicators:
        assert ind.state == IndicatorState.INSUFFICIENT_DATA


def test_production_crowdflow_pipeline_measurement_and_indicator_integration(tmp_path):
    """Verifies that the production CrowdFlowPipeline directly executes MeasurementEngine and IndicatorEngine."""
    import cv2
    from crowdflow_dna.api.services.inference_service import InferenceService
    from crowdflow_dna.pipeline import CrowdFlowPipeline

    # Create dummy video file
    video_path = tmp_path / "test_crowd.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (320, 240))
    for i in range(15):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        # Draw a synthetic pedestrian rectangle
        cv2.rectangle(frame, (50 + i * 2, 80), (80 + i * 2, 160), (255, 255, 255), -1)
        out.write(frame)
    out.release()

    pipeline = CrowdFlowPipeline()
    result = pipeline.run(str(video_path))

    # Verify pipeline result contains timeline with measurements and indicators
    assert len(result.timeline) > 0
    first_entry = result.timeline[0]
    assert hasattr(first_entry, "pedestrian_count")
    assert hasattr(first_entry, "active_tracks")
    assert hasattr(first_entry, "indicators")
    assert len(first_entry.indicators) >= 8

    # Convert through real InferenceService
    dto = InferenceService.convert_result_to_dto(result)
    assert len(dto.timeline) == len(result.timeline)
    dto_entry = dto.timeline[0]

    # Verify that genuine indicator DTOs are produced
    assert len(dto_entry.indicators) >= 8
    indicator_names = [ind.name for ind in dto_entry.indicators]
    assert "High Local Occupancy" in indicator_names
    assert "Sustained Movement Reduction" in indicator_names
    for ind in dto_entry.indicators:
        assert isinstance(ind.value, (int, float))
        assert ind.confidence >= 0.0
        assert len(ind.explanation) > 0
        assert isinstance(ind.evidence, dict)
