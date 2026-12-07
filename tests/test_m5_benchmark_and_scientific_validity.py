"""Comprehensive regression tests for CrowdDNA M5 accuracy, calibration gating, and benchmark tooling."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pytest

from crowdflow_dna.api.app import create_app
from crowdflow_dna.api.jobs.manager import JobManager, reset_job_manager, set_job_manager
from crowdflow_dna.api.services.inference_service import set_inference_service
from crowdflow_dna.api.schemas.inference import (
    CalibrationStatusDTO,
    InferenceResultDTO,
    RiskPredictionDTO,
    TimelineEntryDTO,
    VideoMetadataDTO,
)
from crowdflow_dna.benchmark.metrics import compute_counting_metrics, export_mot_predictions
from crowdflow_dna.benchmark.mot_loader import (
    build_sampled_frame_mappings,
    load_mot_ground_truth,
    validate_frame_alignment,
)
from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.errors import ModelInferenceError
from crowdflow_dna.evaluation.perception import DetectionRecord
from crowdflow_dna.indicators.definitions import (
    CombinedCongestionIndicator,
    CounterFlowIndicator,
    MovementDivergenceIndicator,
    MovementReductionIndicator,
)
from crowdflow_dna.indicators.schemas import IndicatorState
from crowdflow_dna.measurement.counter import recommend_counting_mode
from crowdflow_dna.measurement.region import PolygonRegion, RegionManager
from crowdflow_dna.measurement.schemas import (
    FrameCountMeasurement,
    MeasurementStatus,
    WindowAggregateMeasurement,
)
from crowdflow_dna.rendering.video_renderer import FrameAnnotator
from crowdflow_dna.schemas import (
    PredictionScope,
    PredictionStatus,
    RiskPrediction,
    TrackItem,
)
from crowdflow_dna.tracking.tracker import BoTSORTTracker, ByteTracker, TwoStageByteTracker


def test_mot_gt_filtering_excludes_distractors_and_low_visibility(tmp_path: Path) -> None:
    """MOT loader must mark non-pedestrian distractor classes and low-visibility boxes as ignore."""
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text(
        "\n".join(
            [
                "1,1,10,20,30,80,1,1,0.90",   # valid pedestrian
                "1,2,50,20,30,80,1,7,0.95",   # static person (distractor class 7 -> ignore)
                "1,3,90,20,30,80,1,2,0.95",   # person on vehicle (class 2 -> ignore)
                "1,4,130,20,30,80,1,8,0.95",  # distractor (class 8 -> ignore)
                "1,5,170,20,30,80,1,12,0.95", # reflection (class 12 -> ignore)
                "1,6,210,20,30,80,0,1,0.95",  # consider=0 -> ignore
                "1,7,250,20,30,80,1,1,0.10",  # below min_visibility=0.25 -> ignore
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_mot_ground_truth(gt_file, min_visibility=0.25)
    assert len(records) == 7
    active = [r for r in records if not r.ignore]
    ignored = [r for r in records if r.ignore]
    assert len(active) == 1
    assert active[0].track_id == 1
    assert len(ignored) == 6


def test_sampled_frame_mapping_exact_for_non_divisible_sequence() -> None:
    """Sampling must map 429 frames @ 25 FPS to exact source frames and 0.0..17.0s timestamps."""
    m5 = build_sampled_frame_mappings(total_source_frames=429, source_fps=25.0, sample_rate=5)
    assert len(m5) == 86
    assert m5[0].processed_frame_index == 0
    assert m5[0].source_frame_index == 1
    assert m5[0].timestamp_s == 0.0
    assert m5[-1].processed_frame_index == 85
    assert m5[-1].source_frame_index == 426
    assert m5[-1].timestamp_s == pytest.approx(17.0, abs=1e-6)

    m3 = build_sampled_frame_mappings(total_source_frames=429, source_fps=25.0, sample_rate=3)
    assert len(m3) == 143
    assert m3[-1].source_frame_index == 427
    assert m3[-1].timestamp_s == pytest.approx(17.04, abs=1e-6)


def test_validate_frame_alignment_rejects_mismatch() -> None:
    """Frame alignment checker must fail cleanly on empty mappings or out-of-set predictions."""
    with pytest.raises(ValueError, match="empty"):
        validate_frame_alignment([], [], {1})

    mappings = build_sampled_frame_mappings(total_source_frames=10, source_fps=25.0, sample_rate=5)
    with pytest.raises(ValueError, match="unaligned"):
        validate_frame_alignment(mappings, [1, 2], {1, 6})

    with pytest.raises(ValueError, match="zero sampled frames"):
        validate_frame_alignment(mappings, [1, 6], {2, 3})

    validate_frame_alignment(mappings, [1, 6], {1, 6})


def test_counting_metrics_and_mot_export(tmp_path: Path) -> None:
    """Counting metrics must omit zero-GT frames from MAPE and write 10-column MOT files."""
    rows = [
        (1, 0, 0.0, 10, 8.0),
        (6, 1, 0.2, 0, 1.0),
        (11, 2, 0.4, 20, 20.0),
    ]
    metrics, per_frame = compute_counting_metrics(rows)
    assert metrics.num_frames == 3
    assert metrics.mape_valid_frames == 2
    assert metrics.mae == pytest.approx((2.0 + 1.0 + 0.0) / 3.0, abs=1e-3)
    assert metrics.mape == pytest.approx(10.0, abs=1e-3)
    assert metrics.exact_count_frame_pct == pytest.approx(33.3333, abs=1e-2)
    assert len(per_frame) == 3

    mot_out = tmp_path / "preds.txt"
    export_mot_predictions(
        [DetectionRecord(frame_index=6, bbox=(10.0, 20.0, 40.0, 100.0), confidence=0.875, track_id=3)],
        mot_out,
    )
    content = mot_out.read_text(encoding="utf-8").strip()
    assert content == "6,3,10.00,20.00,30.00,80.00,0.8750,-1,-1,-1"


def test_trackers_motion_history_and_scipy_lap_fallback() -> None:
    """Trackers must distinguish first-frame zero velocity and survive missing lap C-extension."""
    import sys

    from crowdflow_dna.tracking.tracker import _ensure_lap_module

    real_import = builtins.__import__
    saved_lap = sys.modules.pop("lap", None)

    def _mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "lap":
            raise ImportError("simulated missing lap")
        return real_import(name, *args, **kwargs)

    try:
        with patch("builtins.__import__", side_effect=_mock_import):
            _ensure_lap_module()
            assert "lap" in sys.modules
            cost_val, row_to_col, col_to_row = sys.modules["lap"].lapjv(
                np.array([[1.0, 100.0], [100.0, 2.0]], dtype=np.float64),
                extend_cost=True,
            )
            assert cost_val == pytest.approx(3.0, abs=1e-6)
            assert row_to_col.tolist() == [0, 1]
            assert col_to_row.tolist() == [0, 1]
    finally:
        sys.modules.pop("lap", None)
        if saved_lap is not None:
            sys.modules["lap"] = saved_lap

    t_two = TwoStageByteTracker(track_high_thresh=0.2, track_low_thresh=0.1, new_track_thresh=0.2)
    tracks0 = t_two.update([(100.0, 100.0, 140.0, 220.0, 0.9, 0)])
    assert len(tracks0) == 1
    assert t_two.has_motion_history(tracks0[0].track_id) is False
    tracks1 = t_two.update([(106.0, 100.0, 146.0, 220.0, 0.9, 0)])
    assert len(tracks1) == 1
    assert t_two.has_motion_history(tracks1[0].track_id) is True

    bt = ByteTracker()
    bt0 = bt.update([(100.0, 100.0, 140.0, 220.0, 0.9, 0)])
    assert bt.has_motion_history(bt0[0].track_id) is False
    bt1 = bt.update([(105.0, 100.0, 145.0, 220.0, 0.9, 0)])
    assert bt.has_motion_history(bt1[0].track_id) is True

    bot = BoTSORTTracker(track_buffer=15, track_high_thresh=0.2, track_low_thresh=0.1, new_track_thresh=0.2)
    b0 = bot.update([(100.0, 100.0, 140.0, 220.0, 0.9, 0)])
    assert len(b0) == 1
    assert bot.has_motion_history(b0[0].track_id) is False
    b1 = bot.update([(108.0, 100.0, 148.0, 220.0, 0.9, 0)])
    assert len(b1) == 1
    assert bot.has_motion_history(b1[0].track_id) is True
    # 1-frame missed detection should not destroy the buffered track on immediate reappearance
    _ = bot.update([])
    b3 = bot.update([(124.0, 100.0, 164.0, 220.0, 0.9, 0)])
    assert len(b3) == 1
    assert b3[0].track_id == b0[0].track_id


def test_region_and_indicators_prevent_frame0_false_alarms() -> None:
    """Uninitialized zero velocity must never trigger stagnation or divergence alerts on frame 0."""
    poly = PolygonRegion(
        region_id="global_scene",
        name="Full",
        polygon_points=[(0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)],
    )
    rm = RegionManager([poly])
    t0 = [
        TrackItem(track_id=1, bbox=(100.0, 100.0, 140.0, 200.0), centroid=(120.0, 150.0), velocity=(0.0, 0.0)),
        TrackItem(track_id=2, bbox=(200.0, 100.0, 240.0, 200.0), centroid=(220.0, 150.0), velocity=(0.0, 0.0)),
    ]
    res0 = rm.measure_regions(t0, total_frame_count=2, fps=8.33, velocity_valid_track_ids=set())
    reg0 = res0["global_scene"]
    assert reg0.has_valid_kinematics is False
    assert reg0.has_valid_directional_flow is False
    assert reg0.stagnant_ratio == 0.0

    fc = FrameCountMeasurement(
        frame_index=0,
        timestamp_s=0.0,
        raw_detection_count=2,
        active_track_count=2,
        unique_ids_to_date=2,
        status=MeasurementStatus.VALID,
    )
    win_insufficient = WindowAggregateMeasurement(
        start_frame=0,
        end_frame=0,
        start_time_s=0.0,
        end_time_s=0.0,
        duration_s=3.0,
        total_frames_observed=1,
        expected_frames=25,
        status=MeasurementStatus.INSUFFICIENT_DATA,
        mean_count=2.0,
        max_count=2,
        min_count=2,
        count_trend_slope=0.0,
        mean_speed_px_s=0.0,
        speed_variance_px_s=0.0,
        mean_flow_order_param=0.0,
        mean_stagnant_ratio=0.0,
        mean_counterflow_ratio=0.0,
    )

    for ind_cls in (MovementReductionIndicator, CounterFlowIndicator, MovementDivergenceIndicator):
        ind_res = ind_cls().evaluate("global_scene", fc, reg0, None, win_insufficient)
        assert ind_res.state == IndicatorState.INSUFFICIENT_DATA
        assert ind_res.confidence == 0.0
        assert ind_res.confidence_semantics == "UNAVAILABLE"

    comb = CombinedCongestionIndicator().evaluate("global_scene", fc, reg0, None, win_insufficient)
    assert comb.state == IndicatorState.INSUFFICIENT_DATA


def test_mode_recommendation_logic() -> None:
    """Dense scenes should recommend hybrid when CSRNet is ready, while sparse uses discrete."""
    mode_sparse, _ = recommend_counting_mode(bbox_coverage_proxy=0.02, active_track_count=6, density_model_ready=True)
    mode_dense, _ = recommend_counting_mode(bbox_coverage_proxy=0.14, active_track_count=40, density_model_ready=True)
    mode_unloaded, _ = recommend_counting_mode(bbox_coverage_proxy=0.14, active_track_count=40, density_model_ready=False)
    assert mode_sparse == "discrete_tracking"
    assert mode_dense == "hybrid"
    assert mode_unloaded == "discrete_tracking"


def test_frame_annotator_never_draws_safe_on_calibration_required() -> None:
    """Video frame overlay must draw neutral track styling instead of 'Safe 0.85' when gated."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    annotator = FrameAnnotator()
    trk = TrackItem(
        track_id=1,
        bbox=(40.0, 40.0, 100.0, 180.0),
        centroid=(70.0, 110.0),
        velocity=(0.0, 0.0),
    )
    pred = RiskPrediction(
        region_id=0,
        label="Safe",
        confidence=0.85,
        status=PredictionStatus.CALIBRATION_REQUIRED,
        scope=PredictionScope.SCENE,
    )
    out_gated = annotator.annotate(frame, [trk], [pred])
    out_neutral = annotator.annotate(frame, [trk], [])
    assert out_gated.shape == frame.shape
    assert np.array_equal(out_gated, out_neutral)


def test_api_timestamps_calibration_gating_and_mot_export(tmp_path: Path) -> None:
    """CSV export must use exact timestamp_s, gate CALIBRATION_REQUIRED labels, and serve MOT txt."""
    reset_job_manager()
    set_inference_service(None)

    mgr = JobManager(max_workers=1, storage_dir=tmp_path)
    set_job_manager(mgr)
    app = create_app()
    client = TestClient(app)

    result_dto = InferenceResultDTO(
        output_video_path=None,
        calibration=CalibrationStatusDTO(is_calibrated=False),
        metadata=VideoMetadataDTO(
            fps=25.0,
            width=1920,
            height=1080,
            frame_count=429,
            duration_seconds=17.16,
            sample_rate=5,
            effective_fps=5.0,
            analyzed_frames=86,
            detector_model="yolov8s.pt",
            detector_imgsz=1600,
            detector_conf=0.12,
            tracker_type="botsort",
        ),
        timeline=[
            TimelineEntryDTO(
                frame_index=85,
                source_frame_index=425,
                timestamp_s=17.0,
                status="CALIBRATION_REQUIRED",
                scope="SCENE",
                pedestrian_count=42,
                active_tracks=42,
                unique_identities=95,
                predictions=[
                    RiskPredictionDTO(
                        region_id=0,
                        label="CALIBRATION_REQUIRED",
                        confidence=0.0,
                        status="CALIBRATION_REQUIRED",
                        scope="SCENE",
                    )
                ],
            )
        ],
        mot_predictions=[
            {"frame": 1, "track_id": 1, "x": 10.0, "y": 20.0, "w": 30.0, "h": 90.0, "conf": 0.9},
            {"frame": 426, "track_id": 2, "x": 50.0, "y": 40.0, "w": 32.0, "h": 88.0, "conf": 0.8},
        ],
    )

    resp = mgr.submit_job(
        video_path="mot20_01.mp4",
        task_fn=lambda **kw: result_dto,
    )
    job_id = resp.job_id

    # Wait briefly for worker completion
    for _ in range(40):
        cur = mgr.get_job(job_id)
        if cur.status.value == "completed":
            break
        import time

        time.sleep(0.05)

    csv_resp = client.get(f"/jobs/{job_id}/export/csv")
    assert csv_resp.status_code == 200
    csv_lines = csv_resp.text.strip().splitlines()
    assert len(csv_lines) == 2
    assert "17.0" in csv_lines[1]
    assert "CALIBRATION_REQUIRED" in csv_lines[1]
    assert ",Safe," not in csv_lines[1]

    mot_resp = client.get(f"/jobs/{job_id}/export/mot")
    assert mot_resp.status_code == 200
    mot_lines = mot_resp.text.strip().splitlines()
    assert mot_lines == [
        "1,1,10.00,20.00,30.00,90.00,0.9000,-1,-1,-1",
        "426,2,50.00,40.00,32.00,88.00,0.8000,-1,-1,-1",
    ]
    assert result_dto.has_mot_predictions is True
    assert client.get("/jobs/does-not-exist/export/mot").status_code == 404

    reset_job_manager()
    set_inference_service(None)
    mgr.shutdown()


def test_sampling_intervals_and_short_clips_sync() -> None:
    """Sampling rates 1, 2, 3, and 5 must stay synchronized on short and non-divisible sequences."""
    for sr in (1, 2, 3, 5):
        m_full = build_sampled_frame_mappings(total_source_frames=429, source_fps=25.0, sample_rate=sr)
        expected_zeros = list(range(0, 429, sr))
        assert [m.source_frame_zero_based for m in m_full] == expected_zeros
        assert [m.source_frame_index for m in m_full] == [z + 1 for z in expected_zeros]
        assert m_full[-1].timestamp_s == pytest.approx(expected_zeros[-1] / 25.0, abs=1e-6)

        m_short = build_sampled_frame_mappings(total_source_frames=5, source_fps=25.0, sample_rate=sr)
        assert [m.source_frame_index for m in m_short] == [z + 1 for z in range(0, 5, sr)]


def test_historical_job_backward_compatibility_and_gating(tmp_path: Path) -> None:
    """Pre-M5 persisted jobs without MOT tracks or source timestamps must load and gate cleanly."""
    legacy_id = "legacy-m4-compat-0001"
    job_dir = tmp_path / legacy_id
    job_dir.mkdir(parents=True, exist_ok=True)
    legacy_payload = {
        "job_id": legacy_id,
        "status": "completed",
        "created_at": "2026-12-01T00:00:00Z",
        "source_filename": "legacy_m4.mp4",
        "counting_mode": "discrete_tracking",
        "result": {
            "output_video_path": None,
            "calibration": {"is_calibrated": False, "calibration_method": "uncalibrated"},
            "metadata": {"fps": 25.0, "width": 1920, "height": 1080, "frame_count": 429, "duration_seconds": 17.16, "sample_rate": 5},
            "timeline": [
                {
                    "frame_index": 85,
                    "status": "CALIBRATION_REQUIRED",
                    "scope": "SCENE",
                    "pedestrian_count": 11,
                    "active_tracks": 11,
                    "unique_identities": 196,
                    "predictions": [
                        {"region_id": 0, "label": "Safe", "confidence": 0.85, "status": "CALIBRATION_REQUIRED", "scope": "SCENE"}
                    ],
                }
            ],
        },
    }
    import json

    (job_dir / "job.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

    reset_job_manager()
    set_inference_service(None)
    mgr = JobManager(max_workers=1, storage_dir=tmp_path)
    set_job_manager(mgr)
    app = create_app()
    client = TestClient(app)

    jr = client.get(f"/jobs/{legacy_id}")
    assert jr.status_code == 200
    data = jr.json()
    assert data["result"]["has_mot_predictions"] is False
    assert data["result"]["metadata"].get("detector_model") is None

    csv_r = client.get(f"/jobs/{legacy_id}/export/csv")
    assert csv_r.status_code == 200
    last_row = csv_r.text.strip().splitlines()[-1]
    assert ",17.0," in last_row
    assert ",CALIBRATION_REQUIRED,," in last_row
    assert ",Safe," not in last_row

    assert client.get(f"/jobs/{legacy_id}/export/mot").status_code == 404

    reset_job_manager()
    set_inference_service(None)
    mgr.shutdown()


def test_detector_corrupt_missing_raises_cleanly(tmp_path: Path) -> None:
    """Missing and corrupt checkpoints must raise ModelInferenceError cleanly without silent dummy fallback."""
    corrupt = tmp_path / "bad_weights.pt"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(ModelInferenceError):
        Yolov8Detector(model_path=str(corrupt), device="cpu")

    missing = tmp_path / "subdir" / "missing_weights.pt"
    with pytest.raises(ModelInferenceError):
        Yolov8Detector(model_path=str(missing), device="cpu")


def test_timeline_dto_counting_field_descriptions_unambiguous() -> None:
    """TimelineEntryDTO metadata descriptions must clearly distinguish raw, tracked, density, hybrid, and ID counts."""
    fields = TimelineEntryDTO.model_fields
    assert "raw" in (fields["pedestrian_count"].description or "").lower()
    assert "persistent" in (fields["active_tracks"].description or "").lower()
    assert "cumulative" in (fields["unique_identities"].description or "").lower()
    assert "csrnet" in (fields["density_map_count"].description or "").lower()
    assert "mode-selected" in (fields["density_assisted_count"].description or "").lower()
    assert "STANDALONE_DENSITY" in (fields["estimation_method"].description or "")


def test_source_video_retained_separately_and_temp_cleaned(tmp_path: Path) -> None:
    """Completed jobs must retain unannotated source video for Canvas playback while still cleaning temp uploads."""
    import time

    reset_job_manager()
    set_inference_service(None)

    storage_dir = tmp_path / "jobs"
    temp_dir = tmp_path / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    src_upload = temp_dir / "temp_source_clip.mp4"
    src_upload.write_bytes(b"clean-unannotated-mp4-bytes")
    ann_out = tmp_path / "out_annotated.mp4"
    ann_out.write_bytes(b"annotated-mp4-bytes")

    mgr = JobManager(max_workers=1, storage_dir=storage_dir)
    set_job_manager(mgr)
    app = create_app()
    client = TestClient(app)

    result_dto = InferenceResultDTO(
        output_video_path=str(ann_out),
        calibration=CalibrationStatusDTO(is_calibrated=False),
        metadata=VideoMetadataDTO(
            fps=25.0,
            width=1654,
            height=1080,
            frame_count=3,
            duration_seconds=0.12,
            sample_rate=1,
        ),
        timeline=[TimelineEntryDTO(frame_index=0, predictions=[])],
    )

    resp = mgr.submit_job(
        video_path=src_upload,
        temp_files=[src_upload],
        task_fn=lambda **kw: result_dto,
    )
    job_id = resp.job_id

    # The worker publishes completion before its final temporary-file cleanup.
    for _ in range(40):
        cur = mgr.get_job(job_id)
        if cur is not None and cur.status.value == "completed" and not src_upload.exists():
            break
        time.sleep(0.05)

    assert not src_upload.exists()
    jr = client.get(f"/jobs/{job_id}")
    assert jr.status_code == 200
    payload = jr.json()
    assert payload["result"]["has_source_video"] is True

    src_resp = client.get(f"/jobs/{job_id}/video/source")
    assert src_resp.status_code == 200
    assert src_resp.content == b"clean-unannotated-mp4-bytes"

    ann_resp = client.get(f"/jobs/{job_id}/video")
    assert ann_resp.status_code == 200
    assert ann_resp.content == b"annotated-mp4-bytes"

    assert client.get("/jobs/nonexistent/video/source").status_code == 404

    reset_job_manager()
    set_inference_service(None)
    mgr.shutdown()
