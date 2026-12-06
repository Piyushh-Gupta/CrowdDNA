"""Targeted regression tests for CrowdDNA Milestone M3 forensic audit remediation."""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from crowdflow_dna.calibration import CalibrationConfig, MetricCalibrator
from crowdflow_dna.dataset.registry import DatasetRegistry
from crowdflow_dna.evaluation.statistical_tests import BlockBootstrapper
from crowdflow_dna.features.feature_extractor import CrowdFeatureExtractor
from crowdflow_dna.pipeline import CrowdFlowPipeline, PipelineResult
from crowdflow_dna.schemas import (
    CalibrationStatus,
    ModelInfo,
    PredictionStatus,
    TrackItem,
)
from crowdflow_dna.api.services.inference_service import InferenceService


def test_calibrated_area_calculation_and_feature_extractor() -> None:
    """Verify calibrated area is calculated from surveyed polygon rather than fixed 100m^2."""
    # 20m x 15m rectangle = 300 m^2
    image_pts = [(0.0, 0.0), (640.0, 0.0), (640.0, 480.0), (0.0, 480.0)]
    world_pts = [(0.0, 0.0), (20.0, 0.0), (20.0, 15.0), (0.0, 15.0)]

    cfg = CalibrationConfig(enabled=True, image_points=image_pts, world_points_m=world_pts)
    calibrator = MetricCalibrator(cfg)

    assert calibrator.is_calibrated is True
    assert calibrator.calibrated_area_m2 is not None
    assert abs(calibrator.calibrated_area_m2 - 300.0) < 1e-3

    # Extractor using calibrated area
    extractor = CrowdFeatureExtractor(measurement_area_m2=calibrator.calibrated_area_m2)
    assert abs(extractor.measurement_area_m2 - 300.0) < 1e-3

    # 30 pedestrians in 300 m^2 -> 0.10 ped/m^2
    pos_win = [np.zeros((30, 2), dtype=np.float32) for _ in range(5)]
    vel_win = [np.ones((30, 2), dtype=np.float32) for _ in range(5)]
    features = extractor.extract_from_window(pos_win, vel_win, is_metric_calibrated=True)

    assert abs(features.estimated_density_m2 - 0.10) < 1e-4


def test_uncalibrated_footage_cannot_produce_physical_density() -> None:
    """Uncalibrated footage must set estimated_density_m2 to 0.0, preventing fake ped/m^2."""
    extractor = CrowdFeatureExtractor(measurement_area_m2=100.0)
    pos_win = [np.zeros((50, 2), dtype=np.float32) for _ in range(5)]
    vel_win = [np.ones((50, 2), dtype=np.float32) for _ in range(5)]

    # In uncalibrated mode
    features = extractor.extract_from_window(pos_win, vel_win, is_metric_calibrated=False)
    assert features.estimated_density_m2 == 0.0
    assert features.mean_pedestrian_count == 50.0


def test_bootstrap_resamples_probabilities_in_lockstep() -> None:
    """Verify Expected Calibration Error bootstrap resamples probabilities in lockstep with targets."""
    bootstrapper = BlockBootstrapper(block_size=5, n_bootstraps=50, random_seed=42)

    # 40 samples, 2 classes
    y_true = np.array([0, 1] * 20)
    y_pred = y_true.copy()
    y_prob = np.zeros((40, 2), dtype=np.float32)
    for i, t in enumerate(y_true):
        y_prob[i, t] = 0.95
        y_prob[i, 1 - t] = 0.05

    results = bootstrapper.evaluate_standard_suite(y_true, y_pred, y_prob=y_prob)

    assert "ece" in results
    ece_res = results["ece"]
    assert ece_res.point_estimate is not None
    assert ece_res.ci_lower <= ece_res.point_estimate <= ece_res.ci_upper


def test_empty_archive_and_unverified_hash_rejected() -> None:
    """Verify 0-byte archives and unverified hash placeholders are rejected by DatasetRegistry."""
    registry = DatasetRegistry(include_defaults=True)

    with tempfile.NamedTemporaryFile("wb", delete=False) as tf:
        temp_path = Path(tf.name)

    try:
        # File is 0 bytes
        assert temp_path.stat().st_size == 0
        # Verification must fail and reject 0-byte file
        assert registry.verify_archive("pets2009", temp_path) is False

        # Write dummy bytes
        temp_path.write_bytes(b"non-empty dummy data")
        # mot20 has unverified hash placeholder -> must reject verification
        assert registry.verify_archive("mot20", temp_path) is False
    finally:
        if temp_path.exists():
            temp_path.unlink()


def test_pipeline_result_propagates_model_info_and_calibration() -> None:
    """Verify model_info and calibration status are propagated through PipelineResult and DTOs."""
    model_info = ModelInfo(
        name="HistGradientBoosting",
        version="m3_hgb_v1",
        tier=2,
        backend="HistGradientBoosting",
        is_calibrated=True,
    )
    calibration = CalibrationStatus(
        is_calibrated=True,
        calibrated_area_m2=150.0,
        reprojection_error_m=0.045,
        calibration_method="dlt_svd",
    )

    result = PipelineResult(
        output_video_path="/tmp/output.mp4",
        timeline=[],
        metadata={"fps": 30.0, "width": 1920, "height": 1080},
        model_info=model_info,
        calibration=calibration,
    )

    assert result.model_info is not None
    assert result.model_info.name == "HistGradientBoosting"
    assert result.calibration is not None
    assert result.calibration.is_calibrated is True
    assert result.calibration.calibrated_area_m2 == 150.0

    dto = InferenceService.convert_result_to_dto(result)
    assert dto.model_info is not None
    assert dto.model_info.name == "HistGradientBoosting"
    assert dto.model_info.tier == 2
    assert dto.calibration is not None
    assert dto.calibration.is_calibrated is True
    assert dto.calibration.calibrated_area_m2 == 150.0
    assert dto.calibration.calibration_method == "dlt_svd"


def test_status_distinguishes_empty_scene_and_uncalibrated() -> None:
    """Verify empty scenes and uncalibrated feeds emit distinct prediction statuses."""
    # Empty scene with no tracks
    res = CrowdFlowPipeline._result_to_predictions(
        result=type("Dummy", (), {"predicted_class": 0, "confidence": 1.0})(),
        tracks=[],
        status=PredictionStatus.EMPTY_SCENE,
    )
    assert len(res) == 1
    assert res[0].status == PredictionStatus.EMPTY_SCENE
    assert res[0].label == "Safe"

    # Frame with tracks on uncalibrated footage
    dummy_track = TrackItem(
        track_id=1,
        bbox=(10.0, 10.0, 30.0, 50.0),
        centroid=(20.0, 30.0),
        velocity=(1.0, 0.0),
    )
    res_uncalib = CrowdFlowPipeline._result_to_predictions(
        result=type("Dummy", (), {"predicted_class": 1, "confidence": 0.85})(),
        tracks=[dummy_track],
        status=PredictionStatus.CALIBRATION_REQUIRED,
    )
    assert len(res_uncalib) == 1
    assert res_uncalib[0].status == PredictionStatus.CALIBRATION_REQUIRED
    assert res_uncalib[0].estimated_density is None
    assert res_uncalib[0].mean_speed is None
