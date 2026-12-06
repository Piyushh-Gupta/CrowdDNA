"""End-to-end integration tests for M2 Real Risk Intelligence pipeline.

Tests integration between:
- CrowdFeatureExtractor
- ConventionalCrowdClassifier (Random Forest)
- SequenceBuffer
- InferenceRuntime
- CrowdFlowPipeline
- InferenceService & DTO serialization
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from crowdflow_dna.api.services.inference_service import InferenceService
from crowdflow_dna.inference.runtime import InferenceRuntime
from crowdflow_dna.inference.sequence_buffer import SequenceBuffer
from crowdflow_dna.pipeline import CrowdFlowPipeline, PipelineResult
from crowdflow_dna.rendering.timeline import TimelineEntry
from crowdflow_dna.schemas import (
    PredictionScope,
    PredictionStatus,
    RiskPrediction,
    TrackItem,
)


def test_m2_runtime_with_rf_model() -> None:
    """Verify InferenceRuntime loads and predicts with crowddna_rf_v1.joblib."""
    model_path = Path("models/crowddna_rf_v1.joblib")
    assert model_path.exists(), "Trained M2 model missing"

    runtime = InferenceRuntime()
    runtime.load_model(model_path, version="m2_rf_v1")

    assert runtime.backend_name == "RandomForest"
    assert runtime.model_format == "Joblib"

    # Assemble a synthetic buffer of 10 frames
    buffer = SequenceBuffer(window_size=10)
    for _ in range(10):
        # Frame with 10 pedestrians
        mock_data = MagicMock()
        mock_data.num_nodes = 10
        import torch

        # x: [N, 4] -> pos_x, pos_y, vel_x, vel_y
        x = torch.zeros((10, 4), dtype=torch.float32)
        x[:, 0] = torch.linspace(0.0, 5.0, 10)
        x[:, 1] = torch.linspace(0.0, 5.0, 10)
        x[:, 2] = 0.5  # vel_x = 0.5 m/s
        x[:, 3] = 0.0
        mock_data.x = x
        mock_data.edge_index = torch.zeros((2, 0), dtype=torch.long)
        mock_data.edge_attr = torch.zeros((0, 4), dtype=torch.float32)
        buffer.push(mock_data)

    assert buffer.is_ready
    batch = buffer.assemble()

    result = runtime.predict(
        batch.x,
        batch.edge_index,
        batch.edge_attr,
        batch.batch,
        batch.seq_lengths,
    )

    assert result.predicted_class in [0, 1, 2]
    assert 0.0 <= result.confidence <= 1.0
    assert result.probabilities.shape == (3,)
    assert result.inference_time_ms >= 0.0


def test_pipeline_result_to_predictions_m2() -> None:
    """Verify CrowdFlowPipeline._result_to_predictions populates M2 attributes."""
    from crowdflow_dna.inference import InferenceResult

    result = InferenceResult(
        predicted_class=1,
        confidence=0.88,
        probabilities=np.array([0.1, 0.88, 0.02], dtype=np.float32),
        inference_time_ms=0.5,
        backend="RandomForest",
        model_format="Joblib",
    )

    tracks = [
        TrackItem(
            track_id=101,
            bbox=(10.0, 10.0, 50.0, 90.0),
            centroid=(30.0, 50.0),
            velocity=(0.2, -0.1),
        )
    ]

    preds = CrowdFlowPipeline._result_to_predictions(
        result, tracks, estimated_density=2.15, mean_speed=0.62
    )

    assert len(preds) == 1
    pred = preds[0]
    assert pred.region_id == 0
    assert pred.label == "Congesting"
    assert pred.confidence == 0.88
    assert pred.status == PredictionStatus.AVAILABLE
    assert pred.scope == PredictionScope.SCENE
    assert pred.estimated_density == 2.15
    assert pred.mean_speed == 0.62


def test_pipeline_result_to_predictions_empty_scene() -> None:
    """Verify CrowdFlowPipeline._result_to_predictions handles empty scenes."""
    from crowdflow_dna.inference import InferenceResult

    result = InferenceResult(
        predicted_class=1,
        confidence=0.88,
        probabilities=np.array([0.1, 0.88, 0.02], dtype=np.float32),
        inference_time_ms=0.5,
        backend="RandomForest",
        model_format="Joblib",
    )

    preds = CrowdFlowPipeline._result_to_predictions(
        result, tracks=[], estimated_density=0.0, mean_speed=0.0
    )

    assert len(preds) == 1
    pred = preds[0]
    assert pred.region_id == 0
    assert pred.label == "Safe"
    assert pred.confidence == 1.0
    assert pred.status == PredictionStatus.AVAILABLE
    assert pred.scope == PredictionScope.SCENE
    assert pred.estimated_density == 0.0
    assert pred.mean_speed == 0.0


def test_pipeline_result_to_predictions_uncalibrated() -> None:
    """Verify uncalibrated predictions set CALIBRATION_REQUIRED and None physical metrics."""
    from crowdflow_dna.inference import InferenceResult

    result = InferenceResult(
        predicted_class=0,
        confidence=0.95,
        probabilities=np.array([0.95, 0.05, 0.0], dtype=np.float32),
        inference_time_ms=0.5,
        backend="RandomForest",
        model_format="Joblib",
    )

    tracks = [
        TrackItem(
            track_id=1,
            bbox=(0.0, 0.0, 10.0, 20.0),
            centroid=(5.0, 10.0),
            velocity=(0.0, 0.0),
        )
    ]

    preds = CrowdFlowPipeline._result_to_predictions(
        result,
        tracks,
        estimated_density=None,
        mean_speed=None,
        status=PredictionStatus.CALIBRATION_REQUIRED,
    )

    assert len(preds) == 1
    pred = preds[0]
    assert pred.region_id == 0
    assert pred.status == PredictionStatus.CALIBRATION_REQUIRED
    assert pred.estimated_density is None
    assert pred.mean_speed is None


def test_m2_runtime_with_rules_fallback() -> None:
    """Verify InferenceRuntime works with rules fallback backend."""
    runtime = InferenceRuntime()
    runtime.load_model("rules")

    assert runtime.backend_name == "FruinRuleBaseline"
    assert runtime.model_format == "RuleBaseline"

    buffer = SequenceBuffer(window_size=10)
    for _ in range(10):
        mock_data = MagicMock()
        mock_data.num_nodes = 5
        import torch

        x = torch.zeros((5, 4), dtype=torch.float32)
        x[:, 0] = torch.linspace(0.0, 5.0, 5)
        x[:, 1] = torch.linspace(0.0, 5.0, 5)
        x[:, 2] = 1.2
        x[:, 3] = 0.0
        mock_data.x = x
        mock_data.edge_index = torch.zeros((2, 0), dtype=torch.long)
        mock_data.edge_attr = torch.zeros((0, 4), dtype=torch.float32)
        buffer.push(mock_data)

    batch = buffer.assemble()

    # Calibrated prediction
    res_cal = runtime.predict(
        batch.x,
        batch.edge_index,
        batch.edge_attr,
        batch.batch,
        batch.seq_lengths,
        is_metric_calibrated=True,
    )
    assert res_cal.predicted_class in [0, 1, 2]
    assert res_cal.status == PredictionStatus.AVAILABLE

    # Uncalibrated prediction
    res_uncal = runtime.predict(
        batch.x,
        batch.edge_index,
        batch.edge_attr,
        batch.batch,
        batch.seq_lengths,
        is_metric_calibrated=False,
    )
    assert res_uncal.predicted_class in [0, 1, 2]
    assert res_uncal.status == PredictionStatus.CALIBRATION_REQUIRED


def test_inference_service_m2_dto_conversion() -> None:
    """Verify InferenceService correctly converts M2 timeline entries to DTOs."""
    service = InferenceService()

    entry = TimelineEntry(
        frame_index=15,
        predictions=[
            RiskPrediction(
                region_id=42,
                label="Congesting",
                confidence=0.91,
                status=PredictionStatus.AVAILABLE,
                scope=PredictionScope.SCENE,
                estimated_density=2.34,
                mean_speed=0.55,
            )
        ],
        status=PredictionStatus.AVAILABLE.value,
        scope=PredictionScope.SCENE.value,
        density_ped_m2=2.34,
        mean_speed_mps=0.55,
    )

    pipeline_result = PipelineResult(
        output_video_path="/tmp/output.mp4",
        timeline=[entry],
        metadata={"fps": 30.0, "width": 1920, "height": 1080, "frame_count": 1},
    )

    dto = service.convert_result_to_dto(pipeline_result)

    assert len(dto.timeline) == 1
    timeline_dto = dto.timeline[0]
    assert timeline_dto.frame_index == 15
    assert timeline_dto.status == "AVAILABLE"
    assert timeline_dto.scope == "SCENE"
    assert timeline_dto.density_ped_m2 == 2.34
    assert timeline_dto.mean_speed_mps == 0.55

    assert len(timeline_dto.predictions) == 1
    pred_dto = timeline_dto.predictions[0]
    assert pred_dto.region_id == 42
    assert pred_dto.label == "Congesting"
    assert pred_dto.confidence == 0.91
    assert pred_dto.status == "AVAILABLE"
    assert pred_dto.scope == "SCENE"
    assert pred_dto.estimated_density == 2.34
    assert pred_dto.mean_speed == 0.55
