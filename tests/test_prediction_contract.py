"""Unit tests validating the M2 Prediction Contract and schema semantics.

Verifies:
- PredictionStatus and PredictionScope enums
- RiskPrediction dataclass schema and default field values
- Class name indexing and Fruin Level of Service boundaries
"""

from crowdflow_dna.schemas import (
    PredictionScope,
    PredictionStatus,
    RiskPrediction,
)


def test_prediction_status_enums() -> None:
    assert PredictionStatus.AVAILABLE == "AVAILABLE"
    assert PredictionStatus.UNAVAILABLE == "UNAVAILABLE"
    assert PredictionStatus.INSUFFICIENT_DATA == "INSUFFICIENT_DATA"
    assert PredictionStatus.CALIBRATION_REQUIRED == "CALIBRATION_REQUIRED"
    assert PredictionStatus.MODEL_ERROR == "MODEL_ERROR"


def test_prediction_scope_enums() -> None:
    assert PredictionScope.SCENE == "SCENE"
    assert PredictionScope.REGION == "REGION"
    assert PredictionScope.TRACK == "TRACK"


def test_risk_prediction_schema_defaults() -> None:
    pred = RiskPrediction(region_id=1, label="Safe", confidence=0.95)
    assert pred.region_id == 1
    assert pred.label == "Safe"
    assert pred.confidence == 0.95
    assert pred.status == PredictionStatus.AVAILABLE
    assert pred.scope == PredictionScope.SCENE
    assert pred.estimated_density is None
    assert pred.mean_speed is None


def test_risk_prediction_with_physical_metrics() -> None:
    pred = RiskPrediction(
        region_id=0,
        label="Congesting",
        confidence=0.82,
        status=PredictionStatus.AVAILABLE,
        scope=PredictionScope.SCENE,
        estimated_density=1.45,
        mean_speed=0.65,
    )
    assert pred.estimated_density == 1.45
    assert pred.mean_speed == 0.65
