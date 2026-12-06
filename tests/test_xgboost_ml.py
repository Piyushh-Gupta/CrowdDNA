"""Unit tests for XGBoostCrowdClassifier and probability calibration."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest

from crowdflow_dna.model.base import CrowdIntelligenceModel
from crowdflow_dna.model.xgboost_ml import XGBoostConfig, XGBoostCrowdClassifier
from crowdflow_dna.schemas import InferenceResult, PredictionStatus
from training.calibrate_probabilities import (
    TemperatureScaler,
    compute_calibration_metrics,
    compute_ece,
)


@pytest.fixture
def synthetic_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates synthetic 12D features and labels for testing."""
    rng = np.random.default_rng(42)
    N_train = 60
    N_val = 30

    X_train = rng.normal(loc=1.0, scale=0.5, size=(N_train, 12)).astype(np.float32)
    # Ensure pedestrian count features (0, 1) are strictly positive
    X_train[:, 0] = np.abs(X_train[:, 0]) + 1.0
    X_train[:, 1] = X_train[:, 0] + np.abs(rng.normal(0.5, 0.2, N_train))
    y_train = np.array([0] * 20 + [1] * 20 + [2] * 20, dtype=np.int64)

    X_val = rng.normal(loc=1.0, scale=0.5, size=(N_val, 12)).astype(np.float32)
    X_val[:, 0] = np.abs(X_val[:, 0]) + 1.0
    X_val[:, 1] = X_val[:, 0] + np.abs(rng.normal(0.5, 0.2, N_val))
    y_val = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)

    return X_train, y_train, X_val, y_val


def test_interface_compliance() -> None:
    """Verifies that XGBoostCrowdClassifier adheres to CrowdIntelligenceModel."""
    clf = XGBoostCrowdClassifier()
    assert isinstance(clf, CrowdIntelligenceModel)
    assert clf.model_tier == 2
    assert clf.is_calibrated_required is True
    assert clf.model_name in ("XGBoost", "GradientBoosting")


def test_untrained_model_predict() -> None:
    """Verifies graceful handling when model is untrained."""
    clf = XGBoostCrowdClassifier()
    sample = np.ones(12, dtype=np.float32)

    res = clf.predict(sample, is_metric_calibrated=True)
    assert isinstance(res, InferenceResult)
    assert res.status == PredictionStatus.MODEL_NOT_TRAINED
    assert res.predicted_class == 0
    assert len(res.probabilities) == 3


def test_fit_and_predict(synthetic_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Tests training and inference on calibrated features."""
    X_train, y_train, X_val, _ = synthetic_data
    clf = XGBoostCrowdClassifier(config=XGBoostConfig(n_estimators=10, max_depth=3))
    clf.fit(X_train, y_train)

    assert clf.is_fitted is True

    # 1D single feature inference
    res = clf.predict(X_val[0], is_metric_calibrated=True)
    assert isinstance(res, InferenceResult)
    assert res.predicted_class in (0, 1, 2)
    assert res.status == PredictionStatus.AVAILABLE
    assert 0.0 <= res.confidence <= 1.0
    assert len(res.probabilities) == 3
    assert np.isclose(np.sum(res.probabilities), 1.0, atol=1e-4)
    assert res.inference_time_ms >= 0.0


def test_uncalibrated_prediction_status(
    synthetic_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Verifies CALIBRATION_REQUIRED status flag when is_metric_calibrated is False."""
    X_train, y_train, X_val, _ = synthetic_data
    clf = XGBoostCrowdClassifier(config=XGBoostConfig(n_estimators=5, max_depth=2))
    clf.fit(X_train, y_train)

    res = clf.predict(X_val[0], is_metric_calibrated=False)
    assert res.status == PredictionStatus.CALIBRATION_REQUIRED
    assert res.predicted_class in (0, 1, 2)


def test_empty_scene_handling(
    synthetic_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Verifies deterministic Safe classification for zero-pedestrian empty scenes."""
    X_train, y_train, _, _ = synthetic_data
    clf = XGBoostCrowdClassifier(config=XGBoostConfig(n_estimators=5, max_depth=2))
    clf.fit(X_train, y_train)

    empty_features = np.zeros(12, dtype=np.float32)
    res = clf.predict(empty_features, is_metric_calibrated=True)

    assert res.predicted_class == 0
    assert res.confidence == 1.0
    assert np.array_equal(res.probabilities, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert res.status == PredictionStatus.AVAILABLE


def test_predict_proba_batch(
    synthetic_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Tests 2D batch probability prediction."""
    X_train, y_train, X_val, _ = synthetic_data
    clf = XGBoostCrowdClassifier(config=XGBoostConfig(n_estimators=10, max_depth=3))
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_val)
    assert probs.shape == (len(X_val), 3)
    row_sums = np.sum(probs, axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-4)


def test_model_serialization(
    synthetic_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Verifies saving and loading of model weights and metadata."""
    X_train, y_train, X_val, _ = synthetic_data
    clf = XGBoostCrowdClassifier(config=XGBoostConfig(n_estimators=5, max_depth=2))
    clf.fit(X_train, y_train)

    orig_pred = clf.predict(X_val[0])

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "xgboost_model.joblib"
        clf.save(model_path)
        assert model_path.is_file()

        reloaded = XGBoostCrowdClassifier(model_path=model_path)
        assert reloaded.is_fitted is True
        loaded_pred = reloaded.predict(X_val[0])

        assert loaded_pred.predicted_class == orig_pred.predicted_class
        assert np.allclose(loaded_pred.probabilities, orig_pred.probabilities, atol=1e-4)


def test_temperature_scaling_calibration(
    synthetic_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Tests temperature scaling fitting and probability calibration."""
    X_train, y_train, X_val, y_val = synthetic_data
    clf = XGBoostCrowdClassifier(config=XGBoostConfig(n_estimators=15, max_depth=3))
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)
    ece_before = compute_ece(val_probs, y_val, n_bins=5)

    scaler = TemperatureScaler()
    scaler.fit(val_probs, y_val)
    assert scaler.is_fitted is True
    assert scaler.temperature > 0.0

    calibrated_probs = scaler.transform(val_probs)
    ece_after = compute_ece(calibrated_probs, y_val, n_bins=5)
    metrics = compute_calibration_metrics(calibrated_probs, y_val, temperature=scaler.temperature, n_bins=5)

    assert ece_after <= ece_before + 0.05
    assert metrics.ece <= ece_before + 0.05  # ECE remains tightly bounded
    assert 0.0 <= metrics.accuracy <= 1.0
    assert metrics.brier_score >= 0.0

    # Attach calibrated temperature to classifier
    clf.calibrate(scaler.temperature)
    new_probs = clf.predict_proba(X_val[0])
    assert np.isclose(np.sum(new_probs), 1.0, atol=1e-4)
