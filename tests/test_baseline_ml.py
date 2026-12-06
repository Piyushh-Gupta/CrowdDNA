"""Unit tests for the ConventionalCrowdClassifier."""

import tempfile
from pathlib import Path
import numpy as np
from crowdflow_dna.features.feature_extractor import MacroCrowdFeatures
from crowdflow_dna.model.baseline_ml import ConventionalCrowdClassifier, MLModelConfig
from crowdflow_dna.schemas import PredictionStatus


def _make_features(density: float, speed: float) -> MacroCrowdFeatures:
    return MacroCrowdFeatures(
        mean_pedestrian_count=10.0,
        max_pedestrian_count=12.0,
        estimated_density_m2=density,
        mean_speed=speed,
        min_speed=speed * 0.8,
        speed_variance=0.05,
        flow_order_parameter=0.85,
        velocity_divergence=0.05,
        mean_nearest_neighbor_dist=1.5,
        edge_density=0.2,
        delta_density_dt=0.0,
        delta_speed_dt=0.0,
    )


def test_untrained_fallback_to_rules() -> None:
    clf = ConventionalCrowdClassifier()
    # When model is None, it should fall back to Fruin rules smoothly
    features = _make_features(density=0.3, speed=1.5)
    pred = clf.predict_features(features)
    assert pred.predicted_class == 0
    assert pred.label == "Safe"
    assert pred.status == PredictionStatus.AVAILABLE


def test_fit_predict_save_load() -> None:
    # Synthetic dataset of 30 samples
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 12)).astype(np.float32)
    y = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)

    clf = ConventionalCrowdClassifier(config=MLModelConfig(n_estimators=10, max_depth=3))
    clf.fit(X, y)

    features = _make_features(density=1.0, speed=1.0)
    pred = clf.predict_features(features)
    assert pred.predicted_class in (0, 1, 2)
    assert pred.status == PredictionStatus.AVAILABLE
    assert len(pred.probabilities) == 3

    # Save and reload test
    with tempfile.TemporaryDirectory() as tmpdir:
        model_file = Path(tmpdir) / "test_model.joblib"
        clf.save(model_file)
        assert model_file.is_file()

        loaded_clf = ConventionalCrowdClassifier(model_path=model_file)
        pred_loaded = loaded_clf.predict_features(features)
        assert pred_loaded.predicted_class == pred.predicted_class
