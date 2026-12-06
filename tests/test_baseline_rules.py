"""Unit tests for the Fruin Level of Service baseline rule classifier."""

from crowdflow_dna.features.feature_extractor import MacroCrowdFeatures
from crowdflow_dna.model.baseline_rules import (
    FruinBaselineClassifier,
    FruinConfig,
)
from crowdflow_dna.schemas import PredictionStatus


def _make_features(density: float, speed: float, count: float = 10.0, order_param: float = 0.9) -> MacroCrowdFeatures:
    return MacroCrowdFeatures(
        mean_pedestrian_count=count,
        max_pedestrian_count=count,
        estimated_density_m2=density,
        mean_speed=speed,
        min_speed=speed * 0.8,
        speed_variance=0.05,
        flow_order_parameter=order_param,
        velocity_divergence=0.05,
        mean_nearest_neighbor_dist=1.5,
        edge_density=0.2,
        delta_density_dt=0.0,
        delta_speed_dt=0.0,
    )


def test_empty_scene_classification() -> None:
    clf = FruinBaselineClassifier()
    features = _make_features(density=0.0, speed=0.0, count=0.0)
    pred = clf.classify_features(features)
    assert pred.predicted_class == 0
    assert pred.label == "Safe"
    assert pred.confidence == 1.0
    assert pred.status == PredictionStatus.AVAILABLE
    assert "0 pedestrians" in pred.reasons[0]


def test_safe_free_flow() -> None:
    clf = FruinBaselineClassifier()
    features = _make_features(density=0.4, speed=1.4)
    pred = clf.classify_features(features)
    assert pred.predicted_class == 0
    assert pred.label == "Safe"
    assert pred.confidence > 0.8


def test_congesting_flow() -> None:
    clf = FruinBaselineClassifier()
    # Speed drops below 1.0 m/s, density in 1.2 m^2
    features = _make_features(density=1.2, speed=0.8)
    pred = clf.classify_features(features)
    assert pred.predicted_class == 1
    assert pred.label == "Congesting"
    assert pred.confidence >= 0.69


def test_severe_gridlock_by_density() -> None:
    clf = FruinBaselineClassifier()
    # Density exceeds 2.0 ped/m^2
    features = _make_features(density=2.5, speed=0.5)
    pred = clf.classify_features(features)
    assert pred.predicted_class == 2
    assert pred.label == "Severe Gridlock"
    assert pred.confidence >= 0.8


def test_severe_gridlock_by_speed() -> None:
    clf = FruinBaselineClassifier()
    # Speed below 0.35 m/s (stationary jamming)
    features = _make_features(density=1.5, speed=0.2)
    pred = clf.classify_features(features)
    assert pred.predicted_class == 2
    assert pred.label == "Severe Gridlock"


def test_temporal_smoothing_suppresses_flicker() -> None:
    # 3-frame smoothing window: [0, 0, 1] should remain 0 by majority vote
    clf = FruinBaselineClassifier(FruinConfig(temporal_smoothing_window=3))
    safe_feat = _make_features(density=0.3, speed=1.5)
    cong_feat = _make_features(density=1.2, speed=0.7)

    clf.classify_features(safe_feat)  # history: [0] -> 0
    clf.classify_features(safe_feat)  # history: [0, 0] -> 0
    pred3 = clf.classify_features(cong_feat)  # history: [0, 0, 1] -> majority is 0!
    assert pred3.predicted_class == 0  # Hysteresis prevents flicker!

    pred4 = clf.classify_features(cong_feat)  # history: [0, 1, 1] -> majority is 1!
    assert pred4.predicted_class == 1


def test_scenario_1_low_density_stationary_pedestrians() -> None:
    """Low density stationary pedestrians must be classified as Safe, not Severe Gridlock."""
    clf = FruinBaselineClassifier()
    features = _make_features(density=0.2, speed=0.1, count=2.0)
    pred = clf.classify_features(features, is_metric_calibrated=True)
    assert pred.predicted_class == 0
    assert pred.label == "Safe"
    assert pred.status == PredictionStatus.AVAILABLE
    assert pred.estimated_density == 0.2
    assert pred.mean_speed == 0.1


def test_scenario_2_high_density_stationary_pedestrians() -> None:
    """High density stationary pedestrians must be classified as Severe Gridlock."""
    clf = FruinBaselineClassifier()
    features = _make_features(density=2.5, speed=0.1, count=15.0)
    pred = clf.classify_features(features, is_metric_calibrated=True)
    assert pred.predicted_class == 2
    assert pred.label == "Severe Gridlock"
    assert pred.status == PredictionStatus.AVAILABLE


def test_scenario_3_high_density_slow_moving() -> None:
    """High density slow moving pedestrians must be classified as Severe Gridlock."""
    clf = FruinBaselineClassifier()
    features = _make_features(density=2.2, speed=0.3, count=12.0)
    pred = clf.classify_features(features, is_metric_calibrated=True)
    assert pred.predicted_class == 2
    assert pred.label == "Severe Gridlock"
    assert pred.status == PredictionStatus.AVAILABLE


def test_scenario_4_high_density_normal_moving() -> None:
    """High density normally moving pedestrians must be classified as Congesting."""
    clf = FruinBaselineClassifier()
    features = _make_features(density=1.5, speed=1.2, count=10.0)
    pred = clf.classify_features(features, is_metric_calibrated=True)
    assert pred.predicted_class == 1
    assert pred.label == "Congesting"
    assert pred.status == PredictionStatus.AVAILABLE


def test_scenario_5_low_density_normal_moving() -> None:
    """Low density normally moving pedestrians must be classified as Safe."""
    clf = FruinBaselineClassifier()
    features = _make_features(density=0.3, speed=1.3, count=3.0)
    pred = clf.classify_features(features, is_metric_calibrated=True)
    assert pred.predicted_class == 0
    assert pred.label == "Safe"
    assert pred.status == PredictionStatus.AVAILABLE


def test_uncalibrated_rules() -> None:
    """Uncalibrated features return CALIBRATION_REQUIRED with None metric physical values."""
    clf = FruinBaselineClassifier()
    features = _make_features(density=1.5, speed=0.8, count=5.0)
    pred = clf.classify_features(features, is_metric_calibrated=False)
    assert pred.status == PredictionStatus.CALIBRATION_REQUIRED
    assert pred.estimated_density is None
    assert pred.mean_speed is None
