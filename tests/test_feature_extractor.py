"""Unit tests for macroscopic crowd feature extraction."""

import numpy as np
from crowdflow_dna.features.feature_extractor import (
    FEATURE_NAMES,
    CrowdFeatureExtractor,
)
from crowdflow_dna.features.m3_feature_extractor import (
    M3CrowdFeatures,
    M3FeatureExtractor,
)


def test_feature_names_count() -> None:
    assert len(FEATURE_NAMES) == 12
    assert "estimated_density_m2" in FEATURE_NAMES
    assert "flow_order_parameter" in FEATURE_NAMES


def test_empty_window_features() -> None:
    extractor = CrowdFeatureExtractor()
    features = extractor.extract_from_window([], [])
    assert features.mean_pedestrian_count == 0.0
    assert features.estimated_density_m2 == 0.0
    arr = features.to_array()
    assert arr.shape == (12,)
    assert arr.dtype == np.float32


def test_synthetic_window_feature_extraction() -> None:
    extractor = CrowdFeatureExtractor(measurement_area_m2=50.0, proximity_radius=2.0, dt=0.1)
    
    # 10 frames of 5 agents walking uniformly to the right at 1.5 m/s
    positions_window = []
    velocities_window = []
    for t in range(10):
        pos = np.array([[i * 2.0 + t * 0.15, 5.0] for i in range(5)], dtype=np.float32)
        vel = np.array([[1.5, 0.0] for _ in range(5)], dtype=np.float32)
        positions_window.append(pos)
        velocities_window.append(vel)

    features = extractor.extract_from_window(positions_window, velocities_window)
    assert features.mean_pedestrian_count == 5.0
    assert features.max_pedestrian_count == 5.0
    assert np.isclose(features.estimated_density_m2, 5.0 / 50.0)
    assert np.isclose(features.mean_speed, 1.5, atol=1e-3)
    assert np.isclose(features.flow_order_parameter, 1.0, atol=1e-3)
    assert np.isclose(features.velocity_divergence, 0.0, atol=1e-3)
    assert np.isclose(features.delta_speed_dt, 0.0, atol=1e-3)
    
    arr = features.to_array()
    assert arr.shape == (12,)


def test_m3_feature_extractor_calibrated() -> None:
    """Verifies M3FeatureExtractor on calibrated 10-frame window."""
    extractor = M3FeatureExtractor(measurement_area_m2=100.0, proximity_radius_m=2.0, dt=0.1)

    # 10 frames of 4 agents
    pos_win = [np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32) for _ in range(10)]
    vel_win = [np.array([[1.2, 0.0], [1.2, 0.0], [1.2, 0.0], [1.2, 0.0]], dtype=np.float32) for _ in range(10)]

    feats = extractor.extract_from_window(pos_win, vel_win, is_metric_calibrated=True)
    assert isinstance(feats, M3CrowdFeatures)
    assert feats.is_metric_calibrated is True
    assert feats.mean_pedestrian_count == 4.0
    assert np.isclose(feats.estimated_density_m2, 4.0 / 100.0)
    assert np.isclose(feats.mean_speed, 1.2, atol=1e-3)
    assert np.isclose(feats.flow_order_parameter, 1.0, atol=1e-3)
    assert np.isclose(feats.velocity_divergence, 0.0, atol=1e-3)
    assert feats.edge_density > 0.0

    arr = feats.to_array()
    assert arr.shape == (12,)
    assert not np.any(np.isnan(arr))
    assert not np.any(np.isinf(arr))


def test_m3_feature_extractor_uncalibrated() -> None:
    """Verifies M3FeatureExtractor on uncalibrated image-space feed."""
    extractor = M3FeatureExtractor()

    pos_win = [np.array([[100.0, 200.0], [300.0, 400.0]], dtype=np.float32) for _ in range(10)]
    vel_win = [np.array([[10.0, 0.0], [0.0, 10.0]], dtype=np.float32) for _ in range(10)]

    feats = extractor.extract_from_window(pos_win, vel_win, is_metric_calibrated=False)
    assert feats.is_metric_calibrated is False
    assert feats.estimated_density_m2 == 0.0
    assert feats.delta_density_dt == 0.0
    assert feats.mean_speed > 0.0  # normalized speed

    arr = feats.to_array()
    assert arr.shape == (12,)
    assert not np.any(np.isnan(arr))


def test_m3_feature_extractor_empty_and_missing() -> None:
    """Verifies M3FeatureExtractor handles empty scenes and missing frame detections."""
    extractor = M3FeatureExtractor()

    # Empty window
    feats_empty = extractor.extract_from_window([], [])
    assert feats_empty.mean_pedestrian_count == 0.0
    assert np.all(feats_empty.to_array() == 0.0)

    # Window with missing / None frames
    pos_win = [None, np.empty((0, 2)), np.array([[5.0, 5.0]], dtype=np.float32)]
    vel_win = [None, np.empty((0, 2)), np.array([[1.0, 0.0]], dtype=np.float32)]

    feats = extractor.extract_from_window(pos_win, vel_win)
    assert feats.max_pedestrian_count == 1.0
    assert not np.any(np.isnan(feats.to_array()))
