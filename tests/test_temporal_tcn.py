"""Unit tests for TemporalConvNetCrowdClassifier (Tier 3 Spatiotemporal TCN)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time

import numpy as np
import pytest
import torch

from crowdflow_dna.model.base import CrowdIntelligenceModel
from crowdflow_dna.model.temporal_tcn import (
    TemporalConvNetCrowdClassifier,
    TemporalConvNetModule,
)
from crowdflow_dna.schemas import InferenceResult, PredictionStatus


def test_tcn_interface_compliance() -> None:
    """Verifies that TemporalConvNetCrowdClassifier adheres to CrowdIntelligenceModel."""
    model = TemporalConvNetCrowdClassifier()
    assert isinstance(model, CrowdIntelligenceModel)
    assert model.model_name == "TemporalConvNet"
    assert model.model_tier == 3
    assert model.is_calibrated_required is True


def test_tcn_forward_pass_shapes() -> None:
    """Tests forward pass tensor dimensions across batches and sequence lengths."""
    net = TemporalConvNetModule(input_dim=12, hidden_dim=32, num_classes=3, dilations=(1, 2, 4))
    net.eval()

    # Batch of 4 sequences, each of length 10 frames, feature dim 12
    x = torch.randn(4, 10, 12)
    with torch.no_grad():
        logits = net(x)

    assert logits.shape == (4, 3)
    assert not torch.isnan(logits).any()


def test_tcn_strict_causality() -> None:
    """Verifies causal masking: mutating future frames does not alter past representations.

    In a causal architecture, modifying time t = 8 or 9 must NOT affect
    the internal representation or output at time t <= 5.
    """
    net = TemporalConvNetModule(input_dim=12, hidden_dim=32, num_classes=3, dilations=(1, 2, 4))
    net.eval()

    torch.manual_seed(42)
    x1 = torch.randn(1, 10, 12)
    x2 = x1.clone()

    # Alter future timesteps (t >= 6) in x2
    x2[:, 6:, :] = torch.randn(1, 4, 12)

    # Inspect internal representations from first causal convolutional layer
    layer0 = net.network[0]
    with torch.no_grad():
        out1 = layer0(x1.transpose(1, 2))  # (1, C, 10)
        out2 = layer0(x2.transpose(1, 2))  # (1, C, 10)

    # Verify that timesteps 0 to 5 are strictly identical between x1 and x2
    diff_past = torch.abs(out1[:, :, :6] - out2[:, :, :6])
    assert torch.max(diff_past).item() == pytest.approx(0.0, abs=1e-6), (
        "Causality violated: future alteration changed past representation!"
    )


def test_tcn_variable_sequence_lengths() -> None:
    """Tests model on diverse sequence lengths (W = 1, 5, 10, 25)."""
    clf = TemporalConvNetCrowdClassifier()

    for seq_len in (1, 5, 10, 25):
        features = np.ones((seq_len, 12), dtype=np.float32)
        res = clf.predict(features, is_metric_calibrated=True)
        assert isinstance(res, InferenceResult)
        assert res.predicted_class in (0, 1, 2)
        assert res.status == PredictionStatus.AVAILABLE
        assert len(res.probabilities) == 3
        assert np.isclose(np.sum(res.probabilities), 1.0, atol=1e-4)


def test_tcn_empty_sequence_handling() -> None:
    """Verifies deterministic Safe classification on empty sequence."""
    clf = TemporalConvNetCrowdClassifier()

    # 1. Empty 0-frame array
    empty_arr = np.empty((0, 12), dtype=np.float32)
    res_empty = clf.predict(empty_arr, is_metric_calibrated=True)
    assert res_empty.predicted_class == 0
    assert res_empty.confidence == 1.0
    assert np.allclose(res_empty.probabilities, [1.0, 0.0, 0.0])

    # 2. Sequence with all zero pedestrian counts (N = 0)
    zero_crowd = np.zeros((10, 12), dtype=np.float32)
    res_zero = clf.predict(zero_crowd, is_metric_calibrated=True)
    assert res_zero.predicted_class == 0
    assert res_zero.confidence == 1.0
    assert np.allclose(res_zero.probabilities, [1.0, 0.0, 0.0])


def test_tcn_uncalibrated_status() -> None:
    """Verifies CALIBRATION_REQUIRED status on uncalibrated feeds."""
    clf = TemporalConvNetCrowdClassifier()
    features = np.ones((10, 12), dtype=np.float32)

    res = clf.predict(features, is_metric_calibrated=False)
    assert res.status == PredictionStatus.CALIBRATION_REQUIRED
    assert res.predicted_class in (0, 1, 2)


def test_tcn_cpu_inference_time() -> None:
    """Verifies CPU inference latency meets the < 15.0 ms operational budget."""
    clf = TemporalConvNetCrowdClassifier(device="cpu")
    features = np.random.randn(10, 12).astype(np.float32)

    # Warmup
    for _ in range(5):
        _ = clf.predict(features)

    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = clf.predict(features)
        times.append((time.perf_counter() - t0) * 1000.0)

    mean_latency = float(np.mean(times))
    # Latency budget requirement is < 15.0 ms
    assert mean_latency < 15.0, f"Latency {mean_latency:.2f} ms exceeded 15.0 ms target!"


def test_tcn_save_and_load() -> None:
    """Verifies serialization and deserialization of model weights."""
    clf = TemporalConvNetCrowdClassifier()
    features = np.random.randn(10, 12).astype(np.float32)
    orig_res = clf.predict(features)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "tcn_model.pt"
        clf.save(model_path)
        assert model_path.is_file()

        reloaded = TemporalConvNetCrowdClassifier(model_path=model_path)
        loaded_res = reloaded.predict(features)

        assert loaded_res.predicted_class == orig_res.predicted_class
        assert np.allclose(loaded_res.probabilities, orig_res.probabilities, atol=1e-5)
