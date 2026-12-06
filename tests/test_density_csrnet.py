"""Unit tests for CSRNet density estimation module."""

from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from crowdflow_dna.density.csrnet import (
    CSRNET_SHANGHAITECH_SHA256,
    CSRNet,
    CSRNetDensityEstimator,
)

REAL_WEIGHTS_PATH = Path("models/density/csrnet_shanghaitech.pth")


def test_csrnet_architecture_shapes():
    """Verify CSRNet layer shapes and 1/8th downsampling factor."""
    model = CSRNet()
    model.eval()
    dummy = torch.zeros(1, 3, 360, 640)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 1, 45, 80)


def test_csrnet_estimator_missing_weights():
    """Verify estimator fails cleanly when weights do not exist."""
    missing_path = Path("models/nonexistent/missing.pth")
    estimator = CSRNetDensityEstimator(weights_path=missing_path)
    assert not estimator.is_ready
    assert "not found" in (estimator.error_reason or "")

    dummy_img = np.zeros((360, 640, 3), dtype=np.uint8)
    res = estimator.estimate(dummy_img)
    assert res.status == "UNAVAILABLE"
    assert res.estimated_count == 0.0
    assert res.error_reason is not None


@pytest.mark.skipif(not REAL_WEIGHTS_PATH.is_file(), reason="Pretrained CSRNet weights not present")
def test_csrnet_estimator_real_weights():
    """Verify estimator loads genuine weights and executes inference."""
    estimator = CSRNetDensityEstimator(
        weights_path=REAL_WEIGHTS_PATH,
        target_resolution=(640, 360),
    )
    assert estimator.is_ready
    assert estimator.weights_sha256 == CSRNET_SHANGHAITECH_SHA256

    # Test with numpy image
    np_img = np.full((360, 640, 3), 128, dtype=np.uint8)
    res_np = estimator.estimate(np_img)
    assert res_np.status == "READY"
    assert res_np.estimated_count >= 0.0
    assert res_np.density_map.shape == (45, 80)
    assert res_np.inference_time_ms > 0.0

    # Test with PIL image
    pil_img = Image.fromarray(np_img)
    res_pil = estimator.estimate(pil_img)
    assert res_pil.status == "READY"
    assert res_pil.estimated_count >= 0.0


@pytest.mark.skipif(not REAL_WEIGHTS_PATH.is_file(), reason="Pretrained CSRNet weights not present")
def test_csrnet_real_image_count():
    """Verify non-zero headcount on real MOT20 frame."""
    frame_path = Path("data/raw/mot20/train/MOT20-02/img1/001501.jpg")
    if not frame_path.is_file():
        pytest.skip("MOT20-02 sample frame not available")

    estimator = CSRNetDensityEstimator(
        weights_path=REAL_WEIGHTS_PATH,
        target_resolution=(640, 360),
    )
    img = Image.open(frame_path).convert("RGB")
    res = estimator.estimate(img)
    assert res.status == "READY"
    # Ground truth on this frame is 50; density count should be reasonably close (> 30 and < 80)
    assert 30.0 <= res.estimated_count <= 80.0
