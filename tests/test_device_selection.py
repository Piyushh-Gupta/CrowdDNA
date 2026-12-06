"""Unit and host tests for unified CUDA capability checking and CPU fallback."""

from __future__ import annotations

from unittest.mock import patch

import torch

from crowdflow_dna.device import get_device_diagnostics, get_safe_device
from crowdflow_dna.inference.runtime import TorchScriptBackend


def test_get_safe_device_when_cuda_unavailable() -> None:
    """When CUDA is unavailable, get_safe_device must return CPU."""
    with patch("torch.cuda.is_available", return_value=False):
        dev = get_safe_device()
        assert dev == torch.device("cpu")
        diag = get_device_diagnostics()
        assert diag["selected_device"] == "cpu"


def test_get_safe_device_unsupported_arch_falls_back_to_cpu() -> None:
    """When GPU compute capability is absent from PyTorch arch list, fallback to CPU."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("torch.cuda.get_arch_list", return_value=["sm_50", "sm_86", "sm_90"]),
        patch("torch.cuda.get_device_name", return_value="Mock Blackwell GPU"),
    ):
        dev = get_safe_device(requested="cuda")
        assert dev == torch.device("cpu")
        diag = get_device_diagnostics(requested="cuda")
        assert "sm_120" in diag["reason"]
        assert diag["selected_device"] == "cpu"


def test_get_safe_device_probe_failure_falls_back_to_cpu() -> None:
    """When CUDA arch matches but tensor kernel execution raises RuntimeError, fallback to CPU."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(8, 6)),
        patch("torch.cuda.get_arch_list", return_value=["sm_86"]),
        patch("torch.cuda.get_device_name", return_value="Mock Ampere GPU"),
        patch("torch.zeros", side_effect=RuntimeError("no kernel image is available")),
    ):
        dev = get_safe_device()
        assert dev == torch.device("cpu")


def test_get_safe_device_supported_cuda_succeeds() -> None:
    """When CUDA arch is supported and tensor probe passes, return CUDA device."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(8, 6)),
        patch("torch.cuda.get_arch_list", return_value=["sm_86"]),
        patch("torch.cuda.get_device_name", return_value="Mock RTX 3060"),
        patch("crowdflow_dna.device._check_cuda_executable", return_value=(True, "OK")),
    ):
        dev = get_safe_device()
        assert dev == torch.device("cuda")


def test_torchscript_backend_uses_safe_device() -> None:
    """TorchScriptBackend must not select unsupported CUDA blindly."""
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("torch.cuda.get_arch_list", return_value=["sm_90"]),
        patch("torch.cuda.get_device_name", return_value="Mock RTX 5050"),
    ):
        backend = TorchScriptBackend()
        assert backend.device == torch.device("cpu")


def test_health_ready_blocks_unsupported_cuda_env_override(monkeypatch) -> None:
    """GET /health/ready must fall back to CPU when CROWDDNA_DEVICE=cuda is unsupported."""
    from fastapi.testclient import TestClient
    from crowdflow_dna.api.app import create_app

    monkeypatch.setenv("CROWDDNA_DEVICE", "cuda")
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch("torch.cuda.get_arch_list", return_value=["sm_90"]),
        patch("torch.cuda.get_device_name", return_value="Mock Blackwell GPU"),
    ):
        client = TestClient(create_app())
        resp = client.get("/health/ready")
        assert resp.status_code == 200
        assert resp.json()["device"] == "cpu"
