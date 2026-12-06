"""Device selection helper with safe CUDA capability and kernel-probe fallback.

PyTorch's ``torch.cuda.is_available()`` only reports whether a CUDA
device is *visible* to the runtime. It does **not** guarantee that the
installed CUDA binaries can actually execute kernels on that device. On GPUs
with a compute capability newer than the one PyTorch was compiled for
(e.g. an RTX 5050 / sm_120 against a build supporting sm_50..sm_90),
CUDA tensor execution raises::

    RuntimeError: CUDA error: no kernel image is available for execution on the device

This module exposes :func:`get_safe_device` and :func:`get_device_diagnostics`
so every inference backend shares consistent, crash-proof device selection.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Dict, Optional, Union

import torch

logger = logging.getLogger(__name__)


def _check_cuda_executable() -> tuple[bool, str]:
    """Verify CUDA visibility, compute capability match, and actual kernel probe."""
    if not torch.cuda.is_available():
        return False, "CUDA not available in PyTorch runtime"

    try:
        cap = torch.cuda.get_device_capability(0)
        sm_str = f"sm_{cap[0]}{cap[1]}"
        supported = list(torch.cuda.get_arch_list())
        if supported and sm_str not in supported and f"compute_{cap[0]}{cap[1]}" not in supported:
            return False, (
                f"CUDA capability {sm_str} is not in PyTorch arch list {supported}"
            )
    except Exception as exc:
        return False, f"Failed to query CUDA device capability: {exc}"

    try:
        probe = torch.zeros(1, device="cuda")
        _ = (probe + 1).to("cpu")
        return True, f"CUDA probe succeeded on {torch.cuda.get_device_name(0)}"
    except Exception as exc:
        return False, f"CUDA execution probe failed: {exc}"


def get_device_diagnostics(requested: Optional[Union[str, torch.device]] = None) -> Dict[str, Any]:
    """Return structured environment, CUDA capability, and device selection diagnostics."""
    req_str = str(requested).lower() if requested is not None else "auto"
    cuda_avail = bool(torch.cuda.is_available())
    gpu_name = None
    capability = None
    arch_list: list[str] = []

    if cuda_avail:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            capability = torch.cuda.get_device_capability(0)
            arch_list = list(torch.cuda.get_arch_list())
        except Exception:
            pass

    if req_str == "cpu":
        selected = "cpu"
        reason = "Explicit CPU requested"
    elif req_str.startswith("cuda") or req_str == "auto":
        ok, reason = _check_cuda_executable()
        selected = str(requested) if (ok and req_str.startswith("cuda")) else ("cuda" if ok else "cpu")
    else:
        selected = req_str
        reason = f"Custom device '{req_str}' requested"

    return {
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "cuda_build": str(getattr(torch.version, "cuda", None)),
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "compute_capability": list(capability) if capability is not None else None,
        "supported_arches": arch_list,
        "requested_device": req_str,
        "selected_device": selected,
        "reason": reason,
    }


def get_safe_device(requested: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Return a ``torch.device`` guaranteed to support tensor execution.

    Args:
        requested: Optional requested device ('cpu', 'cuda', 'cuda:0', or None for auto).

    Returns:
        A validated ``torch.device``. Falls back to ``cpu`` with a warning if CUDA
        is requested or auto-selected on an incompatible GPU architecture.
    """
    diag = get_device_diagnostics(requested=requested)
    selected = diag["selected_device"]
    if selected == "cpu" and (diag["requested_device"] in ("auto", "cuda") or diag["requested_device"].startswith("cuda")):
        if diag["cuda_available"]:
            logger.warning(
                "CUDA device present (%s) but unusable (%s); falling back to CPU.",
                diag["gpu_name"],
                diag["reason"],
            )
        else:
            logger.info("CUDA unavailable (%s); using CPU.", diag["reason"])
    elif selected.startswith("cuda"):
        logger.info("Using validated CUDA device: %s", diag["gpu_name"])
    return torch.device(selected)
