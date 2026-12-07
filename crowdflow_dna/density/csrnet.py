"""CSRNet Dilated Convolutional Density Estimation for Congested Crowd Scenes.

Implements the Congested Scene Recognition Network (CSRNet) architecture
(Li et al., CVPR 2018) for crowd density estimation and headcount estimation.
Uses a VGG-16 frontend followed by a dilated convolutional backend to capture
multiscale crowd features without loss of resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

from crowdflow_dna.device import get_safe_device

logger = logging.getLogger(__name__)

# Expected SHA-256 hash for verified ShanghaiTech CSRNet checkpoint
CSRNET_SHANGHAITECH_SHA256 = (
    "6d890bd6232e3b48e0e228525f22946d12fdbb102afc6487e6f6f899e2b70f45"
)


def _make_layers(
    cfg: list[Union[int, str]],
    in_channels: int = 3,
    batch_norm: bool = False,
    dilation: bool = False,
) -> nn.Sequential:
    """Build convolutional layer sequence for CSRNet frontend or backend."""
    d_rate = 2 if dilation else 1
    layers: list[nn.Module] = []
    c_in = in_channels
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        elif isinstance(v, int):
            conv2d = nn.Conv2d(
                c_in, v, kernel_size=3, padding=d_rate, dilation=d_rate
            )
            if batch_norm:
                layers.extend([conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)])
            else:
                layers.extend([conv2d, nn.ReLU(inplace=True)])
            c_in = v
    return nn.Sequential(*layers)


class CSRNet(nn.Module):
    """CSRNet PyTorch architecture (Li et al., CVPR 2018).

    Frontend: VGG-16 conv1_1 through conv4_3 (10 conv layers + 3 maxpools).
    Backend: 6 dilated conv layers (dilation rate 2) preserving spatial resolution.
    Output layer: 1x1 conv mapping 64 channels to a 1-channel density map.
    """

    def __init__(self) -> None:
        super().__init__()
        self.frontend_feat: list[Union[int, str]] = [
            64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512
        ]
        self.backend_feat: list[Union[int, str]] = [512, 512, 512, 256, 128, 64]
        self.frontend = _make_layers(self.frontend_feat, in_channels=3)
        self.backend = _make_layers(
            self.backend_feat, in_channels=512, dilation=True
        )
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass generating continuous crowd density map.

        Args:
            x: Input batch tensor of shape [B, 3, H, W].

        Returns:
            Output density map of shape [B, 1, H // 8, W // 8].
        """
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x


@dataclass(frozen=True)
class DensityEstimationResult:
    """Result dataclass from CSRNet density estimation inference."""

    estimated_count: float
    density_map: np.ndarray
    inference_time_ms: float
    input_resolution: Tuple[int, int]
    output_resolution: Tuple[int, int]
    model_name: str
    device: str
    status: str
    error_reason: Optional[str] = None


class CSRNetDensityEstimator:
    """Production-grade wrapper for CSRNet crowd density estimation.

    Handles model loading, device validation, image preprocessing, fail-closed
    guards when weights are missing, and inference with optional downscaling.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        target_resolution: Optional[Tuple[int, int]] = (640, 360),
        prefer_mixed_precision: bool = False,
    ) -> None:
        """Initializes the CSRNet estimator.

        Args:
            weights_path: Path to pretrained .pth state dict.
            device: Requested device or None for safe device detection.
            target_resolution: Optional (width, height) to resize input before
                inference for throughput acceleration. Set to None for native resolution.
            prefer_mixed_precision: Enable the verified Blackwell mixed precision path.
        """
        self.weights_path = Path(weights_path) if weights_path else None
        self.target_resolution = target_resolution
        self.safe_device = get_safe_device(device)
        self.mixed_precision = (
            prefer_mixed_precision
            and self.safe_device.type == "cuda"
            and torch.cuda.get_device_capability(self.safe_device) == (12, 0)
        )
        self.is_ready = False
        self.error_reason: Optional[str] = None
        self.model: Optional[CSRNet] = None
        self.weights_sha256: Optional[str] = None

        self._transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self._initialize_model()

    def _initialize_model(self) -> None:
        """Load weights and initialize model in evaluation mode."""
        if self.weights_path is None or not self.weights_path.is_file():
            self.error_reason = (
                f"CSRNet weights not found at: {self.weights_path}"
            )
            logger.warning(
                "CSRNetDensityEstimator unready: %s", self.error_reason
            )
            return

        try:
            # Compute SHA-256
            with open(self.weights_path, "rb") as f:
                self.weights_sha256 = hashlib.sha256(f.read()).hexdigest()

            model = CSRNet()
            ckpt = torch.load(self.weights_path, map_location=self.safe_device)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            else:
                state_dict = ckpt

            # Strip possible module. prefix
            clean_state: Dict[str, Any] = {}
            for k, v in state_dict.items():
                clean_k = k.replace("module.", "") if k.startswith("module.") else k
                clean_state[clean_k] = v

            missing, unexpected = model.load_state_dict(clean_state, strict=False)
            if missing:
                logger.warning("CSRNet missing keys: %s", missing)
            if unexpected:
                logger.warning("CSRNet unexpected keys: %s", unexpected)

            model.to(self.safe_device)
            if self.mixed_precision:
                model.to(memory_format=torch.channels_last)
            model.eval()
            self.model = model
            self.is_ready = True
            logger.info(
                "CSRNet successfully loaded on %s from %s (SHA256: %s)",
                self.safe_device,
                self.weights_path,
                self.weights_sha256[:12],
            )
        except Exception as exc:
            self.error_reason = f"Failed to load CSRNet model: {exc}"
            logger.error(self.error_reason, exc_info=True)
            self.is_ready = False

    def estimate(
        self,
        image: Union[np.ndarray, Image.Image],
    ) -> DensityEstimationResult:
        """Estimate continuous crowd density map and total headcount.

        Args:
            image: Input image as numpy array (BGR or RGB) or PIL Image.

        Returns:
            DensityEstimationResult with estimated headcount and spatial density map.
        """
        if not self.is_ready or self.model is None:
            return DensityEstimationResult(
                estimated_count=0.0,
                density_map=np.zeros((1, 1), dtype=np.float32),
                inference_time_ms=0.0,
                input_resolution=(0, 0),
                output_resolution=(0, 0),
                model_name="CSRNet",
                device=str(self.safe_device),
                status="UNAVAILABLE",
                error_reason=self.error_reason or "CSRNet model not loaded",
            )

        t0 = time.perf_counter()
        if isinstance(image, np.ndarray):
            # Check if BGR (3 channels)
            if image.ndim == 3 and image.shape[2] == 3:
                rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_img = image
            pil_img = Image.fromarray(rgb_img)
        else:
            pil_img = image.convert("RGB")

        orig_w, orig_h = pil_img.size

        # Apply target resolution if specified
        if self.target_resolution is not None:
            inp_w, inp_h = self.target_resolution
            pil_img = pil_img.resize((inp_w, inp_h), Image.BILINEAR)
        else:
            inp_w, inp_h = orig_w, orig_h

        # Transform to normalized PyTorch tensor
        tensor = self._transform(pil_img).unsqueeze(0).to(self.safe_device)

        with torch.inference_mode():
            if self.mixed_precision:
                tensor = tensor.contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16):
                    out_tensor = self.model(tensor)
                out_tensor = out_tensor.float()
            else:
                out_tensor = self.model(tensor)
            # Density counts are non-negative; ReLU clamp any small negative artifacts
            out_tensor = torch.clamp(out_tensor, min=0.0)
            total_count = float(torch.sum(out_tensor).item())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        density_map_np = out_tensor.squeeze().cpu().numpy().astype(np.float32)

        return DensityEstimationResult(
            estimated_count=round(total_count, 2),
            density_map=density_map_np,
            inference_time_ms=round(elapsed_ms, 2),
            input_resolution=(inp_w, inp_h),
            output_resolution=(density_map_np.shape[1], density_map_np.shape[0]),
            model_name="CSRNet",
            device=str(self.safe_device),
            status="READY",
            error_reason=None,
        )
