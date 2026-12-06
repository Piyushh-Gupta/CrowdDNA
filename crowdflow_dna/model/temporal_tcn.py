"""Milestone M3 — Temporal Convolutional Network (TCN) Crowd Classifier.

Implements Tier 3 Spatiotemporal Deep Learning model conforming to:
- docs/m3/contracts/MODEL_INTERFACE.md
- docs/m3/contracts/FEATURE_CONTRACT.md
- docs/m3/contracts/PREDICTION_CONTRACT.md

Key Architecture & Mathematical Properties:
- 1D Dilated Causal Temporal Convolutions over sequence of 12D macroscopic feature vectors.
- Strict causal masking: Padding (kernel_size - 1) * dilation is applied solely to the past.
  Zero future information leakage across temporal sequence.
- Dilations [1, 2, 4] achieve receptive field spanning >= 10-frame temporal sliding window.
- Gracefully handles empty sequences (W = 0), variable-length sequences (W >= 1), and uncalibrated feeds.
- Ultra-low CPU inference latency (< 5.0 ms target).
"""

from __future__ import annotations

import logging
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from crowdflow_dna.device import get_safe_device
from crowdflow_dna.model.base import CrowdIntelligenceModel
from crowdflow_dna.schemas import InferenceResult, PredictionStatus

logger = logging.getLogger(__name__)

CLASS_NAMES: list[str] = ["Safe", "Congesting", "Severe Gridlock"]


class CausalConv1dBlock(nn.Module):
    """Residual block with 1D causal dilated convolutions and residual projection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.causal_padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with left-sided (causal) padding on the temporal dimension.

        Args:
            x: Tensor of shape (B, in_channels, W).

        Returns:
            Tensor of shape (B, out_channels, W).
        """
        # Pad left side only by causal_padding
        x_pad1 = F.pad(x, (self.causal_padding, 0))
        h = self.conv1(x_pad1)
        h = self.norm1(h)
        h = self.relu1(h)
        h = self.dropout1(h)

        x_pad2 = F.pad(h, (self.causal_padding, 0))
        h = self.conv2(x_pad2)
        h = self.norm2(h)
        h = self.relu2(h)
        h = self.dropout2(h)

        res = self.residual_conv(x)
        return h + res


class TemporalConvNetModule(nn.Module):
    """Pure PyTorch neural module for 1D dilated causal temporal convolutions."""

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 32,
        num_classes: int = 3,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        layers = []
        current_dim = input_dim
        for d in dilations:
            layers.append(
                CausalConv1dBlock(
                    in_channels=current_dim,
                    out_channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
            )
            current_dim = hidden_dim

        self.network = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through causal TCN.

        Args:
            x: Tensor of shape (B, W, 12).

        Returns:
            Logits of shape (B, num_classes).
        """
        # Permute from (B, W, C) to (B, C, W)
        x_trans = x.transpose(1, 2)
        out = self.network(x_trans)  # (B, hidden_dim, W)
        # Select last causal timestep
        last_timestep = out[:, :, -1]  # (B, hidden_dim)
        logits = self.classifier(last_timestep)  # (B, num_classes)
        return logits


class TemporalConvNetCrowdClassifier(CrowdIntelligenceModel):
    """Tier 3 Spatiotemporal 1D Dilated Causal Convolutional Network Classifier."""

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 32,
        num_classes: int = 3,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        device: str | torch.device = "cpu",
        model_path: str | Path | None = None,
        version: str = "m3_tcn_v1",
    ) -> None:
        """Initializes the TCN model.

        Args:
            input_dim: Feature dimension matching FEATURE_CONTRACT (12).
            hidden_dim: Internal convolutional channel dimension.
            num_classes: Number of risk regimes (3).
            kernel_size: Causal convolution filter kernel size.
            dilations: Exponential dilation rates covering temporal window.
            device: Computation device ('cpu' or 'cuda').
            model_path: Optional path to serialized weights.
            version: Model version identifier.
        """
        self.device = get_safe_device(requested=device)
        self.version = version
        self.net = TemporalConvNetModule(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            kernel_size=kernel_size,
            dilations=dilations,
        ).to(self.device)
        self.net.eval()
        self.temperature = 1.0

        if model_path is not None:
            self.load(model_path)

    @property
    def model_name(self) -> str:
        """Name of the model architecture."""
        return "TemporalConvNet"

    @property
    def model_tier(self) -> int:
        """Hierarchy tier: 3 for spatiotemporal deep learning."""
        return 3

    @property
    def is_calibrated_required(self) -> bool:
        """Requires physical calibration for density and speed calculation."""
        return True

    def _prepare_input_tensor(self, features: np.ndarray | Tensor) -> tuple[Tensor, bool]:
        """Prepares input feature array or tensor into (B, W, 12).

        Returns:
            Tuple of (prepared_tensor, is_empty_flag).
        """
        if isinstance(features, np.ndarray):
            arr = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            tensor = torch.from_numpy(arr).float()
        else:
            tensor = torch.nan_to_num(features).float()

        if tensor.numel() == 0:
            return tensor, True

        if tensor.dim() == 1:
            # Single 12D vector -> (1, 1, 12)
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        elif tensor.dim() == 2:
            if tensor.shape[-1] == 12:
                # Sequence of length W -> (1, W, 12)
                tensor = tensor.unsqueeze(0)
            elif tensor.shape[0] == 12:
                tensor = tensor.transpose(0, 1).unsqueeze(0)
            else:
                tensor = tensor.unsqueeze(0)
        elif tensor.dim() == 3:
            pass
        else:
            raise ValueError(f"Unsupported input tensor shape: {tensor.shape}")

        # Check if entire sequence has zero pedestrians
        # Index 0 is mean_pedestrian_count, index 1 is max_pedestrian_count
        mean_counts = tensor[..., 0]
        max_counts = tensor[..., 1]
        is_empty = bool(torch.all(mean_counts <= 1e-5) and torch.all(max_counts <= 1e-5))

        return tensor.to(self.device), is_empty

    def predict_proba(self, features: np.ndarray | Tensor) -> np.ndarray:
        """Returns 3-class probability distribution [P(Safe), P(Congesting), P(Gridlock)].

        Args:
            features: 1D, 2D, or 3D feature array/tensor.

        Returns:
            NumPy array of shape (3,) or (B, 3).
        """
        tensor, is_empty = self._prepare_input_tensor(features)
        is_single = tensor.dim() == 3 and tensor.shape[0] == 1

        if is_empty or tensor.numel() == 0:
            if is_single or tensor.numel() == 0:
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            B = tensor.shape[0]
            return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (B, 1))

        self.net.eval()
        with torch.no_grad():
            logits = self.net(tensor)
            if self.temperature != 1.0 and self.temperature > 0:
                logits = logits / self.temperature
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        return probs[0] if is_single else probs

    def predict(
        self,
        features: np.ndarray | Tensor,
        is_metric_calibrated: bool = True,
    ) -> InferenceResult:
        """Executes inference on a feature sequence.

        Args:
            features: 1D vector (12,) or temporal sequence (W, 12) or batch (B, W, 12).
            is_metric_calibrated: Whether features represent calibrated physical units.

        Returns:
            InferenceResult with predicted_class, confidence, probabilities, and status.
        """
        t0 = time.perf_counter()
        tensor, is_empty = self._prepare_input_tensor(features)

        if is_empty or tensor.numel() == 0:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResult(
                predicted_class=0,
                probabilities=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                confidence=1.0,
                backend="pytorch_tcn",
                inference_time_ms=latency_ms,
                model_format="torch",
                model_version=self.version,
                status=PredictionStatus.AVAILABLE if is_metric_calibrated else PredictionStatus.CALIBRATION_REQUIRED,
            )

        probs = self.predict_proba(tensor)
        if probs.ndim > 1:
            probs = probs[0]

        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        status = (
            PredictionStatus.AVAILABLE
            if is_metric_calibrated
            else PredictionStatus.CALIBRATION_REQUIRED
        )

        return InferenceResult(
            predicted_class=pred_class,
            probabilities=probs,
            confidence=confidence,
            backend="pytorch_tcn",
            inference_time_ms=latency_ms,
            model_format="torch",
            model_version=self.version,
            status=status,
        )

    def save(self, path: str | Path) -> None:
        """Saves PyTorch state dict and model configuration."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "input_dim": self.net.input_dim,
                "hidden_dim": self.net.hidden_dim,
                "num_classes": self.net.num_classes,
                "temperature": self.temperature,
                "version": self.version,
            },
            out_path,
        )
        logger.info("Saved %s to %s", self.model_name, out_path)

    def load(self, path: str | Path) -> None:
        """Loads model weights from checkpoint."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {in_path}")
        checkpoint = torch.load(in_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            self.net.load_state_dict(checkpoint["state_dict"])
            self.temperature = checkpoint.get("temperature", 1.0)
            self.version = checkpoint.get("version", self.version)
        else:
            self.net.load_state_dict(checkpoint)
        self.net.eval()
        logger.info("Loaded %s from %s", self.model_name, in_path)
