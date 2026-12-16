"""
CrowdFlow DNA - Inference Runtime
=================================
Module: crowdflow_dna/inference/runtime.py

Implements a unified deployment runtime for loading exported models and performing inference.
Supports TorchScript (.pt), ONNX (.onnx), and Conventional ML Random Forest (.joblib) backends.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from crowdflow_dna.device import get_safe_device
from crowdflow_dna.errors import CrowdFlowError
from crowdflow_dna.schemas import InferenceResult, PredictionStatus

logger = logging.getLogger(__name__)


class ModelNotFoundError(CrowdFlowError):
    """Raised when the specified model path does not exist."""
    pass


class UnsupportedModelFormatError(CrowdFlowError):
    """Raised when the model format is unknown or unsupported."""
    pass


class InferenceExecutionError(CrowdFlowError):
    """Raised when model prediction fails."""
    pass


class InferenceBackend(ABC):
    """Abstract interface for deployment backends."""
    
    @abstractmethod
    def load(self, path: Path) -> None:
        """Loads the model from the specified path."""
        pass

    @abstractmethod
    def predict(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        seq_lengths: Tensor,
        is_metric_calibrated: bool = True,
    ) -> np.ndarray:
        """Runs the forward pass and returns raw logits or log-probabilities as a numpy array."""
        pass


class TorchScriptBackend(InferenceBackend):
    """Backend execution for TorchScript (.pt) models."""

    def __init__(self) -> None:
        self.model: torch.jit.ScriptModule | None = None
        self.device = get_safe_device()

    def load(self, path: Path) -> None:
        try:
            self.model = torch.jit.load(path, map_location=self.device)
            self.model.eval()
            # Warm up CUDA/cuDNN handles without triggering dynamic-shape TorchScript JIT recompilation.
            with torch.no_grad(), torch.jit.optimized_execution(False):
                dummy_x = torch.zeros((4, 5), dtype=torch.float32, device=self.device)
                dummy_ei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long, device=self.device)
                dummy_ea = torch.zeros((4, 4), dtype=torch.float32, device=self.device)
                dummy_batch = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=self.device)
                dummy_seq = torch.tensor([2], dtype=torch.long, device=self.device)
                try:
                    for _ in range(3):
                        self.model(dummy_x, dummy_ei, dummy_ea, dummy_batch, dummy_seq)
                except RuntimeError:
                    pass
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
        except Exception as e:
            raise InferenceExecutionError(f"Failed to load TorchScript model: {e}") from e

    def predict(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        seq_lengths: Tensor,
        is_metric_calibrated: bool = True,
    ) -> np.ndarray:
        if self.model is None:
            raise InferenceExecutionError("Model not loaded.")
        
        try:
            with torch.no_grad(), torch.jit.optimized_execution(False):
                logits = self.model(
                    x.to(self.device),
                    edge_index.to(self.device),
                    edge_attr.to(self.device),
                    batch.to(self.device),
                    seq_lengths.to(self.device)
                )
                return logits.cpu().numpy()
        except Exception as e:
            raise InferenceExecutionError(f"TorchScript inference failed: {e}") from e


class ONNXBackend(InferenceBackend):
    """Backend execution for ONNX (.onnx) models."""

    def __init__(self) -> None:
        self.session: Any = None
        
    def load(self, path: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            raise InferenceExecutionError("onnxruntime is not installed.")
        
        try:
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as e:
            raise InferenceExecutionError(f"Failed to load ONNX model: {e}") from e

    def predict(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        seq_lengths: Tensor,
        is_metric_calibrated: bool = True,
    ) -> np.ndarray:
        if self.session is None:
            raise InferenceExecutionError("Model not loaded.")
            
        try:
            ort_inputs = {
                "x": x.cpu().numpy(),
                "edge_index": edge_index.cpu().numpy(),
                "edge_attr": edge_attr.cpu().numpy(),
                "batch": batch.cpu().numpy(),
                "seq_lengths": seq_lengths.cpu().numpy()
            }
            logits = self.session.run(None, ort_inputs)[0]
            return np.array(logits)
        except Exception as e:
            raise InferenceExecutionError(f"ONNX inference failed: {e}") from e


class ConventionalMLBackend(InferenceBackend):
    """Backend execution for Conventional Machine Learning (.joblib) models."""

    def __init__(self) -> None:
        self.classifier: Any = None

    def load(self, path: Path) -> None:
        from crowdflow_dna.model.baseline_ml import ConventionalCrowdClassifier
        try:
            self.classifier = ConventionalCrowdClassifier(model_path=path)
        except Exception as e:
            raise InferenceExecutionError(f"Failed to load joblib model: {e}") from e

    def predict(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        seq_lengths: Tensor,
        is_metric_calibrated: bool = True,
    ) -> np.ndarray:
        if self.classifier is None:
            raise InferenceExecutionError("Model not loaded.")

        from crowdflow_dna.features.feature_extractor import CrowdFeatureExtractor
        extractor = CrowdFeatureExtractor()

        try:
            x_np = x.detach().cpu().numpy()
            batch_np = batch.detach().cpu().numpy()
            total_frames = int(seq_lengths[0].item()) if seq_lengths.numel() > 0 else 10

            positions_list = []
            velocities_list = []
            for f_idx in range(total_frames):
                mask = batch_np == f_idx
                if np.any(mask):
                    positions_list.append(x_np[mask, 0:2])
                    velocities_list.append(x_np[mask, 2:4])
                else:
                    positions_list.append(np.zeros((0, 2), dtype=np.float32))
                    velocities_list.append(np.zeros((0, 2), dtype=np.float32))

            features = extractor.extract_from_window(
                positions_list, velocities_list, is_metric_calibrated=is_metric_calibrated
            )
            pred = self.classifier.predict_features(
                features, is_metric_calibrated=is_metric_calibrated
            )
            eps = 1e-7
            log_probs = np.log(np.clip(pred.probabilities, eps, 1.0))
            return log_probs.reshape(1, -1)
        except Exception as e:
            raise InferenceExecutionError(f"Conventional ML inference failed: {e}") from e


class RuleBaselineBackend(InferenceBackend):
    """Backend execution for zero-training Fruin Level of Service rule baseline."""

    def __init__(self) -> None:
        from crowdflow_dna.model.baseline_rules import FruinBaselineClassifier
        self.classifier = FruinBaselineClassifier()

    def load(self, path: Path | str | None = None) -> None:
        """Rule baseline does not require pre-trained weight files."""
        pass

    def predict(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        seq_lengths: Tensor,
        is_metric_calibrated: bool = True,
    ) -> np.ndarray:
        from crowdflow_dna.features.feature_extractor import CrowdFeatureExtractor
        extractor = CrowdFeatureExtractor()

        try:
            x_np = x.detach().cpu().numpy()
            batch_np = batch.detach().cpu().numpy()
            total_frames = int(seq_lengths[0].item()) if seq_lengths.numel() > 0 else 10

            positions_list = []
            velocities_list = []
            for f_idx in range(total_frames):
                mask = batch_np == f_idx
                if np.any(mask):
                    positions_list.append(x_np[mask, 0:2])
                    velocities_list.append(x_np[mask, 2:4])
                else:
                    positions_list.append(np.zeros((0, 2), dtype=np.float32))
                    velocities_list.append(np.zeros((0, 2), dtype=np.float32))

            features = extractor.extract_from_window(
                positions_list, velocities_list, is_metric_calibrated=is_metric_calibrated
            )
            pred = self.classifier.classify_features(
                features, is_metric_calibrated=is_metric_calibrated
            )
            eps = 1e-7
            log_probs = np.log(np.clip(pred.probabilities, eps, 1.0))
            return log_probs.reshape(1, -1)
        except Exception as e:
            raise InferenceExecutionError(f"Rule baseline inference failed: {e}") from e


class InferenceRuntime:
    """
    Unified runtime for CrowdDNA inference.
    Automatically identifies model types and routes them to appropriate backends.
    """
    
    def __init__(self) -> None:
        self.backend: InferenceBackend | None = None
        self.backend_name = "unknown"
        self.model_format = "unknown"
        self.model_version: str | None = None
        
    def load_model(self, path: Path | str, version: str | None = None) -> None:
        """
        Loads the deployment model and selects the backend automatically based on extension.
        
        Args:
            path: Path to the exported model (.pt, .onnx, or .joblib) or 'rules' / 'rule_baseline'
            version: Optional version identifier for the model.
        """
        if str(path).lower() in ("rules", "rule_baseline"):
            self.backend = RuleBaselineBackend()
            self.backend_name = "FruinRuleBaseline"
            self.model_format = "RuleBaseline"
            self.model_version = version or "fruin_v1"
            return

        model_path = Path(path)
        
        if not model_path.exists():
            raise ModelNotFoundError(f"Model file not found: {model_path}")
            
        if model_path.suffix == ".pt":
            self.backend = TorchScriptBackend()
            self.backend_name = "TorchScript"
            self.model_format = "TorchScript"
        elif model_path.suffix == ".onnx":
            self.backend = ONNXBackend()
            self.backend_name = "ONNX Runtime"
            self.model_format = "ONNX"
        elif model_path.suffix == ".joblib":
            self.backend = ConventionalMLBackend()
            self.backend_name = "RandomForest"
            self.model_format = "Joblib"
        else:
            raise UnsupportedModelFormatError(
                f"Unsupported model format '{model_path.suffix}'. Expected .pt, .onnx, or .joblib."
            )
            
        self.model_version = version
        self.backend.load(model_path)
        logger.info(f"Loaded {self.model_format} model from {model_path}")

    def predict(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        seq_lengths: Tensor,
        is_metric_calibrated: bool = True,
    ) -> InferenceResult:
        """
        Performs a single inference execution pass on a single-sequence batch.
        
        Args:
            x: Node features.
            edge_index: Edge indices.
            edge_attr: Edge features.
            batch: Node-to-graph mapping.
            seq_lengths: Sequence lengths tensor.
            is_metric_calibrated: Whether spatial coordinates are calibrated metric meters.
            
        Returns:
            InferenceResult dataclass populated with predictions and latencies.
        """
        results = self.predict_batch(
            x,
            edge_index,
            edge_attr,
            batch,
            seq_lengths,
            is_metric_calibrated=is_metric_calibrated,
        )
        return results[0]

    def predict_batch(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        seq_lengths: Tensor,
        is_metric_calibrated: bool = True,
    ) -> list[InferenceResult]:
        """
        Performs inference on a batch of sequences.
        """
        if self.backend is None:
            raise InferenceExecutionError("No model loaded. Call load_model() first.")
            
        start_time = time.perf_counter()
        
        logits = self.backend.predict(
            x,
            edge_index,
            edge_attr,
            batch,
            seq_lengths,
            is_metric_calibrated=is_metric_calibrated,
        )
        
        logits_tensor = torch.from_numpy(logits)
        probabilities_batch = F.softmax(logits_tensor, dim=-1).numpy()
        
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000.0
        
        status = (
            PredictionStatus.AVAILABLE
            if is_metric_calibrated
            else PredictionStatus.CALIBRATION_REQUIRED
        )

        results = []
        for i in range(probabilities_batch.shape[0]):
            probs = probabilities_batch[i]
            predicted_class = int(np.argmax(probs))
            confidence = float(probs[predicted_class])
            
            res = InferenceResult(
                predicted_class=predicted_class,
                probabilities=probs,
                confidence=confidence,
                backend=self.backend_name,
                inference_time_ms=latency_ms,
                model_format=self.model_format,
                model_version=self.model_version,
                status=status,
            )
            results.append(res)
            
        return results
