# Milestone M3 — Frozen Shared Model Interface Contract

## 1. Document Metadata
- **Status**: **FROZEN CANONICAL CONTRACT**
- **Milestone**: Milestone M3 — Real-World Data Foundation & Validation
- **Scope**: Reusable abstract base class and prediction output contract for all candidate models.

---

## 2. Abstract Model Interface (`CrowdIntelligenceModel`)

Every candidate model family (Tier 1 Fruin Rule Engine, Tier 2 Tree Ensembles, Tier 3 Neural Networks) must implement this interface:

```python
from abc import ABC, abstractmethod
import numpy as np
from crowdflow_dna.schemas import InferenceResult, PredictionStatus

class CrowdIntelligenceModel(ABC):
    """Canonical model interface for CrowdDNA macroscopic crowd flow prediction."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the model architecture (e.g. 'FruinLOSRules', 'RandomForest', 'XGBoost', 'GATv2')."""
        ...

    @property
    @abstractmethod
    def model_tier(self) -> int:
        """Model hierarchy tier: 1 (Rule heuristic), 2 (Feature ML), 3 (Spatiotemporal deep learning)."""
        ...

    @property
    @abstractmethod
    def is_calibrated_required(self) -> bool:
        """Whether this model requires physical metric calibration to produce valid predictions."""
        ...

    @abstractmethod
    def predict(
        self,
        features: np.ndarray,
        is_metric_calibrated: bool = True,
    ) -> InferenceResult:
        """Execute inference on a standardized 12D feature vector or batch tensor.

        Args:
            features: 1D or 2D NumPy array matching the 12D Feature Contract.
            is_metric_calibrated: Whether features represent calibrated physical units.

        Returns:
            InferenceResult with predicted_class, confidence, probabilities, and status.
        """
        ...

    @abstractmethod
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return calibrated 3-class probability distribution [P(Safe), P(Congesting), P(Gridlock)]."""
        ...
```
