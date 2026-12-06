# Milestone M3 — Frozen Shared Evaluation Splits Contract

## 1. Document Metadata
- **Status**: **FROZEN CANONICAL CONTRACT**
- **Milestone**: Milestone M3 — Real-World Data Foundation & Validation
- **Scope**: Partitioning rules and metadata schema for cross-camera, leak-free model evaluation.

---

## 2. Partitioning Rules & Leakage Invariants

1. **Camera-Level & Scene-Level Disjointness**:
   - Frames from a given camera ID or visual concourse scene **must reside exclusively in one partition** (train, validation, or test).
   - Evaluating on the same camera angle used for training (even on different days) is strictly prohibited for cross-camera generalization claims.
2. **Temporal Buffer Isolation**:
   - When multiple sequences from the same recording session are partitioned, a temporal gap of at least **30 continuous seconds** must separate training windows from evaluation windows.
3. **Scaler Preprocessing Isolation**:
   - Normalization statistics $(\mu, \sigma)$ are fitted **strictly on the training split**. Validation and test partitions are transformed using the frozen training scaler.

---

## 3. Dataset Split Manifest Schema (`EvaluationSplitManifest`)

```python
from pydantic import BaseModel, Field

class SplitPartition(BaseModel):
    cameras: list[str] = Field(..., description="Camera IDs assigned to this partition")
    sequence_ids: list[str] = Field(..., description="Video sequence IDs in partition")
    total_windows: int = Field(..., description="Number of 10-frame sliding windows")
    class_distribution: dict[str, int] = Field(..., description="{'Safe': n, 'Congesting': n, 'Severe Gridlock': n}")

class EvaluationSplitManifest(BaseModel):
    benchmark_name: str = "crowddna_m3_cross_camera_v1"
    random_seed: int = 42
    train_split: SplitPartition
    val_split: SplitPartition
    test_split: SplitPartition # Unseen cameras and scenes
```
