# Milestone M3 — Frozen Shared Dataset Schema Contract

## 1. Document Metadata
- **Status**: **FROZEN CANONICAL CONTRACT**
- **Milestone**: Milestone M3 — Real-World Data Foundation & Validation
- **Scope**: Data structures for dataset metadata, frame annotations, and manifest verification.

---

## 2. Ingestion Manifest Schema (`DatasetManifest`)

To guarantee data legality, provenance, and archive integrity without checking large media into Git:

```python
from pydantic import BaseModel, Field

class DatasetManifest(BaseModel):
    dataset_name: str = Field(..., description="Unique dataset identifier (e.g. 'pets2009', 'mot20', 'nygc')")
    official_source_url: str = Field(..., description="Canonical authoritative download URL")
    license_type: str = Field(..., description="License identifier (e.g. 'CC BY-NC-SA 3.0', 'U. Reading Academic')")
    archive_sha256: str = Field(..., description="SHA-256 cryptographic checksum of original archive")
    total_sequences: int = Field(..., description="Number of distinct video sequences")
    total_frames: int = Field(..., description="Total frame count")
    fps: float = Field(..., description="Native recording frame rate")
    resolution: tuple[int, int] = Field(..., description="(width, height) in pixels")
    is_calibrated: bool = Field(False, description="Whether official camera calibration matrices are provided")
    annotation_types: list[str] = Field(..., description="['bbox', 'track_id', '3d_world', 'head_point']")
```

---

## 3. Standardized Frame Annotation DTO (`FrameAnnotationDTO`)

All dataset adapters (MOT20, PETS 2009, NYGC) parse source formats into this unified structure:

```python
from pydantic import BaseModel, Field

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

class TrackAnnotation(BaseModel):
    track_id: int
    bbox: BoundingBox
    feet_point: tuple[float, float]               # (u, v) bottom-center contact point
    ground_coord_m: tuple[float, float] | None = None # (X_w, Y_w) if calibrated
    velocity_mps: tuple[float, float] | None = None   # (vx, vy) in m/s if calibrated
    confidence: float = 1.0

class FrameAnnotationDTO(BaseModel):
    dataset_name: str
    sequence_id: str
    camera_id: str
    frame_index: int
    timestamp_s: float
    tracks: list[TrackAnnotation] = Field(default_factory=list)
    total_count: int
    consensus_flow_class: int | None = None       # 0: Safe, 1: Congesting, 2: Severe Gridlock
    label_confidence: float | None = None         # Inter-annotator consensus confidence [0.0, 1.0]
```
