# Milestone M3 — Frozen Shared API & Serialization Contract

## 1. Document Metadata
- **Status**: **FROZEN CANONICAL CONTRACT**
- **Milestone**: Milestone M3 — Real-World Data Foundation & Validation
- **Scope**: FastAPI REST API request/response schemas, DTOs, and error structures.

---

## 2. Shared Response DTOs

```python
from pydantic import BaseModel, Field

class RiskPredictionDTO(BaseModel):
    region_id: int = Field(0, description="0 for macroscopic scene; track ID if localized")
    label: str = Field(..., description="'Safe' | 'Congesting' | 'Severe Gridlock'")
    confidence: float = Field(..., ge=0.0, le=1.0)
    status: str = Field("AVAILABLE", description="AVAILABLE | UNAVAILABLE | INSUFFICIENT_DATA | CALIBRATION_REQUIRED")
    scope: str = Field("SCENE", description="SCENE | REGION | TRACK")
    estimated_density: float | None = Field(None, description="Physical density in ped/m^2 (None if uncalibrated)")
    mean_speed: float | None = Field(None, description="Mean flow speed in m/s (None if uncalibrated)")

class TimelineEntryDTO(BaseModel):
    frame_index: int
    predictions: list[RiskPredictionDTO] = Field(default_factory=list)
    status: str = "AVAILABLE"
    scope: str = "SCENE"
    density_ped_m2: float | None = None
    mean_speed_mps: float | None = None

class ModelInfoDTO(BaseModel):
    model_name: str
    model_version: str
    model_tier: int
    backend: str
    is_calibrated: bool

class JobResponseDTO(BaseModel):
    job_id: str
    status: str
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    result: dict | None = None
```

---

## 3. Endpoints Matrix

- `POST /inference`: Uploads video (`.mp4`, `.avi`), accepts optional calibration config, and enqueues async processing job.
- `GET /jobs/{job_id}`: Retrieves job progress, execution lifecycle, and timeline results.
- `GET /jobs/{job_id}/video`: Streams generated annotated H.264 video.
- `GET /health` & `GET /ready`: System health and model readiness inspection.
