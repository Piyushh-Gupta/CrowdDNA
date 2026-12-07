"""Live monitoring configuration and bounded resource controls."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GroundControl(BaseModel):
    """Operator-provided coordinates for a surveyed ground plane."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    image_points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    world_points_m: list[tuple[float, float]] = Field(min_length=4, max_length=4)


class SessionConfig(BaseModel):
    """Configuration applied when a live session starts."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source_id: str = Field(min_length=1, max_length=240)
    counting_mode: Literal["discrete_tracking", "hybrid", "standalone_density"] = "discrete_tracking"
    sampling: Literal["fixed", "adaptive"] = "fixed"
    interval: int = Field(default=3, ge=1, le=30)
    stale_after_s: float = Field(default=1.0, ge=0.25, le=10)
    gap_reset_s: float = Field(default=2.0, ge=1, le=15)
    timeout_s: float = Field(default=8.0, ge=1, le=30)
    retries: int = Field(default=3, ge=0, le=10)
    replay_loop: bool = False
    recording: bool = False
    record_seconds: int = Field(default=60, ge=1, le=1800)
    experimental_notifications: bool = False
    persistence_s: float = Field(default=1.0, ge=0, le=30)
    hysteresis_s: float = Field(default=1.0, ge=0, le=30)
    cooldown_s: float = Field(default=15.0, ge=0, le=300)
    calibration: GroundControl | None = None

    @model_validator(mode="after")
    def _validate_notifications(self) -> SessionConfig:
        if self.experimental_notifications and self.sampling != "fixed":
            raise ValueError("Experimental notifications require fixed sampling.")
        return self
