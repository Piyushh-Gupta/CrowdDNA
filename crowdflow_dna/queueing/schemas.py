"""Validated queue geometry, revision, and historical report payloads."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crowdflow_dna.api.operational_models import Shape

QueueDirection = Literal["forward", "reverse"]
QueueEvidenceStatus = Literal["observed", "insufficient_data"]
QueueSessionStatus = Literal["active", "finished", "interrupted"]
MAX_QUEUE_SAMPLES = 600
MAX_QUEUE_EVENTS = 500


class QueueWrite(BaseModel):
    """A polygon and ordered, finite camera-local gates for one queue."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)
    camera_id: UUID
    venue_id: UUID | None = None
    floor_id: UUID | None = None
    event_id: UUID | None = None
    region: Shape
    entry_gate: Shape
    exit_gate: Shape
    service_gate: Shape | None = None
    entry_direction: QueueDirection = "forward"
    exit_direction: QueueDirection = "forward"
    service_direction: QueueDirection = "forward"

    @model_validator(mode="after")
    def validate_roles(self) -> "QueueWrite":
        """Require unambiguous gates and a venue for floor or event links."""
        gates = [self.entry_gate, self.exit_gate]
        if self.service_gate is not None:
            gates.append(self.service_gate)
        if self.region.kind != "zone" or any(gate.kind != "line" for gate in gates):
            raise ValueError("Queue geometry requires one region polygon and finite gates.")
        if len({shape.id for shape in [self.region, *gates]}) != len(gates) + 1:
            raise ValueError("Queue regions and gates require distinct identifiers.")
        if len({tuple(sorted(gate.points)) for gate in gates}) != len(gates):
            raise ValueError("Queue gates require distinct line segments.")
        if self.venue_id is None and (self.floor_id is not None or self.event_id is not None):
            raise ValueError("Queue floor and event links require a venue.")
        return self


class QueueUpdate(QueueWrite):
    """Replace the queue definition if the current revision still matches."""

    expected_revision: int = Field(ge=1)


class QueueDefinition(QueueWrite):
    """An immutable geometry revision with camera and operator provenance."""

    id: UUID
    revision: int = Field(ge=1)
    source_id: str | None = None
    created_at: float = Field(ge=0, allow_inf_nan=False)
    created_by: str
    retired: bool = False


class QueueSession(BaseModel):
    """A recorded queue run tied to a single camera session and geometry revision."""

    session_id: UUID
    revision: int
    started_at: float
    updated_at: float
    status: QueueSessionStatus
    runtime_state: str | None = None
    recording_available: bool = False


class QueueSessionReport(QueueSession):
    """Bounded measured results and the exact geometry evaluated for the run."""

    definition: QueueDefinition
    clock: str
    measurement_status: QueueEvidenceStatus
    limits: dict[str, int | float | bool]
    summary: dict[str, Any]
    series: list[dict[str, Any]] = Field(max_length=MAX_QUEUE_SAMPLES)
    events: list[dict[str, Any]] = Field(max_length=MAX_QUEUE_EVENTS)
