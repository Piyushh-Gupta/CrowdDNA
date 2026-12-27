"""Strict Pydantic v2 schemas for the M9.17 evidence-grounded AI assistant."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

ProviderKind = Literal["disabled", "openai_compatible", "ollama", "anthropic", "gemini"]
ContextProviderMode = Literal["grounded_deterministic", "external_llm", "unavailable_provider"]
QueryProviderMode = Literal["grounded_deterministic", "external_llm", "provider_error"]
DeliveryStatus = Literal[
    "not_attempted",
    "transmission_attempted",
    "transmission_confirmed",
    "unknown_delivery",
]
EpistemicTag = Literal[
    "measured",
    "estimated",
    "historical",
    "experimental",
    "synthetic",
    "system_health",
    "limitation",
]
CitationSourceKind = Literal[
    "job",
    "camera",
    "recording",
    "queue",
    "incident",
    "predictive",
    "simulation",
    "system_health",
]
EvidenceStatus = Literal["grounded", "partial", "insufficient_evidence", "access_denied"]


class AssistantProviderStatus(BaseModel):
    """Sanitized status of the configured assistant synthesis provider."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderKind
    configured: bool
    model: str | None = None
    mode: ContextProviderMode
    external_sharing_allowed: bool
    disclosure: str


class AssistantJobContext(BaseModel):
    """Authorized offline analysis job summary for context selection."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    status: str
    counting_mode: str | None = None


class AssistantCameraContext(BaseModel):
    """Authorized camera registry summary for context selection."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    state: str
    source_kind: str


class AssistantRecordingContext(BaseModel):
    """Authorized live session or recording summary for context selection."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    camera_id: str | None = None
    media_state: str


class AssistantScenarioContext(BaseModel):
    """Authorized synthetic simulation scenario summary for context selection."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    revision: int


class AssistantAvailableContexts(BaseModel):
    """Owner-scoped CrowdDNA artifacts available to ground assistant queries."""

    model_config = ConfigDict(extra="forbid")

    jobs: list[AssistantJobContext] = Field(default_factory=list)
    cameras: list[AssistantCameraContext] = Field(default_factory=list)
    recordings: list[AssistantRecordingContext] = Field(default_factory=list)
    scenarios: list[AssistantScenarioContext] = Field(default_factory=list)


class AssistantContextResponse(BaseModel):
    """Context inventory, provider status, and disclosures for the AI assistant."""

    model_config = ConfigDict(extra="forbid")

    provider: AssistantProviderStatus
    available_contexts: AssistantAvailableContexts
    suggested_questions: list[str] = Field(default_factory=list)
    disclosures: list[str] = Field(default_factory=list)


class AssistantQueryRequest(BaseModel):
    """Validated read-only assistant query scoped by optional artifact IDs."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1500)
    conversation_id: str | None = None
    job_id: UUID | None = None
    session_id: UUID | None = None
    camera_id: UUID | None = None
    scenario_id: UUID | None = None
    allow_external_provider: bool = False

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def _validate_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return str(UUID(value))
        except (TypeError, ValueError) as exc:
            raise ValueError("conversation_id must be a valid UUID.") from exc


class AssistantSection(BaseModel):
    """Epistemic-tagged section within an assistant response."""

    model_config = ConfigDict(extra="forbid")

    heading: str
    epistemic_tag: EpistemicTag
    content: str
    bullets: list[str] = Field(default_factory=list)


class AssistantCitation(BaseModel):
    """Traceable workspace citation linking an assistant claim to CrowdDNA evidence."""

    model_config = ConfigDict(extra="forbid")

    source_kind: CitationSourceKind
    source_id: str
    label: str
    epistemic_tag: EpistemicTag
    timestamp_s: float | None = None
    occurred_at: float | None = None
    workspace_path: str
    excerpt: str


class AssistantProviderUsed(BaseModel):
    """Disclosure describing which synthesis mode produced the assistant answer."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    mode: QueryProviderMode
    model: str | None = None
    external_data_shared: bool
    delivery_status: DeliveryStatus = "not_attempted"
    disclosure: str


class AssistantQueryResponse(BaseModel):
    """Structured, citation-backed response from the read-only assistant."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    turn_id: str
    created_at: float
    answer_summary: str
    sections: list[AssistantSection] = Field(default_factory=list)
    citations: list[AssistantCitation] = Field(default_factory=list)
    evidence_status: EvidenceStatus
    provider_used: AssistantProviderUsed
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AssistantTurnContext(BaseModel):
    """Explicit artifact context attached to a conversation turn."""

    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    session_id: str | None = None
    camera_id: str | None = None
    scenario_id: str | None = None


class AssistantConversationTurn(BaseModel):
    """Single user question and grounded assistant response in a conversation."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str
    created_at: float
    question: str
    context: AssistantTurnContext
    response: AssistantQueryResponse


class AssistantConversationResponse(BaseModel):
    """Bounded per-user conversation transcript."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    created_at: float
    updated_at: float
    turns: list[AssistantConversationTurn] = Field(default_factory=list)
