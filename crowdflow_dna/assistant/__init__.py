"""Evidence-grounded CrowdDNA AI assistant services with lazy exports to avoid circular imports."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AssistantContextResponse": ("crowdflow_dna.assistant.schemas", "AssistantContextResponse"),
    "AssistantConversationResponse": ("crowdflow_dna.assistant.schemas", "AssistantConversationResponse"),
    "AssistantQueryRequest": ("crowdflow_dna.assistant.schemas", "AssistantQueryRequest"),
    "AssistantQueryResponse": ("crowdflow_dna.assistant.schemas", "AssistantQueryResponse"),
    "ConversationStore": ("crowdflow_dna.assistant.service", "ConversationStore"),
    "build_assistant_context": ("crowdflow_dna.assistant.service", "build_assistant_context"),
    "conversation_store": ("crowdflow_dna.assistant.service", "conversation_store"),
    "delete_authorized_conversation": ("crowdflow_dna.assistant.service", "delete_authorized_conversation"),
    "export_authorized_conversation": ("crowdflow_dna.assistant.service", "export_authorized_conversation"),
    "get_authorized_conversation": ("crowdflow_dna.assistant.service", "get_authorized_conversation"),
    "get_provider_status": ("crowdflow_dna.assistant.provider", "get_provider_status"),
    "retrieve_evidence": ("crowdflow_dna.assistant.retrieval", "retrieve_evidence"),
    "run_assistant_query": ("crowdflow_dna.assistant.service", "run_assistant_query"),
    "sanitize_untrusted_text": ("crowdflow_dna.assistant.retrieval", "sanitize_untrusted_text"),
    "synthesize_answer": ("crowdflow_dna.assistant.provider", "synthesize_answer"),
    "validate_provider_claims": ("crowdflow_dna.assistant.retrieval", "validate_provider_claims"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = spec
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
