"""Authorized, rate-limited REST API routes for the M9.17 evidence-grounded AI assistant."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from crowdflow_dna.api.access import RateWindow, actor
from crowdflow_dna.api.routes.live import _require_local
from crowdflow_dna.assistant.schemas import (
    AssistantContextResponse,
    AssistantConversationResponse,
    AssistantQueryRequest,
    AssistantQueryResponse,
)
from crowdflow_dna.assistant.service import (
    build_assistant_context,
    conversation_store,
    run_assistant_query,
)

router = APIRouter(prefix="/api/assistant", tags=["AI Assistant"])
_assistant_rate_limits = RateWindow(capacity=1024)
_QUERY_LIMIT_PER_MINUTE = 20
_QUERY_WINDOW_SECONDS = 60


@router.get("/context", response_model=AssistantContextResponse)
async def assistant_context(request: Request) -> AssistantContextResponse:
    """Return owner-scoped context choices, provider configuration status, and disclosures."""
    _require_local(request)
    identity = actor(request)
    return await run_in_threadpool(build_assistant_context, identity)


@router.post("/query", response_model=AssistantQueryResponse)
async def assistant_query(payload: AssistantQueryRequest, request: Request) -> AssistantQueryResponse:
    """Answer an operational, predictive, or synthetic question strictly from authorized CrowdDNA evidence."""
    _require_local(request)
    identity = actor(request)
    if not _assistant_rate_limits.accept(
        f"assistant:{identity.username}", _QUERY_LIMIT_PER_MINUTE, _QUERY_WINDOW_SECONDS,
    ):
        raise HTTPException(
            429,
            "Assistant query rate limit reached. Please wait briefly before submitting more questions.",
            headers={"Retry-After": "60"},
        )
    return await run_in_threadpool(run_assistant_query, identity, payload, request=request)


@router.get("/conversations/{conversation_id}", response_model=AssistantConversationResponse)
async def assistant_conversation(conversation_id: UUID, request: Request) -> AssistantConversationResponse:
    """Retrieve bounded conversation turns belonging exclusively to the authenticated caller."""
    _require_local(request)
    identity = actor(request)
    record = conversation_store().get(identity.username, str(conversation_id))
    if record is None:
        raise HTTPException(404, "Conversation not found.")
    return record


@router.delete("/conversations/{conversation_id}", status_code=204, response_class=Response)
async def delete_assistant_conversation(conversation_id: UUID, request: Request) -> Response:
    """Reset and remove an owned conversation history cleanly."""
    _require_local(request)
    identity = actor(request)
    removed = conversation_store().delete(identity.username, str(conversation_id))
    if not removed:
        raise HTTPException(404, "Conversation not found.")
    return Response(status_code=204)
