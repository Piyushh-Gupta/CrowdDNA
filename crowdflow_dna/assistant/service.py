"""Bounded conversation management and evidence-grounded assistant orchestration."""

from __future__ import annotations

from collections import OrderedDict
import threading
import time
from uuid import uuid4

from fastapi import HTTPException, Request
import httpx

from crowdflow_dna.api import investigation_archive
from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.security import Identity, security_store
from crowdflow_dna.assistant.provider import get_provider_status, synthesize_answer
from crowdflow_dna.assistant.retrieval import retrieve_evidence, sanitize_untrusted_text
from crowdflow_dna.assistant.schemas import (
    AssistantAvailableContexts,
    AssistantCameraContext,
    AssistantContextResponse,
    AssistantConversationResponse,
    AssistantConversationTurn,
    AssistantJobContext,
    AssistantQueryRequest,
    AssistantQueryResponse,
    AssistantRecordingContext,
    AssistantScenarioContext,
    AssistantTurnContext,
)
from crowdflow_dna.simulation.store import SimulationStore

MAX_CONVERSATIONS_PER_USER = 16
MAX_TURNS_PER_CONVERSATION = 20


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


class ConversationStore:
    """Thread-safe bounded in-memory conversation storage partitioned strictly by username."""

    def __init__(
        self,
        *,
        max_conversations: int = MAX_CONVERSATIONS_PER_USER,
        max_turns: int = MAX_TURNS_PER_CONVERSATION,
    ) -> None:
        self._max_conversations = max(1, max_conversations)
        self._max_turns = max(1, max_turns)
        self._lock = threading.Lock()
        self._users: dict[str, OrderedDict[str, AssistantConversationResponse]] = {}

    def owner_of(self, conversation_id: str) -> str | None:
        """Return the owning username if conversation_id exists."""
        with self._lock:
            for owner, bucket in self._users.items():
                if conversation_id in bucket:
                    return owner
        return None

    def get(self, username: str, conversation_id: str) -> AssistantConversationResponse | None:
        """Return an owned conversation or None if missing or owned by someone else."""
        with self._lock:
            bucket = self._users.get(username)
            if bucket is None or conversation_id not in bucket:
                return None
            conv = bucket[conversation_id]
            return conv.model_copy(deep=True)

    def delete(self, username: str, conversation_id: str) -> bool:
        """Delete an owned conversation and return True if removed."""
        with self._lock:
            bucket = self._users.get(username)
            if bucket is None or conversation_id not in bucket:
                return False
            del bucket[conversation_id]
            return True

    def append_turn(
        self,
        username: str,
        conversation_id: str,
        turn: AssistantConversationTurn,
        *,
        now: float,
    ) -> AssistantConversationResponse:
        """Record a turn under username with LRU eviction across conversations and turns."""
        with self._lock:
            bucket = self._users.setdefault(username, OrderedDict())
            existing = bucket.pop(conversation_id, None)
            if existing is None:
                turns = [turn]
                created_at = now
            else:
                turns = [*existing.turns, turn][-self._max_turns :]
                created_at = existing.created_at
            updated = AssistantConversationResponse(
                conversation_id=conversation_id,
                created_at=created_at,
                updated_at=now,
                turns=turns,
            )
            bucket[conversation_id] = updated
            while len(bucket) > self._max_conversations:
                bucket.popitem(last=False)
            return updated.model_copy(deep=True)

    def clear_all(self) -> None:
        """Reset all stored conversations (intended for isolated tests)."""
        with self._lock:
            self._users.clear()


_conversation_store = ConversationStore()


def conversation_store() -> ConversationStore:
    """Return the process-wide bounded conversation store."""
    return _conversation_store


def build_assistant_context(identity: Identity) -> AssistantContextResponse:
    """Gather owner-scoped artifacts, provider status, suggested prompts, and disclosures."""
    store = security_store()
    visible_jobs = store.visible(identity, "job")
    raw_jobs = get_job_manager().list_jobs(summary=True, visible=visible_jobs)[:30]
    jobs = [
        AssistantJobContext(
            id=str(job.job_id),
            label=sanitize_untrusted_text(job.source_filename or f"Upload {str(job.job_id)[:8]}", max_len=90),
            status=str(getattr(job.status, "value", job.status)),
            counting_mode=job.counting_mode,
        )
        for job in raw_jobs
    ]

    raw_cams = store.cameras.list_cameras(identity)[:30]
    cameras = [
        AssistantCameraContext(
            id=str(cam["id"]),
            label=sanitize_untrusted_text(cam.get("display_name") or str(cam["id"]), max_len=90),
            state="disabled" if not cam.get("enabled", True) else ("unmonitored" if not cam.get("last_session_id") else "registered"),
            source_kind=str(cam.get("source_kind") or "unknown"),
        )
        for cam in raw_cams
    ]

    raw_recs = investigation_archive.list_artifacts(
        identity, investigation_archive.Filters(kind="live", limit=30),
    ).get("artifacts", [])
    recordings = [
        AssistantRecordingContext(
            id=str(rec["id"]),
            label=sanitize_untrusted_text(rec.get("title") or f"Recording {str(rec['id'])[:8]}", max_len=90),
            camera_id=str(rec["camera_id"]) if rec.get("camera_id") else None,
            media_state=str(rec.get("media_state") or "unavailable"),
        )
        for rec in raw_recs
    ]

    sim_store = SimulationStore(store._connect, store._audit)
    raw_scenarios = sim_store.scenarios(identity, limit=30, offset=0)
    scenarios = [
        AssistantScenarioContext(
            id=str(sc.id),
            label=sanitize_untrusted_text(sc.name, max_len=90),
            revision=int(sc.revision),
        )
        for sc in raw_scenarios
    ]

    suggested: list[str] = [
        "What are the latest crowd occupancy measurements and tracking counts?",
        "Were any alerts, incidents, or queue wait events recorded recently?",
        "What short-horizon forecast and experimental temporal anomalies are available?",
    ]
    if cameras or recordings:
        suggested.append("Summarize historical recordings, queue waits, and observation continuity breaks.")
    if scenarios:
        suggested.append("Summarize this synthetic scenario separately from real operational footage.")
    if identity.role == "admin":
        suggested.append("Summarize application health, worker queues, and degraded dependencies.")

    provider_status = get_provider_status()
    disclosures = [
        "Read-only grounded assistant: responses cite only authorized CrowdDNA records within your RBAC scope and never modify accounts, alerts, or recordings.",
        "Measured/estimated operational telemetry, experimental predictive indicators (M11 human validation pending), and synthetic simulations remain strictly separated.",
    ]
    if not provider_status.external_sharing_allowed:
        disclosures.append(
            "External LLM sharing is disabled unless configured cleanly and explicitly opted in per request; raw video frames and credentials are never shared."
        )

    return AssistantContextResponse(
        provider=provider_status,
        available_contexts=AssistantAvailableContexts(
            jobs=jobs,
            cameras=cameras,
            recordings=recordings,
            scenarios=scenarios,
        ),
        suggested_questions=suggested,
        disclosures=disclosures,
    )


def run_assistant_query(
    identity: Identity,
    payload: AssistantQueryRequest,
    *,
    request: Request | None = None,
    transport: httpx.BaseTransport | None = None,
    conv_store: ConversationStore | None = None,
) -> AssistantQueryResponse:
    """Execute one owner-scoped retrieval, synthesis, and conversation turn update."""
    store_backend = conv_store or _conversation_store
    conv_id = payload.conversation_id or str(uuid4())

    if payload.conversation_id is not None:
        owner = store_backend.owner_of(conv_id)
        if owner is not None and owner != identity.username:
            raise HTTPException(404, "Conversation not found.")
        existing = store_backend.get(identity.username, conv_id)
        history_turns = existing.turns if existing is not None else []
    else:
        history_turns = []

    bundle = retrieve_evidence(
        identity,
        payload,
        history_turns=history_turns,
        request=request,
    )
    summary, provider_used, provider_warnings = synthesize_answer(
        payload.question,
        bundle,
        allow_external_provider=payload.allow_external_provider,
        transport=transport,
    )

    now = time.time()
    turn_id = str(uuid4())
    warnings = _dedupe([*bundle.warnings, *provider_warnings])
    response = AssistantQueryResponse(
        conversation_id=conv_id,
        turn_id=turn_id,
        created_at=now,
        answer_summary=summary,
        sections=bundle.sections,
        citations=bundle.citations,
        evidence_status=bundle.evidence_status,
        provider_used=provider_used,
        limitations=bundle.limitations,
        warnings=warnings,
    )
    turn = AssistantConversationTurn(
        turn_id=turn_id,
        created_at=now,
        question=payload.question,
        context=AssistantTurnContext(
            job_id=str(payload.job_id) if payload.job_id else None,
            session_id=str(payload.session_id) if payload.session_id else None,
            camera_id=str(payload.camera_id) if payload.camera_id else None,
            scenario_id=str(payload.scenario_id) if payload.scenario_id else None,
        ),
        response=response,
    )
    store_backend.append_turn(identity.username, conv_id, turn, now=now)

    security_store().audit("assistant_query", identity.username, f"{conv_id}:{response.evidence_status}")
    return response
