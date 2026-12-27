"""Bounded conversation management and evidence-grounded assistant orchestration."""

from __future__ import annotations

from collections import OrderedDict
import threading
import time
from typing import Any
from uuid import UUID, uuid4

from fastapi import HTTPException, Request
import httpx

from crowdflow_dna.alerts.store import AlertNotFoundError
from crowdflow_dna.api import investigation_archive
from crowdflow_dna.api.access import token_for
from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.security import ROLES, Identity, SecurityStore, security_store
from crowdflow_dna.assistant.provider import get_provider_status, synthesize_answer
from crowdflow_dna.assistant.retrieval import _ADMIN_HEALTH_KEYWORDS, retrieve_evidence, sanitize_untrusted_text
from crowdflow_dna.assistant.schemas import (
    AssistantAvailableContexts,
    AssistantCameraContext,
    AssistantCitation,
    AssistantContextResponse,
    AssistantConversationResponse,
    AssistantConversationTurn,
    AssistantJobContext,
    AssistantQueryRequest,
    AssistantQueryResponse,
    AssistantRecordingContext,
    AssistantScenarioContext,
    AssistantSection,
    AssistantTurnContext,
)
from crowdflow_dna.simulation.store import SimulationNotFound, SimulationStore

MAX_CONVERSATIONS_PER_USER = 16
MAX_TURNS_PER_CONVERSATION = 20
_ROLE_RANK: dict[str, int] = {"viewer": 0, "operator": 1, "admin": 2}


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _revalidate_identity(
    identity: Identity,
    *,
    request: Request | None = None,
    session_token: str | None = None,
    reject_downgrade: bool = False,
) -> Identity:
    """Revalidate account existence, session validity, and live RBAC role against security_store()."""
    store = security_store()
    token: str | None = session_token
    if token is None and request is not None:
        cookie_token = token_for(request)
        if cookie_token:
            token = cookie_token

    if token is not None:
        live_identity = store.identity(token)
        if live_identity is None or live_identity.username != identity.username:
            raise HTTPException(401, "Authentication required.")
    else:
        with store._connect() as connection:
            row = connection.execute(
                "SELECT role FROM users WHERE username=?",
                (identity.username,),
            ).fetchone()
        if row is None or row[0] not in ROLES:
            raise HTTPException(401, "Authentication required.")
        live_identity = Identity(identity.username, row[0], identity.expires_at)

    if reject_downgrade and _ROLE_RANK.get(live_identity.role, -1) < _ROLE_RANK.get(identity.role, -1):
        raise HTTPException(403, "Caller role has changed; re-authentication required.")
    return live_identity


def _scenario_permitted(sim_store: SimulationStore, identity: Identity, scenario_id: str | UUID) -> bool:
    """Check whether identity currently has read access to scenario_id."""
    try:
        parsed = scenario_id if isinstance(scenario_id, UUID) else UUID(str(scenario_id))
        sim_store.scenario(identity, parsed)
    except (SimulationNotFound, ValueError, TypeError):
        return False
    return True


def _verify_explicit_context_authorized(identity: Identity, payload: AssistantQueryRequest) -> None:
    """Enforce live ownership/admin authorization on explicit context IDs before running or persisting."""
    store = security_store()
    if payload.job_id is not None and not store.permits(identity, "job", str(payload.job_id)):
        raise HTTPException(404, "Job not found.")
    if payload.session_id is not None and not store.permits(identity, "live", str(payload.session_id)):
        raise HTTPException(404, "Live session not found.")
    if payload.camera_id is not None and store.cameras.get_camera(identity, str(payload.camera_id)) is None:
        raise HTTPException(404, "Camera not found.")
    if payload.scenario_id is not None:
        sim_store = SimulationStore(store._connect, store._audit)
        if not _scenario_permitted(sim_store, identity, payload.scenario_id):
            raise HTTPException(404, "Simulation scenario not found.")


def _is_citation_authorized(
    store: SecurityStore,
    sim_store: SimulationStore,
    identity: Identity,
    citation: AssistantCitation,
) -> bool:
    """Revalidate current access to a single grounded citation."""
    kind = citation.source_kind
    if kind == "system_health":
        return identity.role == "admin"
    if kind == "job":
        return store.permits(identity, "job", citation.source_id)
    if kind == "recording":
        return store.permits(identity, "live", citation.source_id)
    if kind == "camera":
        return store.cameras.get_camera(identity, citation.source_id) is not None
    if kind == "simulation":
        return _scenario_permitted(sim_store, identity, citation.source_id)
    if kind == "queue":
        return store.queues.get(identity, citation.source_id) is not None
    if kind == "incident":
        try:
            store.alerts.get_incident(identity, citation.source_id)
        except (AlertNotFoundError, ValueError, TypeError):
            return False
        return True
    if kind == "predictive":
        if "job_id=" in citation.workspace_path:
            return store.permits(identity, "job", citation.source_id)
        if "session_id=" in citation.workspace_path:
            return store.permits(identity, "live", citation.source_id)
        return store.permits(identity, "job", citation.source_id) or store.permits(
            identity, "live", citation.source_id,
        )
    return False


def _turn_authorization_issues(
    store: SecurityStore,
    sim_store: SimulationStore,
    identity: Identity,
    turn: AssistantConversationTurn,
) -> set[str]:
    """Identify whether a stored turn exposes system_health or revoked artifacts under identity."""
    issues: set[str] = set()
    has_system_health = any(sec.epistemic_tag == "system_health" for sec in turn.response.sections) or any(
        cit.source_kind == "system_health"
        or cit.epistemic_tag == "system_health"
        or cit.workspace_path == "/admin"
        for cit in turn.response.citations
    )
    if has_system_health and identity.role != "admin":
        issues.add("system_health")

    ctx = turn.context
    if ctx.job_id is not None and not store.permits(identity, "job", ctx.job_id):
        issues.add("artifact")
    if ctx.session_id is not None and not store.permits(identity, "live", ctx.session_id):
        issues.add("artifact")
    if ctx.camera_id is not None and store.cameras.get_camera(identity, ctx.camera_id) is None:
        issues.add("artifact")
    if ctx.scenario_id is not None and not _scenario_permitted(sim_store, identity, ctx.scenario_id):
        issues.add("artifact")

    for cit in turn.response.citations:
        if not _is_citation_authorized(store, sim_store, identity, cit):
            issues.add("system_health" if cit.source_kind == "system_health" else "artifact")

    return issues


def _redact_turn(
    turn: AssistantConversationTurn,
    identity: Identity,
    issues: set[str],
) -> AssistantConversationTurn:
    """Replace restricted summary, sections, citations, and warnings with an RBAC-redacted notice."""
    reasons: list[str] = []
    bullets: list[str] = []
    if "system_health" in issues:
        reasons.append(
            "Administrator system health telemetry in this turn has been redacted because your account "
            f"role ('{identity.role}') no longer holds administrator privileges."
        )
        bullets.append(f"Administrator system_health telemetry withheld for role '{identity.role}'.")
    if "artifact" in issues:
        reasons.append(
            "Previously cached evidence in this turn has been redacted because one or more referenced "
            "CrowdDNA artifacts are no longer accessible to your account."
        )
        bullets.append("Referenced artifact ownership or authorization is no longer valid for this account.")
    redacted_msg = " ".join(reasons)
    redacted_response = turn.response.model_copy(
        update={
            "answer_summary": redacted_msg,
            "sections": [
                AssistantSection(
                    heading="Access Redacted — Authorization Scope Changed",
                    epistemic_tag="limitation",
                    content=redacted_msg,
                    bullets=bullets,
                )
            ],
            "citations": [],
            "evidence_status": "access_denied",
            "limitations": [redacted_msg],
            "warnings": ["Cached turn response redacted after authorization revalidation."],
        }
    )
    return turn.model_copy(update={"response": redacted_response})


def _reauthorize_turns(
    identity: Identity,
    turns: list[AssistantConversationTurn],
) -> tuple[list[AssistantConversationTurn], list[AssistantConversationTurn]]:
    """Reauthorize every turn for identity, returning (sanitized_turns, safe_continuation_history)."""
    store = security_store()
    sim_store = SimulationStore(store._connect, store._audit)
    sanitized: list[AssistantConversationTurn] = []
    continuation_history: list[AssistantConversationTurn] = []

    for turn in turns:
        issues = _turn_authorization_issues(store, sim_store, identity, turn)
        if issues:
            sanitized.append(_redact_turn(turn, identity, issues))
            continue
        sanitized.append(turn)
        lower_q = turn.question.lower()
        if identity.role != "admin" and any(term in lower_q for term in _ADMIN_HEALTH_KEYWORDS):
            continue
        continuation_history.append(turn)

    return sanitized, continuation_history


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

    def get_raw(self, username: str, conversation_id: str) -> AssistantConversationResponse | None:
        """Return a deep copy of an owned conversation without DB revalidation."""
        with self._lock:
            bucket = self._users.get(username)
            if bucket is None or conversation_id not in bucket:
                return None
            return bucket[conversation_id].model_copy(deep=True)

    def get_for_owner(self, username: str, conversation_id: str) -> AssistantConversationResponse | None:
        """Atomically verify conversation_id is not owned by another user and return username's copy if present."""
        with self._lock:
            for owner, bucket in self._users.items():
                if owner != username and conversation_id in bucket:
                    raise HTTPException(404, "Conversation not found.")
            own_bucket = self._users.get(username)
            if own_bucket is None or conversation_id not in own_bucket:
                return None
            return own_bucket[conversation_id].model_copy(deep=True)

    def get(self, username: str, conversation_id: str) -> AssistantConversationResponse | None:
        """Return an owned, live-reauthorized conversation or None if missing or owned by someone else."""
        conv = self.get_raw(username, conversation_id)
        if conv is None:
            return None
        store = security_store()
        if not store.path.exists():
            return conv
        with store._connect() as connection:
            has_users = connection.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None
            if not has_users:
                return conv
            row = connection.execute("SELECT role FROM users WHERE username=?", (username,)).fetchone()
        if row is None or row[0] not in ROLES:
            return None
        live_identity = Identity(username, row[0], 0)
        sanitized_turns, _ = _reauthorize_turns(live_identity, conv.turns)
        return conv.model_copy(update={"turns": sanitized_turns})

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
        """Record a turn under username with atomic cross-user guard and LRU eviction."""
        with self._lock:
            for owner, other_bucket in self._users.items():
                if owner != username and conversation_id in other_bucket:
                    raise HTTPException(404, "Conversation not found.")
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


def build_assistant_context(
    identity: Identity,
    *,
    request: Request | None = None,
    session_token: str | None = None,
) -> AssistantContextResponse:
    """Gather owner-scoped artifacts, provider status, suggested prompts, and disclosures."""
    live_identity = _revalidate_identity(identity, request=request, session_token=session_token)
    store = security_store()
    visible_jobs = store.visible(live_identity, "job")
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

    raw_cams = store.cameras.list_cameras(live_identity)[:30]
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
        live_identity, investigation_archive.Filters(kind="live", limit=30),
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
    raw_scenarios = sim_store.scenarios(live_identity, limit=30, offset=0)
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
    if live_identity.role == "admin":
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


def get_authorized_conversation(
    identity: Identity,
    conversation_id: str | UUID,
    *,
    request: Request | None = None,
    session_token: str | None = None,
    conv_store: ConversationStore | None = None,
) -> AssistantConversationResponse:
    """Retrieve an owned conversation after revalidating live identity and every turn's permissions."""
    live_identity = _revalidate_identity(identity, request=request, session_token=session_token)
    store_backend = conv_store or _conversation_store
    conv = store_backend.get_raw(live_identity.username, str(conversation_id))
    if conv is None:
        raise HTTPException(404, "Conversation not found.")
    sanitized_turns, _ = _reauthorize_turns(live_identity, conv.turns)
    return conv.model_copy(update={"turns": sanitized_turns})


def delete_authorized_conversation(
    identity: Identity,
    conversation_id: str | UUID,
    *,
    request: Request | None = None,
    session_token: str | None = None,
    conv_store: ConversationStore | None = None,
) -> None:
    """Revalidate live identity and atomically delete an owned conversation."""
    live_identity = _revalidate_identity(identity, request=request, session_token=session_token)
    store_backend = conv_store or _conversation_store
    conv_id = str(conversation_id)
    if not store_backend.delete(live_identity.username, conv_id):
        raise HTTPException(404, "Conversation not found.")
    security_store().audit("assistant_conversation_deleted", live_identity.username, conv_id)


def export_authorized_conversation(
    identity: Identity,
    conversation_id: str | UUID,
    *,
    request: Request | None = None,
    session_token: str | None = None,
    conv_store: ConversationStore | None = None,
) -> dict[str, Any]:
    """Export an owned conversation as JSON-serializable dict after live RBAC/artifact revalidation."""
    authorized = get_authorized_conversation(
        identity,
        conversation_id,
        request=request,
        session_token=session_token,
        conv_store=conv_store,
    )
    return authorized.model_dump(mode="json")


def run_assistant_query(
    identity: Identity,
    payload: AssistantQueryRequest,
    *,
    request: Request | None = None,
    session_token: str | None = None,
    transport: httpx.BaseTransport | None = None,
    conv_store: ConversationStore | None = None,
) -> AssistantQueryResponse:
    """Execute one owner-scoped retrieval, synthesis, and conversation turn update with pre/post revalidation."""
    live_identity = _revalidate_identity(
        identity,
        request=request,
        session_token=session_token,
        reject_downgrade=True,
    )
    _verify_explicit_context_authorized(live_identity, payload)

    store_backend = conv_store or _conversation_store
    conv_id = payload.conversation_id or str(uuid4())

    if payload.conversation_id is not None:
        existing = store_backend.get_for_owner(live_identity.username, conv_id)
        if existing is not None:
            _, history_turns = _reauthorize_turns(live_identity, existing.turns)
        else:
            history_turns = []
    else:
        history_turns = []

    bundle = retrieve_evidence(
        live_identity,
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

    # Revalidate live session, role, and artifact authorization after retrieval/synthesis before persisting.
    post_identity = _revalidate_identity(
        live_identity,
        request=request,
        session_token=session_token,
        reject_downgrade=True,
    )
    has_system_health = any(sec.epistemic_tag == "system_health" for sec in bundle.sections) or any(
        cit.source_kind == "system_health"
        or cit.epistemic_tag == "system_health"
        or cit.workspace_path == "/admin"
        for cit in bundle.citations
    )
    if has_system_health and post_identity.role != "admin":
        raise HTTPException(403, "Administrator privileges are no longer active for this query.")

    _verify_explicit_context_authorized(post_identity, payload)
    store = security_store()
    sim_store = SimulationStore(store._connect, store._audit)
    for cit in bundle.citations:
        if not _is_citation_authorized(store, sim_store, post_identity, cit):
            raise HTTPException(403, "Artifact authorization changed during assistant query.")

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
    store_backend.append_turn(post_identity.username, conv_id, turn, now=now)

    store.audit("assistant_query", post_identity.username, f"{conv_id}:{response.evidence_status}")
    return response
