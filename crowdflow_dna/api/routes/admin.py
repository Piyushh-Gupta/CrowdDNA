"""Administrator system health, account governance, audit logs, and safe actions."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Body, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from crowdflow_dna.alerts.evaluator import alert_evaluator
from crowdflow_dna.api.access import actor
from crowdflow_dna.api.admin_health import collect_admin_overview
from crowdflow_dna.api.jobs.manager import InvalidJobStateError, get_job_manager
from crowdflow_dna.api.routes.live import _require_local, camera_session_snapshot, session_if_present
from crowdflow_dna.api.security import Identity, Role, security_store
from crowdflow_dna.api.storage import artifact_id

router = APIRouter(prefix="/api/admin", tags=["Administration"])

AdminAction = Literal[
    "prune_expired_sessions",
    "cancel_offline_job",
    "stop_camera_session",
    "db_checkpoint",
]
_ACTIVE_SESSION_STATES = frozenset({"connecting", "streaming", "reconnecting", "paused", "stopping"})


class RoleUpdate(BaseModel):
    """Payload for changing a user's RBAC role."""

    model_config = ConfigDict(extra="forbid")
    role: Role


class AdminActionRequest(BaseModel):
    """Optional bounded target selector for administrative operational actions."""

    model_config = ConfigDict(extra="forbid")
    target_id: str | None = Field(default=None, min_length=1, max_length=128)


def _require_admin(request: Request) -> Identity:
    identity = actor(request)
    if identity.role != "admin":
        raise HTTPException(403, "Administrator access required.")
    return identity


@router.get("/overview")
def admin_overview(request: Request) -> dict[str, Any]:
    """Return aggregated system health, hardware telemetry, workers, cameras, and errors."""
    _require_local(request)
    _require_admin(request)
    return collect_admin_overview(request)


@router.get("/accounts")
def list_accounts(request: Request) -> dict[str, Any]:
    """List local accounts and role counts without exposing salts or password hashes."""
    _require_local(request)
    _require_admin(request)
    accounts = security_store().list_accounts()
    role_summary = {"admin": 0, "operator": 0, "viewer": 0}
    for account in accounts:
        role = account.get("role")
        if role in role_summary:
            role_summary[role] += 1
    active_sessions_total = sum(int(account.get("active_sessions", 0)) for account in accounts)
    return {
        "accounts": accounts,
        "total": len(accounts),
        "role_summary": role_summary,
        "summary": {
            "total": len(accounts),
            "admin": role_summary["admin"],
            "operator": role_summary["operator"],
            "viewer": role_summary["viewer"],
            "active_sessions": active_sessions_total,
        },
    }


@router.patch("/accounts/{username}/role")
def update_account_role(username: str, payload: RoleUpdate, request: Request) -> dict[str, Any]:
    """Change another account's role, revoking its active sessions when changed."""
    _require_local(request)
    admin_identity = _require_admin(request)
    if not username.strip() or len(username) > 64:
        raise HTTPException(400, "Account name is invalid.")
    try:
        return security_store().update_user_role(username, payload.role, actor=admin_identity.username)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("/audit-logs")
def get_audit_logs(
    request: Request,
    search: str = Query(default="", max_length=120),
    event: str | None = Query(default=None, max_length=64),
    actor_name: str | None = Query(default=None, alias="actor", max_length=64),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=100_000),
) -> dict[str, Any]:
    """Return paginated, filtered, and secret-redacted audit records."""
    _require_local(request)
    _require_admin(request)
    return security_store().list_audit_logs(
        search=search,
        event=event,
        actor_name=actor_name,
        limit=limit,
        offset=offset,
    )


@router.post("/actions/{action}")
def execute_admin_action(
    action: AdminAction,
    request: Request,
    payload: AdminActionRequest | None = Body(default=None),
) -> dict[str, Any]:
    """Execute a strictly allowlisted administrative recovery or maintenance action."""
    _require_local(request)
    admin_identity = _require_admin(request)
    store = security_store()
    target_id = payload.target_id.strip() if payload and payload.target_id else None

    if action == "prune_expired_sessions":
        if target_id is not None:
            raise HTTPException(422, "target_id is not accepted for prune_expired_sessions.")
        deleted = store.prune_expired_sessions(admin_identity.username)
        return {
            "action": action,
            "status": "completed",
            "detail": f"Pruned {deleted} expired session(s).",
            "affected_count": deleted,
        }

    if action == "db_checkpoint":
        if target_id is not None:
            raise HTTPException(422, "target_id is not accepted for db_checkpoint.")
        result = store.wal_checkpoint(admin_identity.username)
        return {
            "action": action,
            "status": "completed",
            "detail": (
                f"WAL checkpoint finished (busy={result['busy']}, "
                f"log_frames={result['log_frames']}, checkpointed={result['checkpointed_frames']})."
            ),
            "affected_count": int(result["checkpointed_frames"]),
        }

    if action == "cancel_offline_job":
        if not target_id:
            raise HTTPException(422, "target_id is required for cancel_offline_job.")
        try:
            job_id = artifact_id("job", target_id)
        except ValueError:
            raise HTTPException(422, "Invalid offline job identifier.") from None
        try:
            cancelled = get_job_manager().cancel_job(job_id)
        except InvalidJobStateError as exc:
            raise HTTPException(409, str(exc)) from None
        if cancelled is None:
            raise HTTPException(404, "Offline job not found.")
        store.audit("admin_cancelled_offline_job", admin_identity.username, job_id)
        return {
            "action": action,
            "status": "completed",
            "detail": f"Cancelled offline job {job_id}.",
            "affected_count": 1,
        }

    # action == "stop_camera_session"
    if not target_id:
        raise HTTPException(422, "target_id is required for stop_camera_session.")
    try:
        target_uuid = str(UUID(target_id))
    except ValueError:
        raise HTTPException(422, "Invalid camera or session identifier.") from None

    cam = store.cameras.get_camera(admin_identity, target_uuid)
    if cam is not None:
        active_session, snap = camera_session_snapshot(cam["id"], cam.get("last_session_id"))
        if active_session is None or snap is None or snap.get("state") not in _ACTIVE_SESSION_STATES:
            raise HTTPException(409, "Camera has no active monitoring session.")
        try:
            active_session.stop()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        alert_evaluator.invalidate_scope(f"{cam['id']}:")
        store.audit("admin_stopped_camera_session", admin_identity.username, f"{cam['id']}:{active_session.id}")
        return {
            "action": action,
            "status": "completed",
            "detail": f"Stopped monitoring session {active_session.id} for camera {cam['id']}.",
            "affected_count": 1,
        }

    live_session = session_if_present(target_uuid)
    if live_session is None:
        raise HTTPException(404, "Camera or active live session not found.")
    snap = live_session.snapshot(include_frame=False)
    if snap.get("state") not in _ACTIVE_SESSION_STATES:
        raise HTTPException(409, "Live session is not active.")
    try:
        live_session.stop()
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    scope_prefix = f"{live_session.camera_id or live_session.id}:"
    alert_evaluator.invalidate_scope(scope_prefix)
    store.audit("admin_stopped_camera_session", admin_identity.username, f"{scope_prefix}{live_session.id}")
    return {
        "action": action,
        "status": "completed",
        "detail": f"Stopped live session {live_session.id}.",
        "affected_count": 1,
    }
