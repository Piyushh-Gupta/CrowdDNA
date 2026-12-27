"""Authentication, account administration and artifact migration routes."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from crowdflow_dna.api.access import actor, token_for
from crowdflow_dna.api.routes.live import _require_local
from crowdflow_dna.api.security import COOKIE, SESSION_SECONDS, Identity, Role, csrf_token, security_store
from crowdflow_dna.api.storage import artifact_id, artifact_roots, retention_inventory, storage_status
from crowdflow_dna.api.jobs.manager import get_job_manager

router = APIRouter(prefix="/api", tags=["Security"])


def _require_admin(request: Request) -> Identity:
    identity = actor(request)
    if identity.role != "admin":
        raise HTTPException(403, "Administrator access required.")
    return identity


class Credentials(BaseModel):
    """User-provided sign-in information."""

    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-z0-9][a-z0-9_.-]+$")
    password: SecretStr

    @field_validator("password")
    @classmethod
    def check_password_size(cls, value: SecretStr) -> SecretStr:
        """Bound work on untrusted credentials."""
        if not 1 <= len(value.get_secret_value()) <= 256:
            raise ValueError("Password length is invalid.")
        return value


class Account(Credentials):
    """An administrator-created account."""

    role: Role


class Migration(BaseModel):
    """Explicit assignment of persisted legacy artifacts to an account."""

    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=3, max_length=64)
    artifact_ids: list[str] = Field(min_length=1, max_length=100)


@router.post("/auth/login")
def login(credentials: Credentials, request: Request, response: Response) -> dict:
    """Authenticate and issue a host-only session cookie."""
    store = security_store()
    result = store.login(credentials.username, credentials.password.get_secret_value())
    if result is None:
        raise HTTPException(401, "Invalid credentials.")
    token, identity = result
    previous = token_for(request)
    if previous and store.identity(previous) is not None:
        store.revoke(previous, identity.username)
    response.set_cookie(
        COOKIE, token, httponly=True, samesite="strict", max_age=SESSION_SECONDS,
        secure=request.url.scheme == "https", path="/",
    )
    return {**asdict(identity), "csrf": csrf_token(token)}


@router.get("/auth/session")
def session(request: Request) -> dict:
    """Report current account and the session's request-verification token."""
    return {**asdict(actor(request)), "csrf": csrf_token(token_for(request))}


@router.post("/auth/logout", status_code=204, response_class=Response)
def logout(request: Request) -> Response:
    """Revoke the session and remove the browser cookie."""
    security_store().revoke(token_for(request), actor(request).username)
    response = Response(status_code=204)
    response.delete_cookie(COOKIE, path="/", secure=request.url.scheme == "https", httponly=True, samesite="strict")
    return response


@router.post("/admin/accounts", status_code=201, response_class=Response)
def create_account(account: Account, request: Request) -> Response:
    """Create an account with a named role."""
    _require_local(request)
    admin_identity = _require_admin(request)
    try:
        security_store().create_user(account.username, account.role, account.password.get_secret_value(),
                                     actor=admin_identity.username)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    return Response(status_code=201)


@router.delete("/admin/accounts/{username}/sessions", status_code=204, response_class=Response)
def revoke_account(username: str, request: Request) -> Response:
    """Revoke every session of the specified account."""
    _require_local(request)
    admin_identity = _require_admin(request)
    if len(username) > 64:
        raise HTTPException(400, "Account name is invalid.")
    security_store().revoke("", admin_identity.username, account=username)
    return Response(status_code=204)


@router.post("/admin/migrate/{kind}")
def migrate(kind: str, assignments: Migration, request: Request) -> dict[str, list[str]]:
    """Assign ownership to explicit existing records without modifying their files."""
    _require_local(request)
    admin_identity = _require_admin(request)
    if kind not in {"job", "live"}:
        raise HTTPException(404, "Artifact kind is invalid.")
    base = artifact_roots()[kind]
    try:
        ids = [artifact_id(kind, item) for item in assignments.artifact_ids]
    except ValueError:
        raise HTTPException(400, "Artifact identifier is invalid.") from None
    name = "job.json" if kind == "job" else "session.json"
    for artifact in ids:
        metadata = base / artifact / name
        if metadata.resolve() != metadata or not metadata.is_file():
            raise HTTPException(404, "An artifact is unavailable.")
    try:
        security_store().claim_many(kind, ids, assignments.username, admin_identity.username)
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    return {"assigned": ids}


@router.get("/admin/operations")
def operations(request: Request) -> dict:
    """Return aggregate queue and storage pressure to administrators."""
    _require_local(request)
    _require_admin(request)
    return {"storage": storage_status(), "queue": get_job_manager().queue_status(),
            "http": request.state.http_metrics(),
            "retention_candidates": retention_inventory()}
