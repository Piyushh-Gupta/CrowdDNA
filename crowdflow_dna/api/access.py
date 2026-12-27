"""Request authorization, origin policy and bounded traffic controls."""

from __future__ import annotations

from collections import OrderedDict
import logging
import os
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from crowdflow_dna.config import MAX_FILE_SIZE_MB
from crowdflow_dna.api.security import COOKIE, Identity, csrf_token, security_store
from crowdflow_dna.api.storage import artifact_id

_PUBLIC = {"/health", "/health/live", "/health/ready", "/api/auth/login"}
_ROOTS = {"api", "inference", "jobs", "health", "version", "docs", "redoc", "openapi.json", "realtime", "system"}
_SAFE = {"GET", "HEAD", "OPTIONS"}
_ARTIFACT = re.compile(r"^/(jobs|api/live/sessions)/([^/]+)(?:/|$)")
_OPERATIONS_ARTIFACT = re.compile(r"^/api/operations/(job|live)/([^/]+)(?:/|$)")
_FLOORPLAN_UPLOAD = re.compile(r"^/api/venues/[0-9a-fA-F-]{36}/floors/[0-9a-fA-F-]{36}/floorplan$")
_FLOORPLAN_UPLOAD_MAX_BYTES = 10 * 1024 * 1024 + 65536
_LOCAL = {"127.0.0.1", "localhost", "::1"}
_log = logging.getLogger(__name__)


class RateWindow:
    """Bounded per-key sliding windows for login and request budgets."""

    def __init__(self, capacity: int = 4096) -> None:
        self.capacity = capacity
        self.entries: OrderedDict[str, list[float]] = OrderedDict()
        self.lock = threading.Lock()

    def accept(self, key: str, maximum: int, seconds: int) -> bool:
        """Reserve one request in the sliding window."""
        now = time.monotonic()
        with self.lock:
            recent = self.entries.pop(key, [])
            recent = [stamp for stamp in recent if stamp > now - seconds]
            allowed = len(recent) < maximum
            if allowed:
                recent.append(now)
            self.entries[key] = recent
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
            return allowed


def token_for(connection: HTTPConnection) -> str:
    """Read an opaque browser session token."""
    return connection.cookies.get(COOKIE, "")


def origins() -> list[str]:
    """Return exact configured origins for authenticated clients."""
    configured = os.getenv("CROWDDNA_CORS_ORIGINS")
    if configured is None:
        return ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000", "http://127.0.0.1:8000"]
    allowed = []
    for entry in configured.split(","):
        entry = entry.strip()
        parsed = urlsplit(entry)
        if (
            parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username
            and not parsed.password and not parsed.path and not parsed.query and not parsed.fragment
        ):
            allowed.append(entry)
    return allowed


def actor(connection: HTTPConnection) -> Identity:
    """Return the authenticated actor attached at the ASGI boundary."""
    identity = getattr(connection.state, "identity", None)
    if identity is None:
        raise HTTPException(401, "Authentication required.")
    return identity


class AccessBoundary:
    """Authorize API traffic before route work or multipart parsing."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.limits = RateWindow()
        self.uploads = threading.BoundedSemaphore(4)
        self.metrics_lock = threading.Lock()
        self.request_count = 0
        self.request_errors = 0
        self.elapsed_ms = 0.0

    def metrics(self) -> dict[str, int | float]:
        """Summarize completed HTTP requests without retaining user information."""
        with self.metrics_lock:
            return {"requests": self.request_count, "errors": self.request_errors,
                    "mean_response_start_ms": round(self.elapsed_ms / max(self.request_count, 1), 2)}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        connection = HTTPConnection(scope)
        path = scope["path"].rstrip("/") or "/"
        websocket = scope["type"] == "websocket"
        method = "WS" if websocket else scope["method"]
        protected = websocket or (path.split("/", 2)[1] in _ROOTS and (path, method) != ("/inference", "GET"))
        request_id = secrets.token_hex(12)
        started = time.perf_counter()
        connection.state.http_metrics = self.metrics

        async def secured_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                if protected:
                    latency = (time.perf_counter() - started) * 1000
                    with self.metrics_lock:
                        self.request_count += 1
                        self.request_errors += message["status"] >= 400
                        self.elapsed_ms += latency
                    if method not in _SAFE or message["status"] >= 500:
                        _log.info("request id=%s method=%s status=%s response_ms=%.2f",
                                  request_id, method, message["status"], latency)
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                headers["Content-Security-Policy"] = (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data: blob:; media-src 'self' blob:; object-src 'none'; "
                    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
                )
                if protected and not (path.endswith("/floorplan/image") and "cache-control" in headers):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        async def deny(status: int, detail: str) -> None:
            _log.info("request_denied id=%s status=%s", request_id, status)
            if websocket:
                await send({"type": "websocket.close", "code": 1008})
            else:
                headers = {"Retry-After": "60"} if status == 429 else None
                await JSONResponse({"detail": detail}, status, headers=headers)(scope, receive, secured_send)

        host = connection.headers.get("host", "")
        try:
            parsed_host = urlsplit("//" + host)
            hostname = parsed_host.hostname if not (parsed_host.username or parsed_host.path or parsed_host.query) else None
            configured_hosts = set(os.getenv("CROWDDNA_TRUSTED_HOSTS", "").split(",")) - {""}
        except ValueError:
            hostname = None
            configured_hosts = set()
        if hostname not in _LOCAL | configured_hosts:
            await deny(400, "Request authority is invalid.")
            return
        origin = connection.headers.get("origin")
        accepted_origins = origins() + [f"http://{host}", f"https://{host}"]
        if origin is not None and origin not in accepted_origins:
            await deny(403, "Request origin is not allowed.")
            return
        if protected and method != "OPTIONS":
            peer = connection.client.host if connection.client else "unknown"
            login = path == "/api/auth/login"
            if not self.limits.accept(f"request:{peer}", 360, 60) or (
                login and not self.limits.accept(f"login:{peer}", 10, 60)
            ):
                await deny(429, "Request limit reached.")
                return
            if path not in _PUBLIC or websocket:
                token = token_for(connection)
                store = security_store()
                match = _ARTIFACT.match(path) or _OPERATIONS_ARTIFACT.match(path)
                permitted = False
                if match:
                    namespace, supplied = match.groups()
                    kind = "job" if namespace in {"jobs", "job"} else "live"
                    try:
                        artifact = artifact_id(kind, supplied)
                    except ValueError:
                        identity = await run_in_threadpool(store.identity, token)
                    else:
                        identity, permitted = await run_in_threadpool(store.authorize_artifact, token, kind, artifact)
                else:
                    identity = await run_in_threadpool(store.identity, token)
                if identity is None:
                    await deny(401, "Authentication required.")
                    return
                connection.state.identity = identity
                if not websocket and method not in _SAFE:
                    csrf = connection.headers.get("x-crowddna-csrf", "")
                    if not secrets.compare_digest(csrf.encode(), csrf_token(token).encode()):
                        await deny(403, "Request verification failed.")
                        return
                if path.startswith("/api/admin") and identity.role != "admin":
                    await deny(403, "Administrator access required.")
                    return
                if path in {"/system/diagnostics", "/api/live/diagnostics"} and identity.role == "viewer":
                    await deny(403, "Operator access required.")
                    return
                if (
                    method not in _SAFE
                    and not websocket
                    and not path.startswith(("/api/auth/", "/api/assistant/"))
                    and identity.role == "viewer"
                ):
                    await deny(403, "Operator access required.")
                    return
                if match and not permitted:
                    await deny(404, "Artifact not found.")
                    return

        if path == "/inference":
            limit = MAX_FILE_SIZE_MB * 1024**2 + 65536
        elif method == "POST" and _FLOORPLAN_UPLOAD.match(path):
            limit = _FLOORPLAN_UPLOAD_MAX_BYTES
        else:
            limit = 65536
        if not websocket:
            length = connection.headers.get("content-length")
            if length is not None and (not length.isdecimal() or len(length) > 12 or int(length) > limit):
                await deny(413, "Request exceeds the size limit.")
                return
        size = 0

        async def bounded_receive() -> Message:
            nonlocal size
            message = await receive()
            if message["type"] == "http.request":
                size += len(message.get("body", b""))
                if size > limit:
                    raise HTTPException(413, "Request exceeds the size limit.")
            return message

        upload = path == "/inference" and method == "POST"
        if upload and not self.uploads.acquire(blocking=False):
            await deny(429, "Concurrent upload limit reached.")
            return
        try:
            await self.app(scope, bounded_receive, secured_send)
        finally:
            if upload:
                self.uploads.release()
