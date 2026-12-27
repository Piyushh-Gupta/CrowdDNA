"""Persistent local identities, rotating sessions and artifact ownership."""

from __future__ import annotations

from crowdflow_dna.api.generated_reports import GeneratedReports, SCHEMA as GENERATED_REPORT_SCHEMA
from crowdflow_dna.api.operational_store import OperationalStore, SCHEMA as OPERATIONAL_SCHEMA
from crowdflow_dna.live.camera_registry import CAMERA_REGISTRY_SCHEMA_VERSION, CameraRegistryStore, SCHEMA as CAMERA_SCHEMA
from crowdflow_dna.queueing.store import QUEUE_SCHEMA, QUEUE_SCHEMA_VERSION, QueueStore

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
from threading import Lock
import time
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from crowdflow_dna.alerts.store import AlertStore
    from crowdflow_dna.venues.store import VenueStore

Role = Literal["admin", "operator", "viewer"]
ROLES = {"admin", "operator", "viewer"}
COOKIE = "crowddna_session"
SESSION_SECONDS = 8 * 3600
_HASH_ITERATIONS = 600_000
_USER_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{2,63}")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Identity:
    """Authenticated account and absolute expiration time."""

    username: str
    role: Role
    expires_at: int


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def csrf_token(session_token: str) -> str:
    """Derive a distinct anti-CSRF token for the current session."""
    return _digest("crowddna-csrf:" + session_token)


def _password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _HASH_ITERATIONS)


class SecurityStore:
    """SQLite security state private to the local service account."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._schema_lock = Lock()
        self._initialized = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if not self._initialized:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path, timeout=3)) as connection, connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=3000")
            if not self._initialized:
                self._initialize(connection)
            yield connection

    def _initialize(self, connection: sqlite3.Connection) -> None:
        from crowdflow_dna.alerts.store import ALERT_SCHEMA, ALERT_SCHEMA_VERSION
        from crowdflow_dna.api.investigation_annotations import INVESTIGATION_ANNOTATION_SCHEMA
        from crowdflow_dna.simulation.store import SIMULATION_SCHEMA
        from crowdflow_dna.venues.store import VENUE_REGISTRY_SCHEMA_VERSION, VENUE_SCHEMA

        with self._schema_lock:
            if self._initialized:
                return
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY, role TEXT NOT NULL,
                    salt BLOB NOT NULL, password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    digest TEXT PRIMARY KEY, username TEXT NOT NULL REFERENCES users(username),
                    expires_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS session_expiry ON sessions(expires_at);
                CREATE TABLE IF NOT EXISTS ownership (
                    kind TEXT NOT NULL, artifact TEXT NOT NULL,
                    username TEXT NOT NULL REFERENCES users(username),
                    PRIMARY KEY (kind, artifact)
                );
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY, recorded_at INTEGER NOT NULL,
                    actor TEXT, event TEXT NOT NULL, target TEXT
                );
                """ + OPERATIONAL_SCHEMA + GENERATED_REPORT_SCHEMA + CAMERA_SCHEMA + VENUE_SCHEMA
                + ALERT_SCHEMA + QUEUE_SCHEMA + INVESTIGATION_ANNOTATION_SCHEMA + SIMULATION_SCHEMA
            )
            connection.execute(
                "INSERT OR IGNORE INTO registry_schema_versions(component, schema_version, updated_at) VALUES(?, ?, ?)",
                ("camera_registry", CAMERA_REGISTRY_SCHEMA_VERSION, time.time()),
            )
            connection.execute(
                "INSERT OR IGNORE INTO registry_schema_versions(component, schema_version, updated_at) VALUES(?, ?, ?)",
                ("camera_session_history", 1, time.time()),
            )
            connection.execute(
                "INSERT OR IGNORE INTO registry_schema_versions(component, schema_version, updated_at) VALUES(?, ?, ?)",
                ("venue_registry", VENUE_REGISTRY_SCHEMA_VERSION, time.time()),
            )
            connection.execute(
                "INSERT OR IGNORE INTO registry_schema_versions(component, schema_version, updated_at) VALUES(?, ?, ?)",
                ("alert_registry", ALERT_SCHEMA_VERSION, time.time()),
            )
            connection.execute(
                "INSERT OR IGNORE INTO registry_schema_versions(component, schema_version, updated_at) VALUES(?, ?, ?)",
                ("queue_registry", QUEUE_SCHEMA_VERSION, time.time()),
            )
            connection.commit()
            self._initialized = True

    @property
    def operations(self) -> OperationalStore:
        """Access the operational archive in the same ownership database."""
        return OperationalStore(self._connect)

    @property
    def reports(self) -> GeneratedReports:
        """Access generated reports with the shared ownership database."""
        return GeneratedReports(self._connect)

    @property
    def cameras(self) -> CameraRegistryStore:
        """Access the persistent camera registry in the shared security database."""
        return CameraRegistryStore(self._connect)

    @property
    def floorplan_root(self) -> Path:
        """Return the configured or DB-derived directory for sanitized floorplan images."""
        configured = os.environ.get("CROWDDNA_FLOORPLAN_DIR", "").strip()
        if configured:
            return Path(os.path.abspath(configured))
        base = self.path.parent.parent if self.path.parent.name == "security" else self.path.parent
        return base / "floorplans"

    @property
    def venues(self) -> VenueStore:
        """Access the persistent venue, floorplan, and operational event store."""
        from crowdflow_dna.venues.store import VenueStore

        return VenueStore(self._connect, floorplan_root=self.floorplan_root)

    @property
    def alerts(self) -> AlertStore:
        """Access persistent alert rules, unified incidents, audit trail, and notifications."""
        from crowdflow_dna.alerts.store import AlertStore

        return AlertStore(self._connect)

    @property
    def queues(self) -> QueueStore:
        """Access immutable queue revisions and recent measurements in the shared store."""
        return QueueStore(self._connect, self._audit)

    def remove_artifact(self, kind: str, artifact: str, author: str, event: str) -> None:
        """Remove authorization and dependent operational evidence after artifact purge."""
        with self._connect() as connection:
            connection.execute("DELETE FROM ownership WHERE kind=? AND artifact=?", (kind, artifact))
            if kind == "live":
                connection.execute("DELETE FROM queue_measurements WHERE session_id=?", (artifact,))
            self._audit(connection, event, author, artifact)

    @staticmethod
    def _audit(connection: sqlite3.Connection, event: str, actor: str | None, target: str | None = None) -> None:
        connection.execute(
            "INSERT INTO audit(recorded_at, actor, event, target) VALUES(?, ?, ?, ?)",
            (int(time.time()), actor, event, target),
        )
        connection.execute("DELETE FROM audit WHERE id <= (SELECT MAX(id) - 10000 FROM audit)")
        _logger.info("security_event=%s", event)

    def audit(self, event: str, actor: str | None, target: str | None = None) -> None:
        """Record a bounded administrative audit event."""
        with self._connect() as connection:
            self._audit(connection, event, actor, target)

    def create_user(
        self, username: str, role: Role, password: str, *, actor: str | None = None, bootstrap: bool = False,
    ) -> None:
        """Create an account or initialize the first administrator."""
        if not _USER_NAME.fullmatch(username) or role not in ROLES or not 12 <= len(password) <= 256:
            raise ValueError("Use a valid account name, role and password of 12–256 characters.")
        salt = secrets.token_bytes(16)
        password_hash = _password_digest(password, salt)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if bootstrap and (role != "admin" or connection.execute("SELECT 1 FROM users LIMIT 1").fetchone()):
                raise ValueError("Initial administrator setup is only available for an empty store.")
            try:
                connection.execute("INSERT INTO users VALUES(?, ?, ?, ?)", (username, role, salt, password_hash))
            except sqlite3.IntegrityError:
                raise ValueError("Account already exists.") from None
            self._audit(connection, "bootstrap" if bootstrap else "account_created", actor or username, username)

    def login(self, username: str, password: str) -> tuple[str, Identity] | None:
        """Verify a password and issue an opaque revocable session."""
        with self._connect() as connection:
            record = connection.execute(
                "SELECT role, salt, password_hash FROM users WHERE username=?", (username,),
            ).fetchone()
            computed = _password_digest(password, record[1] if record else bytes(16))
            if not record or not secrets.compare_digest(computed, record[2]):
                self._audit(connection, "login_denied", username if record else None)
                return None
            token = secrets.token_urlsafe(32)
            now = int(time.time())
            expiry = now + SESSION_SECONDS
            connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            connection.execute(
                """DELETE FROM sessions WHERE digest IN
                   (SELECT digest FROM sessions WHERE username=? ORDER BY rowid DESC LIMIT -1 OFFSET 7)""",
                (username,),
            )
            connection.execute("INSERT INTO sessions VALUES(?, ?, ?)", (_digest(token), username, expiry))
            self._audit(connection, "login_success", username)
            return token, Identity(username, record[0], expiry)

    def identity(self, token: str) -> Identity | None:
        """Return the account for an unexpired session."""
        if not _TOKEN.fullmatch(token):
            return None
        with self._connect() as connection:
            record = connection.execute(
                """SELECT users.username, users.role, sessions.expires_at
                   FROM sessions JOIN users USING(username) WHERE digest=? AND expires_at > ?""",
                (_digest(token), int(time.time())),
            ).fetchone()
        return Identity(*record) if record else None

    def authorize_artifact(self, token: str, kind: str, artifact: str) -> tuple[Identity | None, bool]:
        """Read the session and its artifact permission in one transaction."""
        if not _TOKEN.fullmatch(token):
            return None, False
        with self._connect() as connection:
            record = connection.execute(
                """SELECT users.username, users.role, sessions.expires_at, ownership.username
                   FROM sessions JOIN users USING(username)
                   LEFT JOIN ownership ON ownership.kind=? AND ownership.artifact=?
                   WHERE sessions.digest=? AND sessions.expires_at > ?""",
                (kind, artifact, _digest(token), int(time.time())),
            ).fetchone()
        if record is None:
            return None, False
        username, role, expires, owner = record
        return Identity(username, role, expires), bool(owner and (role == "admin" or owner == username))

    def revoke(self, token: str, actor: str, *, account: str | None = None) -> None:
        """Revoke the current session or all sessions for an account."""
        with self._connect() as connection:
            if account is None:
                connection.execute("DELETE FROM sessions WHERE digest=?", (_digest(token),))
            else:
                connection.execute("DELETE FROM sessions WHERE username=?", (account,))
            self._audit(connection, "session_revoked", actor, account)

    def claim(self, kind: str, artifact: str, username: str, *, actor: str | None = None) -> None:
        """Assign an artifact once, with an audited manual migration option."""
        self.claim_many(kind, [artifact], username, actor)

    def claim_many(self, kind: str, artifacts: list[str], username: str, actor: str | None) -> None:
        """Assign a batch atomically and refuse to replace existing owners."""
        with self._connect() as connection:
            try:
                connection.executemany("INSERT INTO ownership VALUES(?, ?, ?)",
                                       [(kind, artifact, username) for artifact in artifacts])
            except sqlite3.IntegrityError:
                raise ValueError("The artifact already has an owner or the account is unknown.") from None
            if actor:
                for artifact in artifacts:
                    self._audit(connection, "ownership_migrated", actor, f"{kind}:{artifact}")

    def visible(self, identity: Identity, kind: str) -> set[str]:
        """Return the IDs the account is allowed to view."""
        with self._connect() as connection:
            if identity.role == "admin":
                query = connection.execute("SELECT artifact FROM ownership WHERE kind=?", (kind,))
            else:
                query = connection.execute(
                    "SELECT artifact FROM ownership WHERE kind=? AND username=?", (kind, identity.username),
                )
            return {row[0] for row in query}

    def permits(self, identity: Identity, kind: str, artifact: str) -> bool:
        """Check owner or administrator access to a specific artifact."""
        with self._connect() as connection:
            result = connection.execute(
                "SELECT username FROM ownership WHERE kind=? AND artifact=?", (kind, artifact),
            ).fetchone()
            return bool(result and (identity.role == "admin" or result[0] == identity.username))


@lru_cache(maxsize=8)
def _store_at(path: Path) -> SecurityStore:
    return SecurityStore(path)


def security_store() -> SecurityStore:
    """Open the configured local security repository."""
    return _store_at(Path(os.path.abspath(os.environ.get("CROWDDNA_SECURITY_DB", "data/security/state.sqlite3"))))
