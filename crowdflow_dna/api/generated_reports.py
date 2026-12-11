"""Bounded account-owned snapshots of generated report downloads."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from sqlite3 import Connection
import time
from uuid import uuid4

MAX_REPORT_BYTES = 2 * 1024**2
REPORTS_PER_ACCOUNT = 10
REPORTS_PER_WORKSTATION = 32

SCHEMA = """
CREATE TABLE IF NOT EXISTS generated_reports (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    artifact TEXT NOT NULL,
    format TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    body BLOB NOT NULL,
    FOREIGN KEY (kind, artifact) REFERENCES ownership(kind, artifact) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS generated_reports_owner ON generated_reports(username, created_at DESC);
"""


class GeneratedReports:
    """Store and retrieve immutable reports within account and workstation limits."""

    def __init__(self, connect: Callable[[], AbstractContextManager[Connection]]) -> None:
        self.connect = connect

    def save(self, owner: str, kind: str, artifact: str, format_name: str, body: bytes) -> str:
        """Keep a generated report and evict the oldest rows when retention is exceeded."""
        if len(body) > MAX_REPORT_BYTES:
            raise ValueError("This report exceeds the generated history size limit.")
        identifier = str(uuid4())
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO generated_reports VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (identifier, owner, kind, artifact, format_name, time.time_ns(), body))
            db.execute(
                "DELETE FROM generated_reports WHERE id IN (SELECT id FROM generated_reports "
                "WHERE username=? ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
                (owner, REPORTS_PER_ACCOUNT),
            )
            db.execute(
                "DELETE FROM generated_reports WHERE id IN (SELECT id FROM generated_reports "
                "ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
                (REPORTS_PER_WORKSTATION,),
            )
        return identifier

    def list(self, owner: str) -> list[dict[str, str | int]]:
        """Return the signed-in account's saved report metadata."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT id, kind, artifact, format, created_at FROM generated_reports "
                "WHERE username=? ORDER BY created_at DESC, rowid DESC", (owner,),
            )
            return [{"id": i, "kind": kind, "artifact": artifact, "format": fmt, "created_at": at // 10**6}
                    for i, kind, artifact, fmt, at in rows]

    def get(self, owner: str, identifier: str) -> tuple[str, str, str, bytes] | None:
        """Read a saved report if it belongs to the signed-in account."""
        with self.connect() as db:
            return db.execute(
                "SELECT kind, artifact, format, body FROM generated_reports WHERE username=? AND id=?",
                (owner, identifier),
            ).fetchone()
