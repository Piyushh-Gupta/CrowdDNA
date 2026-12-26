"""Bounded investigation annotations independent of operational geometry."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
import json
import sqlite3
from time import time
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from crowdflow_dna.alerts.store import redact_locators
from crowdflow_dna.api.operational_models import ArtifactKind

if TYPE_CHECKING:
    from crowdflow_dna.api.security import Identity

MAX_INVESTIGATION_ANNOTATIONS = 200
MAX_TOTAL_INVESTIGATION_ANNOTATIONS = 10_000
INVESTIGATION_ANNOTATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS investigation_annotations (
    id TEXT PRIMARY KEY,
    artifact_kind TEXT NOT NULL CHECK (artifact_kind IN ('job', 'live')),
    artifact_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('note', 'bookmark')),
    text TEXT NOT NULL,
    anchor TEXT,
    version INTEGER NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    FOREIGN KEY (artifact_kind, artifact_id) REFERENCES ownership(kind, artifact) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS investigation_annotation_artifact_idx
    ON investigation_annotations(artifact_kind, artifact_id, created_at DESC, id DESC);
"""
_COLUMNS = "id, kind, text, anchor, version, created_at, updated_at, created_by, updated_by"


class InvestigationAnchorInput(BaseModel):
    """An operator-entered source clock marker or explicitly selected observation."""

    model_config = ConfigDict(extra="forbid")
    source_timestamp_s: float = Field(ge=0, le=1_000_000_000, allow_inf_nan=False)
    source_frame_index: int | None = Field(default=None, ge=1, strict=True)
    epoch: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_identity(self) -> InvestigationAnchorInput:
        """Require a source ordinal when an epoch is supplied."""
        if self.epoch is not None and self.source_frame_index is None:
            raise ValueError("An epoch requires a source frame index.")
        return self


class InvestigationAnchor(InvestigationAnchorInput):
    """Source marker with optional archive-proven media offset at verification."""

    media_us: int | None = Field(default=None, ge=0)
    provenance: Literal["operator_source_time", "exact_observation"]


class InvestigationAnnotationInput(BaseModel):
    """The editable content of an investigation note or bookmark."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["note", "bookmark"]
    text: str = Field(min_length=1, max_length=1000)
    anchor: InvestigationAnchorInput | None = None

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        """Exclude source locators and empty operator notes."""
        safe = redact_locators(value)
        if not safe:
            raise ValueError("Enter a note or bookmark title.")
        return safe

    @model_validator(mode="after")
    def require_bookmark_time(self) -> InvestigationAnnotationInput:
        """Require a source marker for a bookmark."""
        if self.kind == "bookmark" and self.anchor is None:
            raise ValueError("A bookmark requires a source timestamp.")
        return self


class InvestigationAnnotationUpdate(InvestigationAnnotationInput):
    """Replace an annotation only when its editable revision still matches."""

    expected_version: int = Field(ge=1, strict=True)


class InvestigationAnnotation(BaseModel):
    """One stored operator assertion with write provenance."""

    id: UUID
    kind: Literal["note", "bookmark"]
    text: str
    anchor: InvestigationAnchor | None
    version: int
    created_at: float
    updated_at: float
    created_by: str
    updated_by: str


class InvestigationAnnotationUnavailable(LookupError):
    """The annotation or its authoritative source is unavailable to the caller."""


class InvestigationAnnotationConflict(ValueError):
    """An edit conflicted with a concurrent change or a retained note limit."""


class InvestigationAnnotationStore:
    """Store operator assertions under the artifact's existing ownership."""

    def __init__(
        self, connect: Callable[[], AbstractContextManager[sqlite3.Connection]],
        audit: Callable[[sqlite3.Connection, str, str, str], None],
    ) -> None:
        """Use the existing security database and privacy-preserving audit sink."""
        self._connect = connect
        self._audit = audit

    @staticmethod
    def _authorize(db: sqlite3.Connection, identity: Identity, kind: ArtifactKind, artifact: str) -> None:
        owner = db.execute("SELECT username FROM ownership WHERE kind=? AND artifact=?", (kind, artifact)).fetchone()
        if owner is None or (identity.role != "admin" and owner[0] != identity.username):
            raise InvestigationAnnotationUnavailable("Artifact not found.")

    @staticmethod
    def _read(row: tuple) -> InvestigationAnnotation:
        identifier, kind, text, anchor, version, created_at, updated_at, created_by, updated_by = row
        return InvestigationAnnotation(
            id=identifier, kind=kind, text=text, anchor=json.loads(anchor) if anchor else None, version=version,
            created_at=created_at, updated_at=updated_at, created_by=created_by, updated_by=updated_by,
        )

    def list(
        self, identity: Identity, kind: ArtifactKind, artifact: str, *, query: str | None = None,
    ) -> list[InvestigationAnnotation]:
        """List the bounded searchable notes for an authorized artifact."""
        with self._connect() as db:
            self._authorize(db, identity, kind, artifact)
            rows = db.execute(
                f"SELECT {_COLUMNS} FROM investigation_annotations WHERE artifact_kind=? AND artifact_id=? "
                "ORDER BY created_at DESC, id DESC LIMIT ?", (kind, artifact, MAX_INVESTIGATION_ANNOTATIONS),
            ).fetchall()
        annotations = [self._read(row) for row in rows]
        if not query:
            return annotations
        term = query.casefold().strip()
        return [note for note in annotations if term in note.text.casefold() or term in note.created_by.casefold()]

    def create(
        self, identity: Identity, kind: ArtifactKind, artifact: str, change: InvestigationAnnotationInput,
        anchor: InvestigationAnchor | None,
    ) -> InvestigationAnnotation:
        """Create one note without evicting prior operator evidence."""
        identifier = str(uuid4())
        now = time()
        encoded = anchor.model_dump_json() if anchor else None
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._authorize(db, identity, kind, artifact)
            local, total = db.execute(
                "SELECT (SELECT count(*) FROM investigation_annotations WHERE artifact_kind=? AND artifact_id=?), "
                "(SELECT count(*) FROM investigation_annotations)", (kind, artifact),
            ).fetchone()
            if local >= MAX_INVESTIGATION_ANNOTATIONS or total >= MAX_TOTAL_INVESTIGATION_ANNOTATIONS:
                raise InvestigationAnnotationConflict("The investigation note limit was reached.")
            db.execute(
                f"INSERT INTO investigation_annotations(artifact_kind, artifact_id, {_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)",
                (kind, artifact, identifier, change.kind, change.text, encoded, now, now, identity.username,
                 identity.username),
            )
            self._audit(db, "investigation_annotation_added", identity.username, identifier)
        return self._read((identifier, change.kind, change.text, encoded, 1, now, now, identity.username, identity.username))

    def replace(
        self, identity: Identity, kind: ArtifactKind, artifact: str, identifier: str,
        change: InvestigationAnnotationUpdate, anchor: InvestigationAnchor | None,
    ) -> InvestigationAnnotation:
        """Replace content using the version shown to the operator."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._authorize(db, identity, kind, artifact)
            current = self._match(db, kind, artifact, identifier, change.expected_version)
            encoded = anchor.model_dump_json() if anchor else None
            updated_at = time()
            db.execute(
                "UPDATE investigation_annotations SET kind=?, text=?, anchor=?, version=version+1, "
                "updated_at=?, updated_by=? WHERE id=?",
                (change.kind, change.text, encoded, updated_at, identity.username, identifier),
            )
            self._audit(db, "investigation_annotation_updated", identity.username, identifier)
        return current.model_copy(update={
            "kind": change.kind, "text": change.text, "anchor": anchor, "version": current.version + 1,
            "updated_at": updated_at, "updated_by": identity.username,
        })

    def get_version(
        self, identity: Identity, kind: ArtifactKind, artifact: str, identifier: str, version: int,
    ) -> InvestigationAnnotation:
        """Read the existing marker so a text-only edit retains its stored provenance."""
        with self._connect() as db:
            self._authorize(db, identity, kind, artifact)
            return self._match(db, kind, artifact, identifier, version)

    def delete(self, identity: Identity, kind: ArtifactKind, artifact: str, identifier: str, version: int) -> None:
        """Delete an explicitly identified version without editing source evidence."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._authorize(db, identity, kind, artifact)
            self._match(db, kind, artifact, identifier, version)
            db.execute("DELETE FROM investigation_annotations WHERE id=?", (identifier,))
            self._audit(db, "investigation_annotation_deleted", identity.username, identifier)

    def _match(
        self, db: sqlite3.Connection, kind: ArtifactKind, artifact: str, identifier: str, version: int,
    ) -> InvestigationAnnotation:
        row = db.execute(
            f"SELECT {_COLUMNS} FROM investigation_annotations WHERE id=? AND artifact_kind=? AND artifact_id=?",
            (identifier, kind, artifact),
        ).fetchone()
        if row is None:
            raise InvestigationAnnotationUnavailable("Annotation not found.")
        annotation = self._read(row)
        if annotation.version != version:
            raise InvestigationAnnotationConflict("Annotation changed. Reload before trying again.")
        return annotation
