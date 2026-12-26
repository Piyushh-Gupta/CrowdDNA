"""Owner-scoped investigation notes, bookmarks and evidence downloads."""

from __future__ import annotations

from collections.abc import Iterator
from math import isfinite
from threading import BoundedSemaphore
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.investigation_annotations import (
    InvestigationAnchor,
    InvestigationAnchorInput,
    InvestigationAnnotation,
    InvestigationAnnotationConflict,
    InvestigationAnnotationInput,
    InvestigationAnnotationStore,
    InvestigationAnnotationUnavailable,
    InvestigationAnnotationUpdate,
)
from crowdflow_dna.api.investigation_exports import investigation_csv, investigation_pdf
from crowdflow_dna.api.operational_models import ArtifactKind
from crowdflow_dna.api.routes.live import _require_local
from crowdflow_dna.api.security import Identity, security_store

router = APIRouter(prefix="/api/investigation", tags=["Investigation evidence"])
_PDF_SLOT = BoundedSemaphore(1)


def _scope(kind: ArtifactKind, artifact: UUID, request: Request) -> Iterator[tuple[Identity, InvestigationAnnotationStore]]:
    from crowdflow_dna.api.investigation_archive import artifact_metadata

    _require_local(request)
    identity = actor(request)
    metadata = artifact_metadata(identity, kind, str(artifact))
    if metadata["media_state"] == "expired":
        raise HTTPException(404, "Artifact not found.")
    store = security_store()
    try:
        yield identity, InvestigationAnnotationStore(store._connect, store._audit)
    except InvestigationAnnotationUnavailable as exc:
        raise HTTPException(404, str(exc)) from None
    except InvestigationAnnotationConflict as exc:
        raise HTTPException(409, str(exc)) from None


Scope = Annotated[tuple[Identity, InvestigationAnnotationStore], Depends(_scope)]


def _require_writer(identity: Identity) -> None:
    if identity.role not in {"admin", "operator"}:
        raise HTTPException(403, "Operator access required.")


def _verified_anchor(
    identity: Identity, kind: ArtifactKind, artifact: str, anchor: InvestigationAnchorInput | None,
) -> InvestigationAnchor | None:
    from crowdflow_dna.api.investigation_archive import artifact_detail

    if anchor is None:
        return None
    if anchor.source_frame_index is None:
        return InvestigationAnchor(**anchor.model_dump(), provenance="operator_source_time")
    if kind == "live" and anchor.epoch is None:
        raise HTTPException(422, "Select the recording epoch for an exact observation bookmark.")
    tolerance_s = 0.000001
    detail = artifact_detail(identity, kind, artifact, start_s=max(0, anchor.source_timestamp_s - tolerance_s), limit=12)
    matches = [
        row for row in detail["timeline"]
        if row.get("valid") and row.get("source_frame_index") == anchor.source_frame_index
        and (anchor.epoch is None or row.get("epoch") == anchor.epoch)
        and abs(row["source_time_s"] - anchor.source_timestamp_s) <= tolerance_s
    ]
    if len(matches) != 1:
        raise HTTPException(409, "The exact observation could not be verified. Enter a source-time marker instead.")
    match = matches[0]
    media = detail["media"]
    media_time = match.get("media_time_s") if media["state"] == "ready" and media["mapping_state"] == "verified" else None
    return InvestigationAnchor(
        source_timestamp_s=match["source_time_s"], source_frame_index=match["source_frame_index"],
        epoch=match.get("epoch"), provenance="exact_observation",
        media_us=round(media_time * 1_000_000) if media_time is not None and isfinite(media_time) else None,
    )


@router.get("/{kind}/{artifact}/annotations")
def list_annotations(
    kind: ArtifactKind, artifact: UUID, scope: Scope, q: Annotated[str | None, Query(max_length=120)] = None,
) -> dict[str, list[InvestigationAnnotation]]:
    """List bounded investigation assertions visible through the source artifact."""
    identity, store = scope
    return {"annotations": store.list(identity, kind, str(artifact), query=q)}


@router.post("/{kind}/{artifact}/annotations", status_code=201)
def create_annotation(
    kind: ArtifactKind, artifact: UUID, scope: Scope, change: InvestigationAnnotationInput,
) -> InvestigationAnnotation:
    """Add an authorized note or bookmark without altering source evidence."""
    identity, store = scope
    _require_writer(identity)
    anchor = _verified_anchor(identity, kind, str(artifact), change.anchor)
    return store.create(identity, kind, str(artifact), change, anchor)


@router.patch("/{kind}/{artifact}/annotations/{annotation_id}")
def update_annotation(
    kind: ArtifactKind, artifact: UUID, annotation_id: UUID, scope: Scope, change: InvestigationAnnotationUpdate,
) -> InvestigationAnnotation:
    """Update a visible annotation at the exact version that was edited."""
    identity, store = scope
    _require_writer(identity)
    identifier, note_id = str(artifact), str(annotation_id)
    current = store.get_version(identity, kind, identifier, note_id, change.expected_version)
    if current.anchor and change.anchor and (
        current.anchor.model_dump(exclude={"media_us", "provenance"}) == change.anchor.model_dump()
    ):
        anchor = current.anchor
    else:
        anchor = _verified_anchor(identity, kind, identifier, change.anchor)
    return store.replace(identity, kind, identifier, note_id, change, anchor)


@router.delete("/{kind}/{artifact}/annotations/{annotation_id}", status_code=204)
def delete_annotation(
    kind: ArtifactKind, artifact: UUID, annotation_id: UUID, scope: Scope,
    expected_version: Annotated[int, Query(ge=1)],
) -> Response:
    """Delete exactly one authorized annotation and preserve all source observations."""
    identity, store = scope
    _require_writer(identity)
    store.delete(identity, kind, str(artifact), str(annotation_id), expected_version)
    return Response(status_code=204)


@router.get("/{kind}/{artifact}/bundle.{fmt}")
def export_investigation(
    kind: ArtifactKind, artifact: UUID, fmt: Literal["json", "csv", "pdf"], scope: Scope,
    start_s: Annotated[float, Query(ge=0, le=1_000_000_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=240)] = 120,
) -> Response:
    """Download an owned, fixed-size snapshot with explicit media and clock provenance."""
    from crowdflow_dna.api.investigation_archive import artifact_detail

    identity, store = scope
    identifier = str(artifact)
    annotations = store.list(identity, kind, identifier)
    detail = artifact_detail(identity, kind, identifier, start_s=start_s, limit=limit)
    bundle = jsonable_encoder({
        "schema_version": 1, "evidence": detail, "annotations": annotations,
        "window": {"artifact_kind": kind, "artifact_id": identifier, "start_s": start_s,
                   "source_clock": detail.get("source_clock", "unavailable"),
                   "observation_limit": limit, "has_more": detail["has_more"], "next_start_s": detail["next_start_s"]},
    })
    headers = {
        "Content-Disposition": f'attachment; filename="crowddna-investigation-{kind}-{artifact}.{fmt}"',
        "Cache-Control": "private, no-store",
    }
    if fmt == "json":
        response = JSONResponse(bundle, headers=headers)
    elif fmt == "csv":
        response = Response(investigation_csv(bundle), media_type="text/csv", headers=headers)
    else:
        if not _PDF_SLOT.acquire(blocking=False):
            raise HTTPException(429, "An investigation PDF is being generated. Try again shortly.")
        try:
            response = Response(investigation_pdf(bundle), media_type="application/pdf", headers=headers)
        finally:
            _PDF_SLOT.release()
    if not security_store().permits(identity, kind, identifier):
        raise HTTPException(404, "Artifact not found.")
    return response
