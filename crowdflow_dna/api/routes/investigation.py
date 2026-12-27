"""Authenticated, bounded historical artifact and event browsing."""

from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.investigation_archive import (
    MAX_TIMELINE,
    ArtifactKind,
    Filters,
    artifact_detail,
    list_artifacts,
    list_events,
)
from crowdflow_dna.api.routes.live import _require_local

router = APIRouter(prefix="/api/investigation", tags=["Historical investigation"])


def _filters(
    kind: ArtifactKind | None = None,
    camera_id: UUID | None = None,
    venue_id: UUID | None = None,
    floor_id: UUID | None = None,
    event_id: UUID | None = None,
    severity: Literal["info", "warning", "critical"] | None = None,
    from_ts: Annotated[float | None, Query(ge=0, le=4102444800)] = None,
    to_ts: Annotated[float | None, Query(ge=0, le=4102444800)] = None,
    search: Annotated[str, Query(max_length=120)] = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0, le=1000)] = 0,
) -> Filters:
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(422, "The start of the date range must precede its end.")
    return Filters(kind=kind, camera_id=str(camera_id) if camera_id else None,
                   venue_id=str(venue_id) if venue_id else None, floor_id=str(floor_id) if floor_id else None,
                   event_id=str(event_id) if event_id else None, severity=severity, from_ts=from_ts, to_ts=to_ts,
                   search=search.strip().lower(), limit=limit, offset=offset)


@router.get("/artifacts")
def artifacts(request: Request, filters: Annotated[Filters, Depends(_filters)]) -> dict[str, Any]:
    """List owned uploads and retained live sessions matching the inventory filters."""
    _require_local(request)
    return list_artifacts(actor(request), filters)


@router.get("/events")
def events(request: Request, filters: Annotated[Filters, Depends(_filters)]) -> dict[str, Any]:
    """List authorized incident, operational, and retained queue event search results with coverage metadata."""
    _require_local(request)
    return list_events(actor(request), filters)


@router.get("/{kind}/{artifact_id}")
def detail(
    request: Request, kind: ArtifactKind, artifact_id: UUID,
    start_s: Annotated[float, Query(ge=0, le=1_000_000_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_TIMELINE)] = 120,
) -> dict[str, Any]:
    """Load one historical source-time window with verified playback linkage where possible."""
    _require_local(request)
    return artifact_detail(actor(request), kind, str(artifact_id), start_s=start_s, limit=limit)
