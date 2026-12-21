"""Authorized cross-camera timeline, temporal correlation, coverage, and export endpoints."""

from __future__ import annotations

from typing import Literal, cast
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response

from crowdflow_dna.api.access import actor
from crowdflow_dna.api.cross_camera_analytics import (
    collect_cross_camera_events,
    compute_cross_camera_coverage,
    correlate_cross_camera_events,
    export_cross_camera_csv,
)
from crowdflow_dna.api.cross_camera_models import (
    CrossCameraCorrelationResponse,
    CrossCameraCoverageResponse,
    CrossCameraTimelineResponse,
    EventCategory,
    EventSeverity,
)
from crowdflow_dna.api.routes.live import _require_local
from crowdflow_dna.api.security import security_store

router = APIRouter(prefix="/api/cross-camera", tags=["Cross-camera analytics"])

_VALID_CATEGORIES = {
    "zone_alert",
    "line_crossing",
    "bookmark",
    "experimental_indicator",
    "session_lifecycle",
    "connectivity",
}
_VALID_SEVERITIES = {"critical", "warning", "info"}
_VALID_SOURCE_KINDS = {
    "camera_live",
    "live_unassigned",
    "offline_job",
    "rtsp",
    "http",
    "webcam",
    "replay",
}


def _parse_camera_ids(raw_values: list[str] | None) -> list[str] | None:
    if not raw_values:
        return None
    parsed: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        for part in item.split(","):
            cleaned = part.strip()
            if not cleaned:
                continue
            try:
                canonical = str(UUID(cleaned))
            except ValueError:
                raise HTTPException(422, "Invalid camera_ids filter.") from None
            if canonical not in seen:
                seen.add(canonical)
                parsed.append(canonical)
    return parsed or None


def _parse_enum_list(
    raw_values: list[str] | None,
    allowed: set[str],
    field_name: str,
) -> list[str] | None:
    if not raw_values:
        return None
    parsed: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        for part in item.split(","):
            cleaned = part.strip()
            if not cleaned:
                continue
            if cleaned not in allowed:
                raise HTTPException(422, f"Unsupported {field_name} filter value.")
            if cleaned not in seen:
                seen.add(cleaned)
                parsed.append(cleaned)
    return parsed or None


def _validate_window(start_at: float | None, end_at: float | None) -> None:
    if start_at is not None and end_at is not None and start_at > end_at:
        raise HTTPException(422, "start_at must be less than or equal to end_at.")


@router.get("/events", response_model=CrossCameraTimelineResponse)
def cross_camera_events(
    request: Request,
    camera_ids: list[str] | None = Query(default=None),
    category: list[str] | None = Query(default=None),
    severity: list[str] | None = Query(default=None),
    source_kind: list[str] | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    start_at: float | None = Query(default=None, ge=0),
    end_at: float | None = Query(default=None, ge=0),
    include_offline: bool = Query(default=True),
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> CrossCameraTimelineResponse:
    """List authorized normalized events across live cameras, unassigned live sessions, and offline jobs."""
    _require_local(request)
    identity = actor(request)
    _validate_window(start_at, end_at)
    parsed_cams = _parse_camera_ids(camera_ids)
    parsed_cats = cast(
        list[EventCategory] | None,
        _parse_enum_list(category, _VALID_CATEGORIES, "category"),
    )
    parsed_sevs = cast(
        list[EventSeverity] | None,
        _parse_enum_list(severity, _VALID_SEVERITIES, "severity"),
    )
    parsed_source_kinds = _parse_enum_list(source_kind, _VALID_SOURCE_KINDS, "source_kind")
    return collect_cross_camera_events(
        identity,
        camera_ids=parsed_cams,
        categories=parsed_cats,
        severities=parsed_sevs,
        source_kinds=parsed_source_kinds,
        search=search,
        start_at=start_at,
        end_at=end_at,
        include_offline=include_offline,
        limit=limit,
        offset=offset,
    )


@router.get("/correlations", response_model=CrossCameraCorrelationResponse)
def cross_camera_correlations(
    request: Request,
    camera_ids: list[str] | None = Query(default=None),
    window_s: float = Query(default=30.0, ge=5.0, le=300.0),
    start_at: float | None = Query(default=None, ge=0),
    end_at: float | None = Query(default=None, ge=0),
    include_offline: bool = Query(default=True),
) -> CrossCameraCorrelationResponse:
    """Evaluate deterministic temporal co-occurrence rules across >=2 live cameras."""
    _require_local(request)
    identity = actor(request)
    _validate_window(start_at, end_at)
    parsed_cams = _parse_camera_ids(camera_ids)
    return correlate_cross_camera_events(
        identity,
        camera_ids=parsed_cams,
        window_s=window_s,
        start_at=start_at,
        end_at=end_at,
        include_offline=include_offline,
    )


@router.get("/coverage", response_model=CrossCameraCoverageResponse)
def cross_camera_coverage(
    request: Request,
    camera_ids: list[str] | None = Query(default=None),
    start_at: float | None = Query(default=None, ge=0),
    end_at: float | None = Query(default=None, ge=0),
) -> CrossCameraCoverageResponse:
    """Compute strictly per-camera temporal monitoring availability, yield, freshness, and gaps."""
    _require_local(request)
    identity = actor(request)
    _validate_window(start_at, end_at)
    parsed_cams = _parse_camera_ids(camera_ids)
    return compute_cross_camera_coverage(
        identity,
        camera_ids=parsed_cams,
        start_at=start_at,
        end_at=end_at,
    )


@router.get("/export")
def export_cross_camera(
    request: Request,
    format: Literal["csv", "json"] = Query(default="csv"),
    scope: Literal["events", "correlations", "coverage", "combined"] = Query(default="events"),
    camera_ids: list[str] | None = Query(default=None),
    category: list[str] | None = Query(default=None),
    severity: list[str] | None = Query(default=None),
    source_kind: list[str] | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    start_at: float | None = Query(default=None, ge=0),
    end_at: float | None = Query(default=None, ge=0),
    window_s: float = Query(default=30.0, ge=5.0, le=300.0),
    include_offline: bool = Query(default=True),
) -> Response:
    """Export authorized cross-camera analytics as formula-safe CSV or JSON with audit logging."""
    _require_local(request)
    identity = actor(request)
    _validate_window(start_at, end_at)
    parsed_cams = _parse_camera_ids(camera_ids)
    parsed_cats = cast(
        list[EventCategory] | None,
        _parse_enum_list(category, _VALID_CATEGORIES, "category"),
    )
    parsed_sevs = cast(
        list[EventSeverity] | None,
        _parse_enum_list(severity, _VALID_SEVERITIES, "severity"),
    )
    parsed_source_kinds = _parse_enum_list(source_kind, _VALID_SOURCE_KINDS, "source_kind")

    if format == "json":
        if scope == "combined":
            import json
            import time

            events_obj = collect_cross_camera_events(
                identity,
                camera_ids=parsed_cams,
                categories=parsed_cats,
                severities=parsed_sevs,
                source_kinds=parsed_source_kinds,
                search=search,
                start_at=start_at,
                end_at=end_at,
                include_offline=include_offline,
                limit=1000,
                offset=0,
            )
            corr_obj = correlate_cross_camera_events(
                identity,
                camera_ids=parsed_cams,
                window_s=window_s,
                start_at=start_at,
                end_at=end_at,
                include_offline=include_offline,
            )
            cov_obj = compute_cross_camera_coverage(
                identity, camera_ids=parsed_cams, start_at=start_at, end_at=end_at
            )
            payload = json.dumps(
                {
                    "scope": "combined",
                    "exported_at": time.time(),
                    "events": events_obj.model_dump(mode="json"),
                    "correlations": corr_obj.model_dump(mode="json"),
                    "coverage": cov_obj.model_dump(mode="json"),
                },
                ensure_ascii=False,
            )
        elif scope == "coverage":
            payload = compute_cross_camera_coverage(
                identity, camera_ids=parsed_cams, start_at=start_at, end_at=end_at
            ).model_dump_json()
        elif scope == "correlations":
            payload = correlate_cross_camera_events(
                identity,
                camera_ids=parsed_cams,
                window_s=window_s,
                start_at=start_at,
                end_at=end_at,
                include_offline=include_offline,
            ).model_dump_json()
        else:
            payload = collect_cross_camera_events(
                identity,
                camera_ids=parsed_cams,
                categories=parsed_cats,
                severities=parsed_sevs,
                source_kinds=parsed_source_kinds,
                search=search,
                start_at=start_at,
                end_at=end_at,
                include_offline=include_offline,
                limit=1000,
                offset=0,
            ).model_dump_json()
        media_type = "application/json; charset=utf-8"
    else:
        payload = export_cross_camera_csv(
            identity,
            scope=scope,
            camera_ids=parsed_cams,
            categories=parsed_cats,
            severities=parsed_sevs,
            source_kinds=parsed_source_kinds,
            search=search,
            start_at=start_at,
            end_at=end_at,
            window_s=window_s,
            include_offline=include_offline,
        )
        media_type = "text/csv; charset=utf-8"

    security_store().audit("cross_camera_exported", identity.username, scope)
    return Response(
        content=payload,
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": f'attachment; filename="crowddna-cross-camera-{scope}.{format}"',
        },
    )
