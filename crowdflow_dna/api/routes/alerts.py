"""Authorized REST API routes for M9.11 alert rules, unified incident lifecycle, analytics, and notifications."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response

from crowdflow_dna.alerts.evaluator import alert_evaluator
from crowdflow_dna.alerts.schemas import (
    AlertAnalyticsSummary,
    AlertRuleCreate,
    AlertRuleUpdate,
    CorrelatedPromotionRequest,
    IncidentAssignRequest,
    IncidentCreateRequest,
    IncidentNoteRequest,
    IncidentTransitionRequest,
    NotificationPreferencesUpdate,
)
from crowdflow_dna.alerts.store import AlertConflictError, AlertNotFoundError
from crowdflow_dna.api.access import actor
from crowdflow_dna.api.routes.live import _require_local
from crowdflow_dna.api.security import Identity, security_store

router = APIRouter(prefix="/api/alerts", tags=["Alerts and incidents"])

_VALID_STATUSES = {"open", "acknowledged", "investigating", "resolved", "dismissed"}
_VALID_SEVERITIES = {"info", "warning", "critical"}
_VALID_CLASSIFICATIONS = {
    "validated_measurement_rule",
    "experimental_indicator",
    "correlated_temporal_evidence",
    "operator_confirmed_incident",
}


def _require_operator_or_admin(request: Request) -> Identity:
    identity = actor(request)
    if identity.role not in {"admin", "operator"}:
        raise HTTPException(403, "Operator access required.")
    return identity


def _parse_enum_filter(values: list[str] | None, allowed: set[str], label: str) -> list[str] | None:
    if not values:
        return None
    cleaned: list[str] = []
    for raw in values:
        for part in str(raw).split(","):
            token = part.strip().lower()
            if not token:
                continue
            if token not in allowed:
                raise HTTPException(422, f"Unsupported {label} filter value: '{token}'.")
            cleaned.append(token)
    return list(dict.fromkeys(cleaned)) or None


@router.get("/rules")
def list_alert_rules(
    request: Request,
    camera_id: UUID | None = Query(default=None),
    venue_id: UUID | None = Query(default=None),
    enabled: bool | None = Query(default=None),
) -> list[dict[str, Any]]:
    """List persistent alert rules visible to the authenticated account."""
    _require_local(request)
    identity = actor(request)
    return security_store().alerts.list_rules(
        identity,
        camera_id=str(camera_id) if camera_id else None,
        venue_id=str(venue_id) if venue_id else None,
        enabled=enabled,
    )


@router.post("/rules", status_code=201)
def create_alert_rule(payload: AlertRuleCreate, request: Request) -> dict[str, Any]:
    """Create a persistent camera/zone/venue-scoped alert rule."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        return security_store().alerts.create_rule(identity, payload)
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except AlertConflictError as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("/rules/{rule_id}")
def get_alert_rule(rule_id: UUID, request: Request) -> dict[str, Any]:
    """Fetch one persistent alert rule if visible to the caller."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().alerts.get_rule(identity, str(rule_id))
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.patch("/rules/{rule_id}")
def update_alert_rule(rule_id: UUID, payload: AlertRuleUpdate, request: Request) -> dict[str, Any]:
    """Update a persistent alert rule and reset its runtime continuity state."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        updated = security_store().alerts.update_rule(identity, str(rule_id), payload)
        alert_evaluator.clear_rule(str(rule_id))
        return updated
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except AlertConflictError as exc:
        raise HTTPException(409, str(exc)) from None


@router.delete("/rules/{rule_id}", status_code=204)
def delete_alert_rule(rule_id: UUID, request: Request) -> Response:
    """Delete an alert rule while preserving historical incident records."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        security_store().alerts.delete_rule(identity, str(rule_id))
        alert_evaluator.clear_rule(str(rule_id))
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    return Response(status_code=204)


@router.get("/incidents")
def list_incidents(
    request: Request,
    status: list[str] | None = Query(default=None),
    severity: list[str] | None = Query(default=None),
    classification: list[str] | None = Query(default=None),
    camera_id: UUID | None = Query(default=None),
    venue_id: UUID | None = Query(default=None),
    session_id: UUID | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    sort: Literal["newest", "oldest", "severity", "occurrences"] = Query(default="newest"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0, le=5000),
) -> dict[str, Any]:
    """List unified authorized incidents (rules, manual, correlated promotions, and operational geometry)."""
    _require_local(request)
    identity = actor(request)
    return security_store().alerts.list_incidents(
        identity,
        status=_parse_enum_filter(status, _VALID_STATUSES, "status"),
        severity=_parse_enum_filter(severity, _VALID_SEVERITIES, "severity"),
        classification=_parse_enum_filter(classification, _VALID_CLASSIFICATIONS, "classification"),
        camera_id=str(camera_id) if camera_id else None,
        venue_id=str(venue_id) if venue_id else None,
        session_id=str(session_id) if session_id else None,
        search=search,
        sort=sort,
        limit=limit,
        offset=offset,
    )


@router.post("/incidents", status_code=201)
def create_manual_incident(payload: IncidentCreateRequest, request: Request) -> dict[str, Any]:
    """Create an operator-confirmed incident within authorized context."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        return security_store().alerts.create_manual_incident(identity, payload)
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except AlertConflictError as exc:
        raise HTTPException(409, str(exc)) from None


@router.post("/incidents/promote-correlation", status_code=201)
def promote_correlated_group(payload: CorrelatedPromotionRequest, request: Request) -> dict[str, Any]:
    """Promote an M9.9D correlated temporal cluster into an investigated alert incident."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        return security_store().alerts.promote_correlated_group(identity, payload)
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except AlertConflictError as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("/incidents/analytics", response_model=AlertAnalyticsSummary)
def get_incident_analytics(
    request: Request,
    camera_id: UUID | None = Query(default=None),
    venue_id: UUID | None = Query(default=None),
) -> AlertAnalyticsSummary:
    """Summarize visible incident counts and logged response-time statistics."""
    _require_local(request)
    identity = actor(request)
    return security_store().alerts.analytics(
        identity,
        camera_id=str(camera_id) if camera_id else None,
        venue_id=str(venue_id) if venue_id else None,
    )


@router.get("/incidents/export")
def export_incidents(
    request: Request,
    format: Literal["csv", "json"] = Query(default="csv"),
    status: list[str] | None = Query(default=None),
    severity: list[str] | None = Query(default=None),
    classification: list[str] | None = Query(default=None),
    camera_id: UUID | None = Query(default=None),
    venue_id: UUID | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
) -> Response:
    """Export authorized incidents in formula-safe CSV or JSON with audit logging."""
    _require_local(request)
    identity = actor(request)
    body, media_type = security_store().alerts.export_incidents(
        identity,
        export_format=format,
        status=_parse_enum_filter(status, _VALID_STATUSES, "status"),
        severity=_parse_enum_filter(severity, _VALID_SEVERITIES, "severity"),
        classification=_parse_enum_filter(classification, _VALID_CLASSIFICATIONS, "classification"),
        camera_id=str(camera_id) if camera_id else None,
        venue_id=str(venue_id) if venue_id else None,
        search=search,
    )
    ext = "json" if format == "json" else "csv"
    return Response(
        content=body,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="crowddna-incidents.{ext}"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/incidents/{incident_id}")
def get_incident(incident_id: UUID, request: Request) -> dict[str, Any]:
    """Retrieve a single visible incident with its audit log and evidence drill-down links."""
    _require_local(request)
    identity = actor(request)
    try:
        return security_store().alerts.get_incident(identity, str(incident_id))
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.post("/incidents/{incident_id}/transition")
def transition_incident(
    incident_id: UUID,
    payload: IncidentTransitionRequest,
    request: Request,
) -> dict[str, Any]:
    """Advance an incident through open, acknowledged, investigating, resolved, dismissed, or reopen."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        return security_store().alerts.transition_incident(identity, str(incident_id), payload)
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None
    except AlertConflictError as exc:
        raise HTTPException(409, str(exc)) from None


@router.post("/incidents/{incident_id}/assign")
def assign_incident(
    incident_id: UUID,
    payload: IncidentAssignRequest,
    request: Request,
) -> dict[str, Any]:
    """Assign an incident to an authorized local account."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        return security_store().alerts.assign_incident(identity, str(incident_id), payload)
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.post("/incidents/{incident_id}/notes")
def add_incident_note(
    incident_id: UUID,
    payload: IncidentNoteRequest,
    request: Request,
) -> dict[str, Any]:
    """Append an investigation note and sync linked operational geometry notes."""
    _require_local(request)
    identity = _require_operator_or_admin(request)
    try:
        return security_store().alerts.add_note(identity, str(incident_id), payload)
    except AlertNotFoundError as exc:
        raise HTTPException(404, str(exc)) from None


@router.get("/notifications")
def list_notifications(
    request: Request,
    unread_only: bool = Query(default=False),
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    """List in-app notifications scoped strictly to the signed-in user."""
    _require_local(request)
    identity = actor(request)
    return security_store().alerts.list_notifications(identity, unread_only=unread_only, limit=limit)


@router.post("/notifications/read-all")
def mark_all_notifications_read(request: Request) -> dict[str, int]:
    """Mark all unread notifications for the current user as read."""
    _require_local(request)
    identity = actor(request)
    updated = security_store().alerts.mark_notification_read(identity, None)
    return {"marked_read": updated}


@router.post("/notifications/{notification_id}/read")
def mark_notification_read(notification_id: UUID, request: Request) -> dict[str, int]:
    """Mark one notification belonging to the current user as read."""
    _require_local(request)
    identity = actor(request)
    updated = security_store().alerts.mark_notification_read(identity, str(notification_id))
    return {"marked_read": updated}


@router.get("/preferences")
def get_notification_preferences(request: Request) -> dict[str, Any]:
    """Fetch per-user notification filtering preferences."""
    _require_local(request)
    identity = actor(request)
    return security_store().alerts.get_preferences(identity)


@router.put("/preferences")
def update_notification_preferences(
    payload: NotificationPreferencesUpdate,
    request: Request,
) -> dict[str, Any]:
    """Update per-user notification filtering preferences."""
    _require_local(request)
    identity = actor(request)
    return security_store().alerts.update_preferences(identity, payload)
