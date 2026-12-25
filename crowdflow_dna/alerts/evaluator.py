"""Deterministic alert-rule evaluator with freshness, calibration, persistence, hysteresis, and cooldown."""

from __future__ import annotations

import math
from dataclasses import dataclass
from threading import Lock
from typing import Any

from crowdflow_dna.alerts.schemas import EXPERIMENTAL_ALERT_NOTICE, QUEUE_ALERT_NOTICE, SUPPORTED_INDICATOR_STATES

VALID_INDICATOR_EVIDENCE_LEVELS = frozenset(
    {
        "REFERENCE_MEASUREMENT_EVALUATED",
        "CONTROLLED_SCENARIO_VERIFIED",
        "REAL_WORLD_BEHAVIOUR_EVALUATED",
    }
)


@dataclass
class _RuleMonitorState:
    condition_since: float | None = None
    active: bool = False
    clear_since: float | None = None
    last_triggered_at: float = float("-inf")
    session_id: str | None = None
    queue_epoch: int | None = None


def _compare_numeric(operator: str, value: float, threshold: float) -> bool:
    if operator == "gt":
        return value > threshold
    if operator == "gte":
        return value >= threshold
    if operator == "lt":
        return value < threshold
    if operator == "lte":
        return value <= threshold
    return False


def _clear_numeric(operator: str, value: float, threshold: float, hysteresis_delta: float) -> bool:
    delta = max(0.0, float(hysteresis_delta))
    if operator == "gt":
        return value <= threshold - delta
    if operator == "gte":
        return value < threshold - delta
    if operator == "lt":
        return value >= threshold + delta
    if operator == "lte":
        return value > threshold + delta
    return True


def _finite_number(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _rule_matches_context(
    rule: dict[str, Any],
    *,
    camera_id: str | None,
    venue_ids: set[str],
    floor_ids: set[str],
    event_ids: set[str],
) -> bool:
    if not rule.get("enabled", True):
        return False
    scope = str(rule.get("scope_kind", "camera"))
    if scope == "global":
        return True
    if scope == "camera":
        return camera_id is not None and rule.get("camera_id") == camera_id
    if scope == "venue":
        return rule.get("venue_id") in venue_ids
    if scope == "floor":
        return rule.get("floor_id") in floor_ids
    if scope == "event":
        return rule.get("event_id") in event_ids
    return False


class AlertRuleEvaluator:
    """Thread-safe state machine evaluating fresh validated observations against alert rules."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._states: dict[tuple[str, str], _RuleMonitorState] = {}

    def invalidate_scope(self, scope_prefix: str) -> None:
        """Reset continuity timers for a session or camera when freshness or stream continuity drops."""
        with self._lock:
            for key, state in self._states.items():
                if key[1].startswith(scope_prefix):
                    state.condition_since = None
                    state.clear_since = None
                    state.active = False

    def clear_rule(self, rule_id: str) -> None:
        """Remove tracked state when a rule is deleted or reconfigured."""
        with self._lock:
            for key in [k for k in self._states if k[0] == rule_id]:
                del self._states[key]

    def evaluate_observation(
        self,
        *,
        rules: list[dict[str, Any]],
        observation: dict[str, Any],
        camera_id: str | None,
        session_id: str | None,
        calibrated: bool,
        venue_ids: set[str] | None = None,
        floor_ids: set[str] | None = None,
        event_ids: set[str] | None = None,
        region_occupancies: dict[str, int] | None = None,
        queue_metrics: dict[str, dict[str, Any]] | None = None,
        geometry_revision: int | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate rules strictly on valid, fresh observations. Returns new trigger payloads."""
        scope_prefix = f"{camera_id or session_id or 'global'}:"
        if (
            observation.get("valid") is not True
            or observation.get("fresh") is not True
            or observation.get("captured_at") is None
        ):
            self.invalidate_scope(scope_prefix)
            return []

        ts = _finite_number(observation.get("timestamp_s"))
        captured_at = _finite_number(observation.get("captured_at"))
        if ts is None or captured_at is None:
            self.invalidate_scope(scope_prefix)
            return []

        v_ids = venue_ids or set()
        f_ids = floor_ids or set()
        e_ids = event_ids or set()
        indicators = observation.get("indicators") if isinstance(observation.get("indicators"), list) else []
        occ_map = region_occupancies or {}
        if not occ_map and isinstance(observation.get("regions"), list):
            for reg in observation["regions"]:
                if isinstance(reg, dict) and reg.get("region_id"):
                    c_val = _finite_number(reg.get("pedestrian_count"))
                    if c_val is not None:
                        occ_map[str(reg["region_id"])] = int(c_val)

        triggered: list[dict[str, Any]] = []
        queue_metrics = queue_metrics or {}
        with self._lock:
            for rule in rules:
                if not _rule_matches_context(
                    rule,
                    camera_id=camera_id,
                    venue_ids=v_ids,
                    floor_ids=f_ids,
                    event_ids=e_ids,
                ):
                    continue
                if bool(rule.get("requires_calibration")) and not calibrated:
                    # Scientific guardrail: never evaluate physical/calibrated rules without valid calibration.
                    continue

                zone_id = rule.get("zone_id")
                metric_kind = str(rule["metric_kind"])
                # Guard persisted rules predating create-time scope validation.
                if metric_kind == "predictive_anomaly" and (zone_id or rule.get("zone_name")):
                    continue
                state_key = (str(rule["id"]), f"{scope_prefix}{zone_id or 'scene'}")
                state = self._states.setdefault(state_key, _RuleMonitorState())

                if metric_kind in {"predictive_anomaly", "queue_occupancy"} and state.session_id != session_id:
                    state.session_id = session_id
                    state.condition_since = None
                    state.clear_since = None
                    state.active = False
                cooldown_clock = captured_at if metric_kind in {"predictive_anomaly", "queue_occupancy"} else ts
                persistence_s = float(rule.get("persistence_s", 0.0))
                hysteresis_delta = float(rule.get("hysteresis_delta", 0.0))
                cooldown_s = float(rule.get("cooldown_s", 0.0))

                condition_met = False
                clear_met = False
                metric_value: float | None = None
                observed_state: str | None = None
                detail_meta: dict[str, Any] = {}
                dedup_scope = f"{camera_id or session_id or 'global'}:{zone_id or 'scene'}"

                if metric_kind == "predictive_anomaly":
                    allowed_states = set(rule.get("threshold_states") or ["HIGH", "CRITICAL"])
                    pred_state = str(observation.get("predictive_state") or "INSUFFICIENT_DATA").upper()
                    if pred_state not in SUPPORTED_INDICATOR_STATES:
                        state.condition_since = None
                        state.clear_since = None
                        state.active = False
                        continue
                    observed_state = pred_state
                    if pred_state in allowed_states:
                        condition_met = True
                        detail_meta = {
                            "predictive_anomaly_kind": observation.get("predictive_kind"),
                            "explanation": observation.get("predictive_explanation"),
                            "limitation": EXPERIMENTAL_ALERT_NOTICE,
                        }
                    else:
                        clear_met = True
                elif metric_kind == "experimental_indicator":
                    target_ind_id = rule.get("indicator_id")
                    allowed_states = set(rule.get("threshold_states") or ["HIGH", "CRITICAL"])
                    matched_indicators = [
                        item
                        for item in indicators
                        if isinstance(item, dict)
                        and (not target_ind_id or item.get("indicator_id") == target_ind_id)
                        and (not zone_id or item.get("region_id") == zone_id)
                    ]
                    if not matched_indicators:
                        state.condition_since = None
                        state.clear_since = None
                        state.active = False
                        continue
                    # Use highest-severity valid indicator matching scope; withhold invalid/incomplete ones.
                    valid_states: list[tuple[str, dict[str, Any]]] = []
                    for item in matched_indicators:
                        ev_level = (
                            item.get("metadata", {}).get("evidence_level")
                            if isinstance(item.get("metadata"), dict)
                            else None
                        )
                        if (
                            item.get("evidence_quality") == "COMPLETE"
                            and ev_level in VALID_INDICATOR_EVIDENCE_LEVELS
                        ):
                            valid_states.append((str(item.get("state", "UNAVAILABLE")), item))
                    if not valid_states:
                        state.condition_since = None
                        state.clear_since = None
                        state.active = False
                        continue
                    hit = next(((st, it) for st, it in valid_states if st in allowed_states), None)
                    if hit is not None:
                        condition_met = True
                        observed_state = hit[0]
                        detail_meta = {
                            "indicator_id": hit[1].get("indicator_id"),
                            "region_id": hit[1].get("region_id"),
                            "evidence_level": hit[1].get("metadata", {}).get("evidence_level"),
                            "limitation": EXPERIMENTAL_ALERT_NOTICE,
                        }
                    else:
                        observed_state = valid_states[0][0]
                        clear_met = observed_state in SUPPORTED_INDICATOR_STATES
                else:
                    if metric_kind == "estimated_count":
                        metric_value = _finite_number(observation.get("estimated_count"))
                    elif metric_kind == "active_tracks":
                        metric_value = _finite_number(observation.get("active_tracks"))
                    elif metric_kind == "zone_occupancy":
                        if not zone_id or str(zone_id) not in occ_map:
                            state.condition_since = None
                            state.clear_since = None
                            state.active = False
                            continue
                        metric_value = _finite_number(occ_map[str(zone_id)])
                    elif metric_kind == "queue_occupancy":
                        queue_id = rule.get("queue_id")
                        sample = queue_metrics.get(queue_id, {})
                        if sample.get("epoch") != state.queue_epoch or sample.get("gap_before"):
                            state.queue_epoch = sample.get("epoch")
                            state.condition_since = None
                            state.clear_since = None
                            state.active = False
                        metric_value = _finite_number(sample.get("occupancy"))
                        revision = sample.get("queue_revision")
                        detail_meta = {
                            "queue_id": queue_id,
                            "queue_revision": revision,
                            "tracking_epoch": state.queue_epoch,
                            "limitation": QUEUE_ALERT_NOTICE,
                        }
                        dedup_scope = f"{session_id}:{queue_id}:{revision}:{state.queue_epoch}"

                    threshold = _finite_number(rule.get("threshold_value"))
                    if metric_value is None or threshold is None:
                        state.condition_since = None
                        state.clear_since = None
                        state.active = False
                        continue
                    operator = str(rule["operator"])
                    condition_met = _compare_numeric(operator, metric_value, threshold)
                    clear_met = _clear_numeric(operator, metric_value, threshold, hysteresis_delta)

                if condition_met:
                    state.clear_since = None
                    if state.condition_since is None:
                        state.condition_since = ts
                    if (
                        not state.active
                        and (ts - state.condition_since) >= persistence_s
                        and (cooldown_clock - state.last_triggered_at) >= cooldown_s
                    ):
                        state.active = True
                        state.last_triggered_at = cooldown_clock
                        classification = (
                            "experimental_indicator"
                            if metric_kind in {"experimental_indicator", "predictive_anomaly", "queue_occupancy"}
                            else "validated_measurement_rule"
                        )
                        triggered.append(
                            {
                                "rule_id": rule["id"],
                                "rule_version": int(rule.get("version", 1)),
                                "rule_name": rule["name"],
                                "severity": rule["severity"],
                                "metric_kind": metric_kind,
                                "operator": rule["operator"],
                                "threshold_value": rule.get("threshold_value"),
                                "threshold_states": rule.get("threshold_states", []),
                                "metric_value": metric_value,
                                "observed_state": observed_state,
                                "camera_id": camera_id,
                                "session_id": session_id,
                                "venue_id": rule.get("venue_id"),
                                "floor_id": rule.get("floor_id"),
                                "event_id": rule.get("event_id"),
                                "zone_id": str(zone_id) if zone_id else None,
                                "zone_name": rule.get("zone_name") or None,
                                "geometry_revision": geometry_revision,
                                "frame_index": observation.get("source_frame_index") or observation.get("observation"),
                                "timestamp_s": ts,
                                "captured_at": captured_at,
                                "dedup_window_s": float(rule.get("dedup_window_s", 60.0)),
                                "dedup_key": f"{rule['id']}:{dedup_scope}",
                                "evidence_classification": classification,
                                "calibrated": calibrated,
                                "details": detail_meta,
                            }
                        )
                elif clear_met:
                    state.condition_since = None
                    if state.active:
                        if metric_kind in {"experimental_indicator", "predictive_anomaly"}:
                            if state.clear_since is None:
                                state.clear_since = ts
                            if (ts - state.clear_since) >= hysteresis_delta:
                                state.active = False
                        else:
                            state.active = False
        return triggered


alert_evaluator = AlertRuleEvaluator()
