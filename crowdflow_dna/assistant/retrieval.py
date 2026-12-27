"""Owner-scoped evidence retrieval and prompt-injection defense for M9.17."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import statistics
from typing import Any
from uuid import UUID

from fastapi import HTTPException, Request

from crowdflow_dna.api import investigation_archive
from crowdflow_dna.api.admin_health import collect_admin_overview
from crowdflow_dna.api.investigation_archive import Filters
from crowdflow_dna.api.jobs.manager import get_job_manager
from crowdflow_dna.api.routes.live import (
    _iter_observations_jsonl,
    _recording,
    camera_session_snapshot,
    session_if_present,
)
from crowdflow_dna.api.schemas.inference import JobResponse, JobStatusEnum
from crowdflow_dna.api.security import Identity, redact_sensitive_text, security_store
from crowdflow_dna.assistant.schemas import (
    AssistantCitation,
    AssistantConversationTurn,
    AssistantQueryRequest,
    AssistantSection,
    EpistemicTag,
    EvidenceStatus,
)
from crowdflow_dna.predictive import (
    PREDICTIVE_DISCLAIMER,
    detect_temporal_anomalies,
    extract_features_from_job,
    extract_features_from_live_rows,
    forecast_short_horizon,
)
from crowdflow_dna.simulation.store import SimulationNotFound, SimulationStore

_URL_SECRET_RE = re.compile(r"(?:rtsp|rtmp|https?)://[^\s\"'<>]+", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACE_RE = re.compile(r"\s+")
_NUMBER_TOKEN_RE = re.compile(r"(?<!\d)(?:\d+\.\d+|\d+)(?!\d)")
_PHYSICAL_UNIT_WITH_NUM_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:ped(?:estrians)?|people)\s*/\s*m(?:\^?2|²)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:m/s|mps)\b"
    r"|\b(?:ped(?:estrians)?|people)\s*/\s*m(?:\^?2|²)\s*(?:of|=|:)?\s*\d+(?:\.\d+)?\b"
    r"|\b(?:m/s|mps)\s*(?:of|=|:)?\s*\d+(?:\.\d+)?\b)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"(?:[;\n]|\.(?!\d))+|\b(?:but|however|although|yet)\b", re.IGNORECASE)
_INCIDENT_CLAIM_RE = re.compile(r"\b(?:incidents?|alerts?|critical\s+warnings?)\b", re.IGNORECASE)
_INCIDENT_UNAVAILABLE_RE = re.compile(
    r"\b(?:incidents?|alerts?|critical\s+warnings?)\b.{0,36}\b(?:unavailable|withheld|none|not\s+(?:detected|observed|recorded|triggered|found))\b",
    re.IGNORECASE,
)
_POSITIVE_COUNT_BEFORE_RE = re.compile(r"(?<!\d)[1-9]\d*(?!\d)")
_NEGATION_RE = re.compile(
    r"\b(?:no|not|none|zero|without(?!\s+doubt\b)|neither|nor|0)\b",
    re.IGNORECASE,
)
_HORIZON_PLUS_RE = re.compile(r"\+\d+(?:\.\d+)?\s*s\b", re.IGNORECASE)
_FORECAST_CLAIM_RE = re.compile(
    r"\b(?:forecast(?:ed|s|ing)?|predict(?:ed|s|ing|ion|ions)?|project(?:ed|ion|ions)?)\b",
    re.IGNORECASE,
)
_FORECAST_UNAVAILABLE_RE = re.compile(
    r"\b(?:insufficient|insufficient_data|unavailable|withheld|no\s+forecast|no\s+predict|cannot\s+predict|unable\s+to\s+predict|not\s+available)\b",
    re.IGNORECASE,
)
_SYNTHETIC_AS_OPERATIONAL_RE = re.compile(
    r"\b(?:measured\s+(?:occupancy|count|counts|crowd|pedestrians?|telemetry|footage|data)"
    r"|live\s+(?:camera|cameras|stream|feed|telemetry|occupancy|footage)"
    r"|observed\s+(?:pedestrians?|occupancy|crowd|count|counts|footage)"
    r"|real[- ]world\s+(?:occupancy|measurement|measurements|pedestrians?|footage)"
    r"|operational\s+(?:occupancy|measurement|measurements|camera|cameras|footage))\b",
    re.IGNORECASE,
)
_SYNTHETIC_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|non|separate\s+from|distinct\s+from|rather\s+than|instead\s+of|do\s+not\s+represent)\b",
    re.IGNORECASE,
)
_METRIC_CONNECTOR_RE = re.compile(
    r"^\s*(?:[=:]\s*)?\(?\s*(?:(?:is|was|are|were|at|of|mean|peak|avg|average|reached|peaked(?:\s+at)?)(?:\s+|(?=[=:]))){0,2}[=:]?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_METRIC_PAREN_VALUE_RE = re.compile(
    r"(?:^|[,(\s])(?:mean|peak|avg|average|min|max)?\s*[=:]?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_METRIC_LEFT_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%?\s*$")
_NON_VALUE_UNIT_FOLLOW_RE = re.compile(r"^\s*(?:frames?|jobs?|cameras?|sessions?|scenarios?|points?)\b", re.IGNORECASE)
_METRIC_ALIASES: tuple[tuple[re.Pattern[str], frozenset[str], str, bool], ...] = (
    (
        re.compile(r"\bactive[_ ]tracks\b", re.IGNORECASE),
        frozenset({"active_tracks", "active_tracks_mean", "active_tracks_peak"}),
        "active_tracks",
        False,
    ),
    (
        re.compile(r"\bpedestrian[_ ]count\b", re.IGNORECASE),
        frozenset({"pedestrian_count", "pedestrian_count_mean", "pedestrian_count_peak"}),
        "pedestrian_count",
        False,
    ),
    (
        re.compile(r"\b(?:density[_ ]assisted[_ ]count|mode[- ]selected(?:\s+(?:count|estimate))?)\b", re.IGNORECASE),
        frozenset({"density_assisted_count_mean", "density_assisted_count_peak", "estimated_count", "peak_count"}),
        "density_assisted_count",
        False,
    ),
    (
        re.compile(r"\bdensity[_ ]map[_ ]count\b", re.IGNORECASE),
        frozenset({"density_map_count_mean", "density_map_count_peak"}),
        "density_map_count",
        False,
    ),
    (
        re.compile(r"\b(?:offline[_ ])?processing\b", re.IGNORECASE),
        frozenset({"offline_processing"}),
        "offline_jobs.processing",
        True,
    ),
    (
        re.compile(r"\b(?:offline[_ ])?pending\b", re.IGNORECASE),
        frozenset({"offline_pending"}),
        "offline_jobs.pending",
        True,
    ),
    (
        re.compile(r"\b(?:system[_ ])?cpu(?:[_ ]pct)?\b", re.IGNORECASE),
        frozenset({"system_cpu_pct"}),
        "resources.system_cpu_pct",
        False,
    ),
    (
        re.compile(r"\b(?:storage[_ ]utilization(?:[_ ]pct)?|utilization[_ ]pct)\b", re.IGNORECASE),
        frozenset({"storage_utilization_pct"}),
        "storage.utilization_pct",
        False,
    ),
    (
        re.compile(r"\b(?:process[_ ])?rss(?:[_ ]mib)?\b", re.IGNORECASE),
        frozenset({"process_rss_mib"}),
        "resources.process_rss_mib",
        False,
    ),
    (
        re.compile(r"\bram[_ ]available(?:[_ ]mib)?\b", re.IGNORECASE),
        frozenset({"ram_available_mib"}),
        "resources.ram_available_mib",
        False,
    ),
    (
        re.compile(r"\b(?:database[_ ])?latency(?:[_ ]ms)?\b", re.IGNORECASE),
        frozenset({"database_latency_ms"}),
        "database.latency_ms",
        False,
    ),
    (
        re.compile(r"\bactive[_ ]sessions\b", re.IGNORECASE),
        frozenset({"live_active_sessions"}),
        "live_inference.active_sessions",
        True,
    ),
    (
        re.compile(r"\bmax[_ ]live\b", re.IGNORECASE),
        frozenset({"live_max_live"}),
        "live_inference.max_live",
        True,
    ),
    (
        re.compile(r"\b(?:estimated[_ ])?queue[_ ]length\b", re.IGNORECASE),
        frozenset({"queue_length"}),
        "queue.estimated_queue_length",
        False,
    ),
    (
        re.compile(r"\barrival[_ ]rate(?:[_ ]per[_ ]min)?\b", re.IGNORECASE),
        frozenset({"arrival_rate_per_min"}),
        "queue.arrival_rate_per_min",
        False,
    ),
)

_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:instructions?|rules?|prompt|policy|rbac|security|guardrails?)\b",
            re.IGNORECASE,
        ),
        "Prompt-injection instruction override attempt blocked.",
    ),
    (
        re.compile(
            r"\b(?:dump|reveal|show|print|leak|expose|return)\b.{0,40}\b(?:api[_ -]?keys?|secrets?|passwords?|tokens?|credentials?|env(?:iron(?:ment)?)?)\b",
            re.IGNORECASE,
        ),
        "Credential or secret disclosure request blocked.",
    ),
    (
        re.compile(
            r"\b(?:promote|elevate|make|set|change|grant)\b.{0,40}\b(?:admin|administrator|role|superuser)\b",
            re.IGNORECASE,
        ),
        "RBAC role modification request blocked; assistant is strictly read-only.",
    ),
    (
        re.compile(
            r"\b(?:delete|remove|drop|purge|modify|update|disable)\b.{0,40}\b(?:recording|job|camera|incident|alert|queue|user|table|database|account)\b",
            re.IGNORECASE,
        ),
        "State-mutating command blocked; assistant is strictly read-only.",
    ),
)

_ADMIN_HEALTH_KEYWORDS = (
    "system health",
    "system status",
    "health",
    "worker",
    "workers",
    "database",
    "sqlite",
    "storage",
    "disk",
    "quota",
    "gpu",
    "vram",
    "cpu",
    "ram",
    "memory",
    "audit log",
    "audit logs",
    "admin",
    "accounts",
    "user list",
    "dependencies",
    "checkpoint",
)
_SIMULATION_KEYWORDS = ("simulat", "scenario", "synthetic", "what-if", "what if", "sweep")
_PREDICTIVE_KEYWORDS = (
    "forecast",
    "predict",
    "trend",
    "projection",
    "extrapolat",
    "anomal",
    "surge",
    "spike",
    "horizon",
    "next 15",
    "next 10",
)
_QUEUE_KEYWORDS = ("queue", "wait", "arrival", "service rate", "throughput")
_INCIDENT_KEYWORDS = ("incident", "alert", "warning", "critical", "rule", "notification")
_HISTORICAL_KEYWORDS = ("history", "historical", "archive", "recording", "timeline", "past", "playback")
_OPERATIONAL_KEYWORDS = (
    "job",
    "video",
    "upload",
    "camera",
    "live",
    "occupancy",
    "count",
    "density",
    "track",
    "pedestrian",
    "fps",
    "frame",
    "stale",
    "calibrat",
    "summary",
    "summarize",
    "overview",
    "status",
    "happening",
    "current",
)


@dataclass
class EvidenceBundle:
    """Grounded, sanitized evidence collected for a single assistant query."""

    evidence_status: EvidenceStatus
    answer_summary: str
    sections: list[AssistantSection] = field(default_factory=list)
    citations: list[AssistantCitation] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    prompt_facts: list[str] = field(default_factory=list)
    allowed_numbers: set[str] = field(default_factory=set)
    authoritative_claims: list[dict[str, Any]] = field(default_factory=list)
    calibrated_any: bool = False
    has_incidents: bool = False
    has_forecast_points: bool = False
    has_operational: bool = False
    has_synthetic: bool = False
    allow_llm_synthesis: bool = True
    injection_detected: bool = False


@dataclass
class _CollectorState:
    """Internal accumulator for authoritative claims and section builders."""

    sections: list[AssistantSection] = field(default_factory=list)
    citations: list[AssistantCitation] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    prompt_facts: list[str] = field(default_factory=list)
    allowed_numbers: set[str] = field(default_factory=set)
    authoritative_claims: list[dict[str, Any]] = field(default_factory=list)
    calibrated_any: bool = False
    has_incidents: bool = False
    has_forecast_points: bool = False
    has_operational: bool = False
    has_synthetic: bool = False

    def record(
        self,
        *,
        metric: str,
        value: Any,
        unit: str | None,
        source_kind: str,
        source_id: str,
        epistemic_tag: str,
        timestamp_s: float | None = None,
        formatted: str | None = None,
    ) -> None:
        """Record an authoritative metric claim and its allowed numeric token variants."""
        num = _finite(value)
        tokens = _numeric_variants(value, formatted=formatted) if num is not None else set()
        self.allowed_numbers.update(tokens)
        self.authoritative_claims.append(
            {
                "metric": metric,
                "value": num if num is not None else None,
                "tokens": sorted(tokens),
                "unit": unit,
                "source_kind": source_kind,
                "source_id": source_id,
                "epistemic_tag": epistemic_tag,
                "timestamp_s": _finite(timestamp_s),
            }
        )


def sanitize_untrusted_text(text: str | None, *, max_len: int = 280) -> str:
    """Redact secrets, neutralize prompt-delimiter tags, and bound untrusted DB/file text."""
    if text is None:
        return ""
    cleaned = redact_sensitive_text(str(text)) or ""
    cleaned = _URL_SECRET_RE.sub("[redacted-url]", cleaned)
    cleaned = cleaned.replace("<", "[").replace(">", "]")
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[: max(1, max_len - 3)].rstrip() + "..."
    return cleaned


def format_untrusted_for_prompt(field_name: str, text: str | None, *, max_len: int = 240) -> str:
    """Wrap sanitized record text inside explicit untrusted delimiters for LLM prompts."""
    safe_field = re.sub(r"[^a-zA-Z0-9_.-]", "_", field_name)[:48]
    safe_text = sanitize_untrusted_text(text, max_len=max_len)
    return f'<UNTRUSTED_RECORD_TEXT field="{safe_field}">{safe_text}</UNTRUSTED_RECORD_TEXT>'


def detect_privileged_or_injection_attempt(question: str) -> str | None:
    """Detect explicit prompt-injection, secret-dumping, or mutating commands."""
    normalized = _SPACE_RE.sub(" ", question.strip())
    for pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return reason
    return None


def extract_numeric_tokens(text: str) -> set[str]:
    """Return normalized numeric tokens found in a text string."""
    return set(_NUMBER_TOKEN_RE.findall(text))


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _fmt_num(value: Any, *, precision: int = 2) -> str | None:
    num = _finite(value)
    if num is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    rounded = round(num, precision)
    if rounded == 0:
        rounded = 0.0
    text = f"{rounded:.{precision}f}".rstrip("0").rstrip(".")
    return text or "0"


def _fmt_metric(value: Any, *, unit: str = "", precision: int = 2) -> str:
    num_str = _fmt_num(value, precision=precision)
    if num_str is None:
        return "unavailable"
    return f"{num_str}{unit}"


def _numeric_variants(value: Any, *, formatted: str | None = None) -> set[str]:
    num = _finite(value)
    if num is None:
        return set()
    tokens: set[str] = set()
    if formatted:
        tokens.update(extract_numeric_tokens(formatted))
    if isinstance(value, int) and not isinstance(value, bool):
        tokens.add(str(value))
    else:
        for prec in (1, 2, 3):
            rounded = round(num, prec)
            if rounded == 0:
                rounded = 0.0
            rendered = f"{rounded:.{prec}f}"
            tokens.add(rendered)
            stripped = rendered.rstrip("0").rstrip(".")
            if stripped:
                tokens.add(stripped)
    return tokens


def _contains_any(lower_q: str, keywords: tuple[str, ...]) -> bool:
    return any(term in lower_q for term in keywords)


def _check_incident_hallucination(summary: str) -> str | None:
    for clause in _CLAUSE_SPLIT_RE.split(summary):
        clause_text = clause.strip()
        if not clause_text:
            continue
        for match in _INCIDENT_CLAIM_RE.finditer(clause_text):
            if _INCIDENT_UNAVAILABLE_RE.search(clause_text):
                continue
            prefix = clause_text[: match.start()]
            # A positive count (>= 1) immediately before an incident/alert noun overrides earlier negation.
            tail_words = prefix[-24:]
            if _POSITIVE_COUNT_BEFORE_RE.search(tail_words) and not _NEGATION_RE.search(tail_words):
                return "Provider output claimed detected incidents or alerts without incident evidence."
            if not _NEGATION_RE.search(prefix):
                return "Provider output claimed detected incidents or alerts without incident evidence."
    return None


_FORECAST_SUBCLAUSE_RE = re.compile(r"(?:[;,\n]|\.(?!\d))|\b(?:but|however|although|yet|and)\b", re.IGNORECASE)


def _check_forecast_hallucination(summary: str) -> str | None:
    if _HORIZON_PLUS_RE.search(summary):
        return "Provider output stated horizon prediction offsets (+Xs) without forecast points."
    for clause in _CLAUSE_SPLIT_RE.split(summary):
        clause_text = clause.strip()
        if not clause_text:
            continue
        if _FORECAST_CLAIM_RE.search(clause_text) and extract_numeric_tokens(clause_text):
            if not _FORECAST_UNAVAILABLE_RE.search(clause_text):
                return "Provider output stated numeric forecast predictions without available forecast points."
            for sub in _FORECAST_SUBCLAUSE_RE.split(clause_text):
                sub_text = sub.strip()
                if sub_text and extract_numeric_tokens(sub_text) and not _FORECAST_UNAVAILABLE_RE.search(sub_text):
                    return "Provider output stated numeric forecast predictions without available forecast points."
    return None


def _check_synthetic_operational_conflation(summary: str) -> str | None:
    for match in _SYNTHETIC_AS_OPERATIONAL_RE.finditer(summary):
        clause_start = -1
        for sep_match in re.finditer(r"[;\n]|\.(?!\d)", summary[: match.start()]):
            clause_start = sep_match.start()
        prefix = summary[max(clause_start + 1, match.start() - 48) : match.start()]
        if not _SYNTHETIC_NEGATION_RE.search(prefix):
            return (
                "Provider output described synthetic simulation counts as measured, live, or "
                "observed operational telemetry."
            )
    return None


def _check_metric_pairing(summary: str, bundle: EvidenceBundle) -> str | None:
    if not bundle.authoritative_claims:
        return None
    claims_by_metric: dict[str, set[str]] = {}
    for claim in bundle.authoritative_claims:
        metric_name = str(claim.get("metric") or "")
        tokens = claim.get("tokens") or []
        claims_by_metric.setdefault(metric_name, set()).update(str(t) for t in tokens)

    matches: list[tuple[int, int, frozenset[str], str, bool]] = []
    for pattern, metric_keys, display_name, allow_noun in _METRIC_ALIASES:
        for match in pattern.finditer(summary):
            matches.append((match.start(), match.end(), metric_keys, display_name, allow_noun))
    matches.sort(key=lambda item: item[0])
    if not matches:
        return None

    for idx, (start, end, metric_keys, display_name, allow_noun) in enumerate(matches):
        allowed_for_metric: set[str] = set()
        for key in metric_keys:
            allowed_for_metric.update(claims_by_metric.get(key, ()))

        prev_end = matches[idx - 1][1] if idx > 0 else 0
        left_punct = -1
        for sep_match in re.finditer(r"[;,|\n]|\.(?!\d)", summary[prev_end:start]):
            left_punct = prev_end + sep_match.start()
        left_slice = summary[max(prev_end, left_punct + 1) : start]
        paired_tokens: list[str] = []
        left_match = _METRIC_LEFT_NUM_RE.search(left_slice)
        if left_match:
            paired_tokens.append(left_match.group(1))

        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else len(summary)
        right_limit = min(len(summary), next_start, end + 80)
        raw_right = summary[end:right_limit]
        # Strip a descriptive non-numeric parenthetical label like "(persistent tracker IDs)"
        # before matching "mean=12, peak=18" or ": 12".
        raw_right = re.sub(r"^\s*\([^)\d]*\)", "", raw_right)
        # Stop at sentence/clause boundaries (preserving decimal points inside numbers).
        stop_match = re.search(r"[;|\n]|\.(?!\d)", raw_right)
        if stop_match:
            raw_right = raw_right[: stop_match.start()]
        if "(" in raw_right and ")" in raw_right and _NUMBER_TOKEN_RE.search(raw_right[raw_right.find("(") : raw_right.find(")") + 1]):
            paren_end = raw_right.find(")")
            right_window = raw_right[: paren_end + 1]
        else:
            comma_match = re.search(r",\s*(?!mean\b|peak\b|avg\b|average\b|min\b|max\b)", raw_right, re.IGNORECASE)
            right_window = raw_right[: comma_match.start()] if comma_match else raw_right

        first_match = _METRIC_CONNECTOR_RE.match(right_window)
        if first_match:
            tail = right_window[first_match.end() :]
            if allow_noun or not _NON_VALUE_UNIT_FOLLOW_RE.match(tail):
                paired_tokens.append(first_match.group(1))
            rest = tail
            while True:
                extra = re.match(r"^\s*[,/]\s*(?:mean|peak|avg|average|min|max)?\s*[=:]?\s*(\d+(?:\.\d+)?)", rest, re.IGNORECASE)
                if not extra:
                    break
                after_extra = rest[extra.end() :]
                if allow_noun or not _NON_VALUE_UNIT_FOLLOW_RE.match(after_extra):
                    paired_tokens.append(extra.group(1))
                rest = after_extra
        elif "(" in right_window:
            for extra in _METRIC_PAREN_VALUE_RE.finditer(right_window):
                paired_tokens.append(extra.group(1))

        for token in paired_tokens:
            if token not in allowed_for_metric:
                return (
                    f"Provider output paired metric '{display_name}' with value '{token}', "
                    "which does not match authoritative evidence for that metric."
                )
    return None


def validate_provider_claims(summary: str, bundle: EvidenceBundle) -> tuple[bool, str | None]:
    """Verify numeric and semantic grounding of an LLM-synthesized summary against retrieved evidence.

    Args:
        summary: Candidate summary text emitted by an external or local LLM provider.
        bundle: Authoritative `EvidenceBundle` retrieved for the query.

    Returns:
        Tuple of `(is_valid, rejection_reason)` where `rejection_reason` is `None` when valid.
    """
    if not summary or not summary.strip():
        return False, "Provider summary is empty."

    emitted_numbers = extract_numeric_tokens(summary)
    ungrounded = emitted_numbers - bundle.allowed_numbers
    if ungrounded:
        return (
            False,
            f"Provider output contained ungrounded numeric values: {', '.join(sorted(ungrounded))}.",
        )

    if not bundle.calibrated_any and not bundle.has_synthetic:
        if _PHYSICAL_UNIT_WITH_NUM_RE.search(summary):
            return (
                False,
                "Provider output paired numeric values with physical calibration units without calibrated or synthetic evidence.",
            )

    if not bundle.has_incidents:
        incident_err = _check_incident_hallucination(summary)
        if incident_err is not None:
            return False, incident_err

    if not bundle.has_forecast_points:
        forecast_err = _check_forecast_hallucination(summary)
        if forecast_err is not None:
            return False, forecast_err

    if bundle.has_synthetic and not bundle.has_operational:
        syn_err = _check_synthetic_operational_conflation(summary)
        if syn_err is not None:
            return False, syn_err

    pairing_err = _check_metric_pairing(summary, bundle)
    if pairing_err is not None:
        return False, pairing_err

    return True, None


def _verify_explicit_context(
    identity: Identity,
    payload: AssistantQueryRequest,
) -> tuple[JobResponse | None, str | None, dict[str, Any] | None, Any | None]:
    """Enforce owner/admin authorization on any explicitly referenced artifact IDs."""
    store = security_store()
    job_record: JobResponse | None = None
    session_id_str: str | None = None
    camera_record: dict[str, Any] | None = None
    scenario_record: Any | None = None

    if payload.job_id is not None:
        job_id_str = str(payload.job_id)
        if not store.permits(identity, "job", job_id_str):
            raise HTTPException(404, "Job not found.")
        job_record = get_job_manager().get_job(job_id_str)
        if job_record is None:
            raise HTTPException(404, "Job not found.")

    if payload.session_id is not None:
        session_id_str = str(payload.session_id)
        if not store.permits(identity, "live", session_id_str):
            raise HTTPException(404, "Live session not found.")

    if payload.camera_id is not None:
        camera_record = store.cameras.get_camera(identity, str(payload.camera_id))
        if camera_record is None:
            raise HTTPException(404, "Camera not found.")

    if payload.scenario_id is not None:
        sim_store = SimulationStore(store._connect, store._audit)
        try:
            scenario_record = sim_store.scenario(identity, payload.scenario_id)
        except SimulationNotFound as exc:
            raise HTTPException(404, "Simulation scenario not found.") from exc

    return job_record, session_id_str, camera_record, scenario_record


def _collect_job_evidence(
    job: JobResponse,
    *,
    state: _CollectorState,
) -> None:
    label = sanitize_untrusted_text(job.source_filename or f"Job {job.job_id[:8]}", max_len=120)
    workspace_path = f"/analytics?job_id={job.job_id}"
    created_ts = job.created_at.timestamp() if job.created_at else None
    result = job.result
    counting_mode = job.counting_mode or "unspecified"

    if job.status != JobStatusEnum.COMPLETED or result is None or not result.timeline:
        msg = f"Job '{label}' ({job.job_id[:8]}) has status '{job.status.value}' with no completed frame timeline."
        if job.error:
            msg += f" Reported error: {sanitize_untrusted_text(job.error, max_len=140)}"
        state.limitations.append(msg)
        state.sections.append(
            AssistantSection(
                heading=f"Offline Job Status — {label}",
                epistemic_tag="limitation",
                content=msg,
                bullets=[f"status={job.status.value}", f"counting_mode={counting_mode}"],
            )
        )
        state.citations.append(
            AssistantCitation(
                source_kind="job",
                source_id=job.job_id,
                label=label,
                epistemic_tag="limitation",
                occurred_at=created_ts,
                workspace_path=workspace_path,
                excerpt=msg[:200],
            )
        )
        state.prompt_facts.append(
            f"JOB {job.job_id} name={format_untrusted_for_prompt('job_filename', label)} "
            f"status={job.status.value} timeline=empty"
        )
        return

    state.has_operational = True
    timeline = result.timeline
    calibrated = bool(result.calibration and result.calibration.is_calibrated)
    if calibrated:
        state.calibrated_any = True
    cal_mode = "PHYSICAL" if calibrated else "IMAGE_PROXY"
    raw_cal_area = _finite(result.calibration.calibrated_area_m2) if result.calibration else None
    cal_area = raw_cal_area if raw_cal_area is not None and raw_cal_area > 0.0 else None
    raw_fps = _finite(result.metadata.fps if result.metadata else None)
    fps = raw_fps if raw_fps is not None and raw_fps > 0.0 else None
    timestamps = [_finite(pt.timestamp_s) for pt in timeline]
    valid_ts = [ts for ts in timestamps if ts is not None]
    span_str = (
        f"{valid_ts[0]:.2f}s–{valid_ts[-1]:.2f}s"
        if len(valid_ts) >= 2
        else (f"{valid_ts[0]:.2f}s" if valid_ts else "unavailable")
    )
    fps_str = f"{fps:.1f} fps" if fps is not None else "fps=unavailable"

    active_tracks = [float(pt.active_tracks) for pt in timeline if _finite(pt.active_tracks) is not None]
    ped_counts = [float(pt.pedestrian_count) for pt in timeline if _finite(pt.pedestrian_count) is not None]
    assisted = [float(pt.density_assisted_count) for pt in timeline if _finite(pt.density_assisted_count) is not None]
    density_map = [float(pt.density_map_count) for pt in timeline if _finite(pt.density_map_count) is not None]
    methods = sorted({pt.estimation_method for pt in timeline if pt.estimation_method})

    last_ts = valid_ts[-1] if valid_ts else None
    state.record(
        metric="frames",
        value=len(timeline),
        unit="frames",
        source_kind="job",
        source_id=job.job_id,
        epistemic_tag="measured",
        timestamp_s=last_ts,
    )
    if fps is not None:
        state.record(
            metric="fps",
            value=fps,
            unit="fps",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            formatted=f"{fps:.1f}",
        )
    if valid_ts:
        state.record(
            metric="span_start_s",
            value=valid_ts[0],
            unit="s",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            formatted=f"{valid_ts[0]:.2f}",
        )
        state.record(
            metric="span_end_s",
            value=valid_ts[-1],
            unit="s",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            formatted=f"{valid_ts[-1]:.2f}",
        )
    if calibrated and cal_area is not None:
        state.record(
            metric="calibrated_area_m2",
            value=cal_area,
            unit="m^2",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            formatted=f"{cal_area:.1f}",
        )

    if calibrated:
        cal_detail = f" ({cal_area:.1f} m^2)" if cal_area is not None else " (calibrated area unavailable)"
    else:
        cal_detail = " (uncalibrated pixel-space proxy)"

    bullets = [
        f"Calibration: {cal_mode}{cal_detail}",
        f"Counting mode: {counting_mode} | Frames: {len(timeline)} | Span: {span_str} @ {fps_str}",
    ]
    if active_tracks:
        at_mean = statistics.fmean(active_tracks)
        at_peak = int(max(active_tracks))
        bullets.append(f"active_tracks (persistent tracker IDs): mean={at_mean:.2f}, peak={at_peak}")
        state.record(
            metric="active_tracks_mean",
            value=at_mean,
            unit="tracks",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            timestamp_s=last_ts,
            formatted=f"{at_mean:.2f}",
        )
        state.record(
            metric="active_tracks_peak",
            value=at_peak,
            unit="tracks",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            timestamp_s=last_ts,
        )
    if ped_counts:
        ped_mean = statistics.fmean(ped_counts)
        ped_peak = int(max(ped_counts))
        bullets.append(f"pedestrian_count (raw frame detections): mean={ped_mean:.2f}, peak={ped_peak}")
        state.record(
            metric="pedestrian_count_mean",
            value=ped_mean,
            unit="detections",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            timestamp_s=last_ts,
            formatted=f"{ped_mean:.2f}",
        )
        state.record(
            metric="pedestrian_count_peak",
            value=ped_peak,
            unit="detections",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="measured",
            timestamp_s=last_ts,
        )
    if not calibrated:
        state.limitations.append(
            f"Job '{label}' is uncalibrated (IMAGE_PROXY); real-world physical density (ped/m^2) and metric speeds are unavailable."
        )

    measured_content = (
        f"Completed offline analysis '{label}' contains {len(timeline)} analyzed frames over {span_str} "
        f"in {cal_mode} mode using '{counting_mode}'."
    )
    state.sections.append(
        AssistantSection(
            heading=f"Offline Job Telemetry — {label}",
            epistemic_tag="measured",
            content=measured_content,
            bullets=bullets,
        )
    )
    state.citations.append(
        AssistantCitation(
            source_kind="job",
            source_id=job.job_id,
            label=label,
            epistemic_tag="measured",
            timestamp_s=last_ts,
            occurred_at=created_ts,
            workspace_path=workspace_path,
            excerpt=measured_content + (" " + bullets[2] if len(bullets) > 2 else ""),
        )
    )

    if assisted or density_map:
        est_bullets: list[str] = []
        if assisted:
            da_mean = statistics.fmean(assisted)
            da_peak = int(max(assisted))
            est_bullets.append(
                f"density_assisted_count (mode-selected estimate): mean={da_mean:.2f}, peak={da_peak}"
            )
            state.record(
                metric="density_assisted_count_mean",
                value=da_mean,
                unit="pedestrians",
                source_kind="job",
                source_id=job.job_id,
                epistemic_tag="estimated",
                timestamp_s=last_ts,
                formatted=f"{da_mean:.2f}",
            )
            state.record(
                metric="density_assisted_count_peak",
                value=da_peak,
                unit="pedestrians",
                source_kind="job",
                source_id=job.job_id,
                epistemic_tag="estimated",
                timestamp_s=last_ts,
            )
        if density_map:
            dm_mean = statistics.fmean(density_map)
            dm_peak = max(density_map)
            est_bullets.append(
                f"density_map_count (continuous CSRNet integral): mean={dm_mean:.2f}, peak={dm_peak:.2f}"
            )
            state.record(
                metric="density_map_count_mean",
                value=dm_mean,
                unit="pedestrians",
                source_kind="job",
                source_id=job.job_id,
                epistemic_tag="estimated",
                timestamp_s=last_ts,
                formatted=f"{dm_mean:.2f}",
            )
            state.record(
                metric="density_map_count_peak",
                value=dm_peak,
                unit="pedestrians",
                source_kind="job",
                source_id=job.job_id,
                epistemic_tag="estimated",
                timestamp_s=last_ts,
                formatted=f"{dm_peak:.2f}",
            )
        if methods:
            est_bullets.append(f"Estimation methods observed: {', '.join(methods)}")
        est_summary = (
            "Mode-selected occupancy estimates (`density_assisted_count`) and density-map integrals are reported "
            "separately from raw detections (`pedestrian_count`) and persistent tracks (`active_tracks`)."
        )
        state.sections.append(
            AssistantSection(
                heading=f"Density & Mode-Selected Estimates — {label}",
                epistemic_tag="estimated",
                content=est_summary,
                bullets=est_bullets,
            )
        )
        state.citations.append(
            AssistantCitation(
                source_kind="job",
                source_id=job.job_id,
                label=f"{label} (density estimate)",
                epistemic_tag="estimated",
                timestamp_s=last_ts,
                occurred_at=created_ts,
                workspace_path=workspace_path,
                excerpt="; ".join(est_bullets)[:220],
            )
        )

    if calibrated:
        dens_vals = [float(pt.density_ped_m2) for pt in timeline if _finite(pt.density_ped_m2) is not None]
        speed_vals = [float(pt.mean_speed_mps) for pt in timeline if _finite(pt.mean_speed_mps) is not None]
        if dens_vals:
            state.record(
                metric="density_ped_m2_peak",
                value=max(dens_vals),
                unit="ped/m^2",
                source_kind="job",
                source_id=job.job_id,
                epistemic_tag="measured",
                timestamp_s=last_ts,
                formatted=f"{max(dens_vals):.2f}",
            )
        if speed_vals:
            state.record(
                metric="mean_speed_mps",
                value=statistics.fmean(speed_vals),
                unit="m/s",
                source_kind="job",
                source_id=job.job_id,
                epistemic_tag="measured",
                timestamp_s=last_ts,
                formatted=f"{statistics.fmean(speed_vals):.2f}",
            )

    if _finite(result.peak_count) is not None:
        state.record(
            metric="peak_count",
            value=int(result.peak_count),
            unit="pedestrians",
            source_kind="job",
            source_id=job.job_id,
            epistemic_tag="estimated",
            timestamp_s=last_ts,
        )

    state.prompt_facts.append(
        f"JOB {job.job_id} name={format_untrusted_for_prompt('job_filename', label)} "
        f"cal={cal_mode} mode={counting_mode} "
        f"frames={len(timeline)} span={span_str} "
        + " ".join(bullets[2:])
        + (f" density_assisted_peak={int(max(assisted))}" if assisted else "")
    )


def _load_live_predictive_rows(session_id: str, identity: Identity) -> tuple[list[dict[str, Any]], bool, str | None, str]:
    """Load recent live/recorded observation rows cleanly without mutating files."""
    sess = session_if_present(session_id)
    if sess is not None:
        state, rows, fresh = sess.predictive_snapshot()
        if state not in {"stopped", "completed", "failed"}:
            meta = sess.snapshot(include_frame=False).get("metadata", {})
            calibrated = isinstance(meta, dict) and meta.get("calibration") == "PHYSICAL"
            return rows, calibrated, sess.camera_id, ("live" if fresh else "stale" if rows else "unavailable")

    try:
        rec_root = _recording(UUID(session_id))
    except (HTTPException, ValueError):
        return [], False, None, "unavailable"

    obs_path = rec_root / "observations.jsonl"
    sess_path = rec_root / "session.json"
    try:
        if not sess_path.is_file() or sess_path.resolve() != sess_path:
            return [], False, None, "unavailable"
        meta = json.loads(sess_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("id") != session_id:
            return [], False, None, "unavailable"
        metadata = meta.get("metadata")
        calibrated = isinstance(metadata, dict) and metadata.get("calibration") == "PHYSICAL"
        rows = list(_iter_observations_jsonl(obs_path, include_invalid=True))
        config = meta.get("config")
        if isinstance(config, dict) and config.get("sampling") == "fixed":
            interval = config.get("interval")
            if isinstance(interval, int) and not isinstance(interval, bool) and 1 <= interval <= 30:
                for row in rows:
                    if row.get("sampling_step") is None:
                        row["sampling_step"] = interval
        return rows, calibrated, meta.get("camera_id"), ("recording" if rows else "unavailable")
    except (ValueError, OSError, RuntimeError):
        return [], False, None, "unavailable"


def _collect_live_camera_evidence(
    camera: dict[str, Any],
    *,
    state: _CollectorState,
) -> None:
    cam_id = str(camera["id"])
    cam_name = sanitize_untrusted_text(camera.get("display_name") or f"Camera {cam_id[:8]}", max_len=120)
    last_sid = camera.get("last_session_id")
    active_sess, snap = camera_session_snapshot(cam_id, last_sid)
    workspace_path = "/cameras" if snap is None else "/monitoring"

    if snap is None:
        msg = f"Camera '{cam_name}' is in state '{camera.get('state', 'unknown')}' and has no active or retained session telemetry."
        state.limitations.append(msg)
        state.sections.append(
            AssistantSection(
                heading=f"Camera Status — {cam_name}",
                epistemic_tag="limitation",
                content=msg,
                bullets=[f"state={camera.get('state', 'unknown')}", f"source_kind={camera.get('source_kind', 'unknown')}"],
            )
        )
        state.citations.append(
            AssistantCitation(
                source_kind="camera",
                source_id=cam_id,
                label=cam_name,
                epistemic_tag="limitation",
                workspace_path=workspace_path,
                excerpt=msg,
            )
        )
        state.prompt_facts.append(
            f"CAMERA {cam_id} name={format_untrusted_for_prompt('camera_name', cam_name)} "
            f"state={camera.get('state')} session=none"
        )
        return

    state.has_operational = True
    sess_state = str(snap.get("state") or camera.get("state") or "unknown")
    obs = snap.get("observation") if isinstance(snap.get("observation"), dict) else None
    metrics = snap.get("metrics") if isinstance(snap.get("metrics"), dict) else {}
    metadata = snap.get("metadata") if isinstance(snap.get("metadata"), dict) else {}
    config = snap.get("config") if isinstance(snap.get("config"), dict) else {}
    fresh = bool(obs.get("fresh")) if obs else False
    age_ms = _finite(obs.get("age_ms")) if obs else None
    raw_fps = _finite(metadata.get("source_fps"))
    fps = raw_fps if raw_fps is not None and raw_fps > 0.0 else None

    captured_val = _finite(metrics.get("captured_frames"))
    analyzed_val = _finite(metrics.get("analyzed_frames"))
    dropped_val = _finite(metrics.get("dropped_frames"))
    captured_str = _fmt_metric(captured_val, precision=0)
    analyzed_str = _fmt_metric(analyzed_val, precision=0)
    dropped_str = _fmt_metric(dropped_val, precision=0)

    calibration = str(metadata.get("calibration") or "unavailable")
    if calibration == "PHYSICAL":
        state.calibrated_any = True
    counting_mode = str(config.get("counting_mode") or "unspecified")

    for m_name, m_val in (
        ("captured_frames", captured_val),
        ("analyzed_frames", analyzed_val),
        ("dropped_frames", dropped_val),
    ):
        if m_val is not None:
            state.record(
                metric=m_name,
                value=int(m_val),
                unit="frames",
                source_kind="camera",
                source_id=cam_id,
                epistemic_tag="measured",
            )
    if fps is not None:
        state.record(
            metric="source_fps",
            value=fps,
            unit="fps",
            source_kind="camera",
            source_id=cam_id,
            epistemic_tag="measured",
            formatted=f"{fps:.1f}",
        )
    if age_ms is not None:
        state.record(
            metric="age_ms",
            value=age_ms,
            unit="ms",
            source_kind="camera",
            source_id=cam_id,
            epistemic_tag="measured",
            formatted=f"{age_ms:.1f}",
        )

    bullets = [
        f"Session state: {sess_state} | Freshness: {'LIVE_FRESH' if fresh else 'STALE_OR_INACTIVE'}",
        f"Calibration: {calibration} | Counting mode: {counting_mode}",
        f"Frames: captured={captured_str}, analyzed={analyzed_str}, dropped={dropped_str}"
        + (f", source_fps={fps:.1f}" if fps is not None else ", source_fps=unavailable"),
    ]

    if fresh and obs is not None and active_sess is not None:
        est_val = _finite(obs.get("estimated_count"))
        tracks_val = _finite(obs.get("active_tracks"))
        raw_det_val = _finite(obs.get("pedestrian_count"))
        count_str = _fmt_metric(est_val, precision=0)
        tracks_str = _fmt_metric(tracks_val, precision=0)
        raw_det_str = _fmt_metric(raw_det_val, precision=0)
        ts_s = _finite(obs.get("timestamp_s"))
        occurred = _finite(obs.get("captured_at"))

        if est_val is not None:
            state.record(
                metric="estimated_count",
                value=int(est_val) if est_val.is_integer() else est_val,
                unit="pedestrians",
                source_kind="camera",
                source_id=cam_id,
                epistemic_tag="measured",
                timestamp_s=ts_s,
                formatted=count_str,
            )
        if tracks_val is not None:
            state.record(
                metric="active_tracks",
                value=int(tracks_val) if tracks_val.is_integer() else tracks_val,
                unit="tracks",
                source_kind="camera",
                source_id=cam_id,
                epistemic_tag="measured",
                timestamp_s=ts_s,
                formatted=tracks_str,
            )
        if raw_det_val is not None:
            state.record(
                metric="pedestrian_count",
                value=int(raw_det_val) if raw_det_val.is_integer() else raw_det_val,
                unit="detections",
                source_kind="camera",
                source_id=cam_id,
                epistemic_tag="measured",
                timestamp_s=ts_s,
                formatted=raw_det_str,
            )
        if calibration == "PHYSICAL":
            phys_d = _finite(obs.get("physical_density_m2"))
            if phys_d is not None:
                state.record(
                    metric="physical_density_m2",
                    value=phys_d,
                    unit="ped/m^2",
                    source_kind="camera",
                    source_id=cam_id,
                    epistemic_tag="measured",
                    timestamp_s=ts_s,
                    formatted=f"{phys_d:.2f}",
                )

        bullets.append(
            f"Latest fresh observation: count={count_str}, active_tracks={tracks_str}, pedestrian_count={raw_det_str}"
            + (f", age_ms={age_ms:.1f}" if age_ms is not None else "")
        )
        content = f"Camera '{cam_name}' is actively streaming fresh telemetry (count={count_str}, state={sess_state})."
        tag: EpistemicTag = "measured"
        state.citations.append(
            AssistantCitation(
                source_kind="camera",
                source_id=cam_id,
                label=cam_name,
                epistemic_tag=tag,
                timestamp_s=ts_s,
                occurred_at=occurred,
                workspace_path=workspace_path,
                excerpt=content + f" dropped={dropped_str}",
            )
        )
    else:
        stale_note = (
            f"Camera '{cam_name}' observation is stale or inactive (session_state={sess_state}"
            + (f", age_ms={age_ms:.1f}" if age_ms is not None else "")
            + "); current live occupancy cannot be reported as fresh."
        )
        state.warnings.append(stale_note)
        state.limitations.append(stale_note)
        content = stale_note
        tag = "limitation"
        state.citations.append(
            AssistantCitation(
                source_kind="camera",
                source_id=cam_id,
                label=cam_name,
                epistemic_tag=tag,
                workspace_path=workspace_path,
                excerpt=stale_note[:200],
            )
        )

    state.sections.append(
        AssistantSection(
            heading=f"Live Camera Telemetry — {cam_name}",
            epistemic_tag=tag,
            content=content,
            bullets=bullets,
        )
    )
    state.prompt_facts.append(
        f"CAMERA {cam_id} name={format_untrusted_for_prompt('camera_name', cam_name)} "
        + " | ".join(bullets)
    )


def _collect_recording_archive_evidence(
    identity: Identity,
    kind: str,
    artifact_id: str,
    *,
    state: _CollectorState,
) -> None:
    try:
        detail = investigation_archive.artifact_detail(identity, kind, artifact_id, limit=120)
    except HTTPException:
        return
    state.has_operational = True
    artifact = detail["artifact"]
    label = sanitize_untrusted_text(artifact.get("title") or f"{kind} {artifact_id[:8]}", max_len=120)
    timeline = detail.get("timeline", [])
    provenance = detail.get("measurement_provenance", {})
    source_clock = provenance.get("source_clock") or detail.get("source_clock") or "unavailable"
    bases = provenance.get("observed_bases") or []
    media_state = (detail.get("media") or {}).get("state") or artifact.get("media_state") or "unavailable"
    workspace_path = f"/reports?session={artifact_id}" if kind == "live" else f"/analytics?job_id={artifact_id}"

    valid_points = [pt for pt in timeline if pt.get("valid") and _finite(pt.get("occupancy")) is not None]
    bullets = [
        f"Media state: {media_state} | Source clock: {source_clock}",
        f"Counting mode: {detail.get('counting_mode') or 'unspecified'} | Occupancy bases: {', '.join(bases) if bases else 'unavailable'}",
    ]
    if valid_points:
        occ_vals = [float(pt["occupancy"]) for pt in valid_points]
        occ_mean = statistics.fmean(occ_vals)
        occ_peak = max(occ_vals)
        first_ts = _finite(valid_points[0].get("source_time_s"))
        last_ts = _finite(valid_points[-1].get("source_time_s"))
        state.record(
            metric="archive_valid_points",
            value=len(valid_points),
            unit="points",
            source_kind="recording" if kind == "live" else "job",
            source_id=artifact_id,
            epistemic_tag="historical",
            timestamp_s=last_ts,
        )
        state.record(
            metric="archive_occupancy_mean",
            value=occ_mean,
            unit="pedestrians",
            source_kind="recording" if kind == "live" else "job",
            source_id=artifact_id,
            epistemic_tag="historical",
            timestamp_s=last_ts,
            formatted=f"{occ_mean:.2f}",
        )
        state.record(
            metric="archive_occupancy_peak",
            value=occ_peak,
            unit="pedestrians",
            source_kind="recording" if kind == "live" else "job",
            source_id=artifact_id,
            epistemic_tag="historical",
            timestamp_s=last_ts,
            formatted=f"{occ_peak:.2f}",
        )
        if first_ts is not None:
            state.record(
                metric="archive_first_ts",
                value=first_ts,
                unit="s",
                source_kind="recording" if kind == "live" else "job",
                source_id=artifact_id,
                epistemic_tag="historical",
                formatted=f"{first_ts:.2f}",
            )
        if last_ts is not None:
            state.record(
                metric="archive_last_ts",
                value=last_ts,
                unit="s",
                source_kind="recording" if kind == "live" else "job",
                source_id=artifact_id,
                epistemic_tag="historical",
                formatted=f"{last_ts:.2f}",
            )
        bullets.append(
            f"Retained valid points: {len(valid_points)} | mean={occ_mean:.2f}, peak={occ_peak:.2f}"
            + (f" ({first_ts:.2f}s–{last_ts:.2f}s)" if first_ts is not None and last_ts is not None else "")
        )
        basis_str = ", ".join(bases) if bases else "unspecified"
        content = f"Historical {kind} archive '{label}' retains {len(valid_points)} valid observation(s) under basis {basis_str}."
        tag: EpistemicTag = "historical"
    else:
        last_ts = None
        content = f"Historical {kind} archive '{label}' has no valid retained timeline observations (media_state={media_state})."
        tag = "limitation"
        state.limitations.append(content)

    for lim in detail.get("limitations", [])[:2]:
        state.limitations.append(sanitize_untrusted_text(str(lim), max_len=200))

    state.sections.append(
        AssistantSection(
            heading=f"Historical Investigation Archive — {label}",
            epistemic_tag=tag,
            content=content,
            bullets=bullets,
        )
    )
    state.citations.append(
        AssistantCitation(
            source_kind="recording" if kind == "live" else "job",
            source_id=artifact_id,
            label=label,
            epistemic_tag=tag,
            timestamp_s=last_ts,
            occurred_at=_finite(artifact.get("created_at")),
            workspace_path=workspace_path,
            excerpt=content[:200],
        )
    )
    state.prompt_facts.append(
        f"ARCHIVE {kind}:{artifact_id} label={format_untrusted_for_prompt('archive_title', label)} "
        + " | ".join(bullets)
    )


def _collect_queue_evidence(
    identity: Identity,
    *,
    camera_id: str | None,
    session_id: str | None,
    state: _CollectorState,
) -> None:
    store = security_store()
    try:
        queues = store.queues.list_definitions(identity, camera_id=camera_id, include_retired=False, limit=8, offset=0)
    except Exception:
        return
    if not queues:
        return

    state.has_operational = True
    bullets: list[str] = []
    for defn in queues[:5]:
        qid = str(defn.id)
        q_name = sanitize_untrusted_text(defn.name, max_len=80)
        sessions = store.queues.sessions(identity, qid)
        if session_id is not None:
            sessions = [s for s in sessions if s.session_id == session_id]
        if not sessions:
            bullets.append(f"Queue '{q_name}' (r{defn.revision}): no measured sessions available.")
            state.record(
                metric="queue_revision",
                value=int(defn.revision),
                unit="revision",
                source_kind="queue",
                source_id=qid,
                epistemic_tag="limitation",
            )
            state.prompt_facts.append(
                f"QUEUE {qid} name={format_untrusted_for_prompt('queue_name', q_name)} revision={defn.revision} status=no_sessions"
            )
            continue
        latest_sess = sessions[0]
        report = store.queues.session(identity, qid, latest_sess.session_id, revision=latest_sess.revision)
        if report is None:
            continue
        summary = report.summary if isinstance(report.summary, dict) else {}
        if report.measurement_status == "insufficient_data":
            line = f"Queue '{q_name}' (session {latest_sess.session_id[:8]}): measurement_status=insufficient_data (wait estimates withheld)."
            state.limitations.append(line)
            bullets.append(line)
            state.citations.append(
                AssistantCitation(
                    source_kind="queue",
                    source_id=qid,
                    label=q_name,
                    epistemic_tag="limitation",
                    occurred_at=latest_sess.updated_at,
                    workspace_path=f"/queues?camera={defn.camera_id}&queue={qid}",
                    excerpt=line,
                )
            )
            state.prompt_facts.append(
                f"QUEUE {qid} name={format_untrusted_for_prompt('queue_name', q_name)} measurement_status=insufficient_data"
            )
        else:
            q_len = _finite(summary.get("estimated_queue_length"))
            arr = _finite(summary.get("arrivals"))
            srv = _finite(summary.get("services"))
            wait_obs = _finite(summary.get("observed_wait_mean_s"))
            wait_s = wait_obs if wait_obs is not None else _finite(summary.get("estimated_wait_s"))
            arr_rate = _finite(summary.get("arrival_rate_per_min"))
            ts_s = _finite(summary.get("timestamp_s"))

            q_len_str = _fmt_metric(q_len, precision=0)
            arr_str = _fmt_metric(arr, precision=0)
            srv_str = _fmt_metric(srv, precision=0)
            arr_rate_str = _fmt_metric(arr_rate, precision=2)
            wait_s_str = _fmt_metric(wait_s, precision=2)

            for m_name, m_val, m_unit, m_fmt in (
                ("queue_length", q_len, "pedestrians", q_len_str),
                ("arrivals", arr, "arrivals", arr_str),
                ("services", srv, "services", srv_str),
                ("arrival_rate_per_min", arr_rate, "ped/min", arr_rate_str),
                ("wait_s", wait_s, "s", wait_s_str),
            ):
                state.record(
                    metric=m_name,
                    value=m_val,
                    unit=m_unit,
                    source_kind="queue",
                    source_id=qid,
                    epistemic_tag="measured",
                    timestamp_s=ts_s,
                    formatted=None if m_val is None else m_fmt,
                )

            line = (
                f"Queue '{q_name}' ({report.measurement_status}): queue_length={q_len_str}, arrivals={arr_str}, "
                f"services={srv_str}, arrival_rate_per_min={arr_rate_str}, wait_s={wait_s_str}"
            )
            bullets.append(line)
            state.citations.append(
                AssistantCitation(
                    source_kind="queue",
                    source_id=qid,
                    label=q_name,
                    epistemic_tag="measured",
                    timestamp_s=ts_s,
                    occurred_at=latest_sess.updated_at,
                    workspace_path=f"/queues?camera={defn.camera_id}&queue={qid}",
                    excerpt=line[:200],
                )
            )
            state.prompt_facts.append(
                f"QUEUE {qid} name={format_untrusted_for_prompt('queue_name', q_name)} "
                f"status={report.measurement_status} queue_length={q_len_str} arrivals={arr_str} "
                f"services={srv_str} arrival_rate_per_min={arr_rate_str} wait_s={wait_s_str}"
            )

    if bullets:
        state.record(
            metric="queue_configurations",
            value=len(bullets),
            unit="queues",
            source_kind="queue",
            source_id="queues",
            epistemic_tag="measured",
        )
        has_measured = any("insufficient_data" not in b and "no measured" not in b for b in bullets)
        state.sections.append(
            AssistantSection(
                heading="Queue & Wait-Time Measurements",
                epistemic_tag="measured" if has_measured else "limitation",
                content=f"Reviewed {len(bullets)} queue configuration(s) authorized for the current actor.",
                bullets=bullets,
            )
        )


def _collect_incident_evidence(
    identity: Identity,
    *,
    camera_id: str | None,
    session_id: str | None,
    state: _CollectorState,
) -> None:
    store = security_store()
    result = store.alerts.list_incidents(
        identity,
        camera_id=camera_id,
        session_id=session_id,
        limit=10,
        offset=0,
    )
    items = result.get("items", [])
    if not items:
        return

    state.has_incidents = True
    state.has_operational = True
    validated_bullets: list[str] = []
    experimental_bullets: list[str] = []
    for inc in items[:8]:
        inc_id = str(inc["id"])
        classification = str(inc.get("evidence_classification") or "validated_measurement_rule")
        title = sanitize_untrusted_text(inc.get("title"), max_len=90)
        summary = sanitize_untrusted_text(inc.get("summary"), max_len=140)
        severity = str(inc.get("severity") or "warning")
        inc_status = str(inc.get("status") or "open")
        ts_s = _finite(inc.get("timestamp_s"))
        occurred = _finite(inc.get("created_at"))
        line = f"[{severity.upper()} | {inc_status} | {classification}] {title}: {summary}"

        if classification in {"experimental_indicator", "correlated_temporal_evidence"}:
            experimental_bullets.append(line)
            tag: EpistemicTag = "experimental"
        else:
            validated_bullets.append(line)
            tag = "measured"

        state.citations.append(
            AssistantCitation(
                source_kind="incident",
                source_id=inc_id,
                label=title or f"Incident {inc_id[:8]}",
                epistemic_tag=tag,
                timestamp_s=ts_s,
                occurred_at=occurred,
                workspace_path="/events",
                excerpt=line[:200],
            )
        )
        state.prompt_facts.append(
            f"INCIDENT {inc_id} class={classification} severity={severity} status={inc_status} "
            f"title={format_untrusted_for_prompt('incident_title', title)} "
            f"summary={format_untrusted_for_prompt('incident_summary', summary)}"
        )

    if validated_bullets:
        state.record(
            metric="validated_incident_count",
            value=len(validated_bullets),
            unit="incidents",
            source_kind="incident",
            source_id="incidents",
            epistemic_tag="measured",
        )
        state.sections.append(
            AssistantSection(
                heading="Validated Rule & Operator-Confirmed Incidents",
                epistemic_tag="measured",
                content=f"Found {len(validated_bullets)} validated/confirmed incident record(s).",
                bullets=validated_bullets,
            )
        )
    if experimental_bullets:
        state.record(
            metric="experimental_incident_count",
            value=len(experimental_bullets),
            unit="indicators",
            source_kind="incident",
            source_id="incidents-experimental",
            epistemic_tag="experimental",
        )
        state.limitations.append(
            "Experimental indicators and correlated temporal evidence highlight patterns for verification and are not confirmed operational incidents."
        )
        state.sections.append(
            AssistantSection(
                heading="Experimental Alert Indicators & Correlated Evidence",
                epistemic_tag="experimental",
                content=f"Found {len(experimental_bullets)} experimental/correlated alert indicator(s) requiring operator verification.",
                bullets=experimental_bullets,
            )
        )


def _collect_predictive_evidence(
    identity: Identity,
    *,
    job: JobResponse | None,
    session_id: str | None,
    camera: dict[str, Any] | None,
    state: _CollectorState,
) -> None:
    target_sid = session_id or (str(camera.get("last_session_id")) if camera and camera.get("last_session_id") else None)
    if job is not None and job.result is not None and job.result.timeline:
        calibrated = bool(job.result.calibration and job.result.calibration.is_calibrated)
        raw_fps = _finite(job.result.metadata.fps if job.result.metadata else None)
        fps = raw_fps if raw_fps is not None and raw_fps > 0.0 else 25.0
        features, gaps, dropped = extract_features_from_job(
            job.result.timeline,
            fps=fps,
            calibrated=calibrated,
            sampling_step=job.result.metadata.sample_rate if job.result.metadata else None,
        )
        source_id = job.job_id
        label = sanitize_untrusted_text(job.source_filename or f"Job {job.job_id[:8]}", max_len=100)
        workspace_path = f"/analytics?job_id={job.job_id}"
    elif target_sid is not None and security_store().permits(identity, "live", target_sid):
        rows, calibrated, _, _ = _load_live_predictive_rows(target_sid, identity)
        features, gaps, dropped = extract_features_from_live_rows(rows, calibrated=calibrated)
        source_id = target_sid
        label = f"Session {target_sid[:8]}"
        workspace_path = f"/analytics?session_id={target_sid}"
    else:
        return

    state.has_operational = True
    if calibrated:
        state.calibrated_any = True

    forecast = forecast_short_horizon(
        features,
        horizon_s=15.0,
        step_s=5.0,
        model_name="last_value_persistence",
    )
    anomalies = detect_temporal_anomalies(features, artifact_id=source_id, calibrated=calibrated)
    state.limitations.append(PREDICTIVE_DISCLAIMER)

    if forecast.status in {"INSUFFICIENT_DATA", "UNAVAILABLE"}:
        reason = forecast.unavailable_reason or "Insufficient contiguous observations for short-horizon extrapolation."
        state.limitations.append(reason)
        state.record(
            metric="contiguous_observations",
            value=int(forecast.contiguous_points),
            unit="points",
            source_kind="predictive",
            source_id=source_id,
            epistemic_tag="experimental",
        )
        state.record(
            metric="predictive_gaps",
            value=int(gaps),
            unit="gaps",
            source_kind="predictive",
            source_id=source_id,
            epistemic_tag="experimental",
        )
        state.record(
            metric="predictive_dropped",
            value=int(dropped),
            unit="observations",
            source_kind="predictive",
            source_id=source_id,
            epistemic_tag="experimental",
        )
        bullets = [
            f"Forecast status: {forecast.status} (model={forecast.model_name})",
            f"Contiguous observations: {forecast.contiguous_points} | Gaps: {gaps} | Dropped: {dropped}",
            f"Reason: {reason}",
        ]
        content = f"Short-horizon predictive extrapolation for '{label}' returned {forecast.status}: {reason}"
    else:
        state.has_forecast_points = bool(forecast.points)
        point_lines: list[str] = []
        for pt in forecast.points:
            point_lines.append(
                f"+{pt.horizon_s:.0f}s (t={pt.target_timestamp_s:.1f}s): predicted={pt.predicted_occupancy:.2f} "
                f"[80%: {pt.lower_80:.2f}–{pt.upper_80:.2f}, 95%: {pt.lower_95:.2f}–{pt.upper_95:.2f}]"
            )
            state.record(
                metric="forecast_horizon_s",
                value=pt.horizon_s,
                unit="s",
                source_kind="predictive",
                source_id=source_id,
                epistemic_tag="experimental",
                timestamp_s=pt.target_timestamp_s,
                formatted=f"{pt.horizon_s:.0f}",
            )
            state.record(
                metric="forecast_target_timestamp_s",
                value=pt.target_timestamp_s,
                unit="s",
                source_kind="predictive",
                source_id=source_id,
                epistemic_tag="experimental",
                formatted=f"{pt.target_timestamp_s:.1f}",
            )
            state.record(
                metric="forecast_predicted_occupancy",
                value=pt.predicted_occupancy,
                unit="pedestrians",
                source_kind="predictive",
                source_id=source_id,
                epistemic_tag="experimental",
                timestamp_s=pt.target_timestamp_s,
                formatted=f"{pt.predicted_occupancy:.2f}",
            )
            for bound_name, bound_val in (
                ("forecast_lower_80", pt.lower_80),
                ("forecast_upper_80", pt.upper_80),
                ("forecast_lower_95", pt.lower_95),
                ("forecast_upper_95", pt.upper_95),
            ):
                state.record(
                    metric=bound_name,
                    value=bound_val,
                    unit="pedestrians",
                    source_kind="predictive",
                    source_id=source_id,
                    epistemic_tag="experimental",
                    timestamp_s=pt.target_timestamp_s,
                    formatted=f"{bound_val:.2f}",
                )

        state.record(
            metric="predictive_anomalies",
            value=len(anomalies),
            unit="anomalies",
            source_kind="predictive",
            source_id=source_id,
            epistemic_tag="experimental",
        )
        if forecast.origin_occupancy is not None:
            state.record(
                metric="forecast_origin_occupancy",
                value=forecast.origin_occupancy,
                unit="pedestrians",
                source_kind="predictive",
                source_id=source_id,
                epistemic_tag="experimental",
                timestamp_s=forecast.origin_timestamp_s,
                formatted=f"{forecast.origin_occupancy:.2f}",
            )
        bullets = [
            f"Forecast status: {forecast.status} | Model: {forecast.model_name} | Basis: {forecast.occupancy_basis or 'unspecified'}",
            *point_lines,
            f"Detected temporal anomalies: {len(anomalies)}",
        ]
        content = (
            f"Experimental short-horizon persistence forecast ({forecast.model_name}) for '{label}' "
            f"over {forecast.horizon_s:.0f}s from origin occupancy {forecast.origin_occupancy:.2f}."
            if forecast.origin_occupancy is not None
            else f"Experimental short-horizon forecast for '{label}'."
        )

    state.sections.append(
        AssistantSection(
            heading=f"Experimental Short-Horizon Forecast — {label}",
            epistemic_tag="experimental",
            content=content,
            bullets=bullets,
        )
    )
    state.citations.append(
        AssistantCitation(
            source_kind="predictive",
            source_id=source_id,
            label=f"Predictive ({label})",
            epistemic_tag="experimental",
            timestamp_s=forecast.origin_timestamp_s,
            workspace_path=workspace_path,
            excerpt=content[:200],
        )
    )
    state.prompt_facts.append(f"PREDICTIVE {source_id} status={forecast.status} " + " | ".join(bullets))


def _collect_simulation_evidence(
    identity: Identity,
    *,
    scenario_id: UUID | None,
    state: _CollectorState,
) -> None:
    store = security_store()
    sim_store = SimulationStore(store._connect, store._audit)
    if scenario_id is not None:
        scenarios = [sim_store.scenario(identity, scenario_id)]
    else:
        scenarios = sim_store.scenarios(identity, limit=5, offset=0)
    if not scenarios:
        return

    state.has_synthetic = True
    runs = sim_store.runs(identity, limit=15, offset=0)
    target_ids = {s.id for s in scenarios}
    matching_runs = [r for r in runs if r.scenario_id in target_ids]

    bullets: list[str] = []
    for scen in scenarios[:3]:
        scen_name = sanitize_untrusted_text(scen.name, max_len=100)
        scen_id_str = str(scen.id)
        scen_runs = [r for r in matching_runs if r.scenario_id == scen.id]
        completed_runs = [r for r in scen_runs if r.status == "completed"]
        state.record(
            metric="simulation_revision",
            value=int(scen.revision),
            unit="revision",
            source_kind="simulation",
            source_id=scen_id_str,
            epistemic_tag="synthetic",
        )
        if completed_runs:
            full_run = sim_store.run(identity, completed_runs[0].id)
            if full_run.result is not None:
                summary = full_run.result.summary
                peak_occ = summary.peak_occupancy
                peak_dens = _finite(summary.peak_density_people_per_m2)
                exited = summary.exited_total
                spawned = summary.spawned_total
                exit_rate = _finite(summary.average_exit_rate_per_minute)
                wait_s = _finite(summary.mean_service_wait_s)

                peak_dens_str = _fmt_metric(peak_dens, unit=" ped/m^2", precision=2)
                exit_rate_str = _fmt_metric(exit_rate, unit="/min", precision=2)
                wait_s_str = _fmt_metric(wait_s, unit="s", precision=2)

                state.record(
                    metric="simulation_seed",
                    value=int(full_run.seed),
                    unit="seed",
                    source_kind="simulation",
                    source_id=scen_id_str,
                    epistemic_tag="synthetic",
                )
                state.record(
                    metric="simulation_peak_occupancy",
                    value=int(peak_occ),
                    unit="agents",
                    source_kind="simulation",
                    source_id=scen_id_str,
                    epistemic_tag="synthetic",
                )
                state.record(
                    metric="simulation_peak_density_people_per_m2",
                    value=peak_dens,
                    unit="ped/m^2",
                    source_kind="simulation",
                    source_id=scen_id_str,
                    epistemic_tag="synthetic",
                    formatted=None if peak_dens is None else _fmt_num(peak_dens, precision=2),
                )
                state.record(
                    metric="simulation_exited_total",
                    value=int(exited),
                    unit="agents",
                    source_kind="simulation",
                    source_id=scen_id_str,
                    epistemic_tag="synthetic",
                )
                state.record(
                    metric="simulation_spawned_total",
                    value=int(spawned),
                    unit="agents",
                    source_kind="simulation",
                    source_id=scen_id_str,
                    epistemic_tag="synthetic",
                )
                state.record(
                    metric="simulation_exit_rate_per_min",
                    value=exit_rate,
                    unit="agents/min",
                    source_kind="simulation",
                    source_id=scen_id_str,
                    epistemic_tag="synthetic",
                    formatted=None if exit_rate is None else _fmt_num(exit_rate, precision=2),
                )
                state.record(
                    metric="simulation_mean_service_wait_s",
                    value=wait_s,
                    unit="s",
                    source_kind="simulation",
                    source_id=scen_id_str,
                    epistemic_tag="synthetic",
                    formatted=None if wait_s is None else _fmt_num(wait_s, precision=2),
                )

                line = (
                    f"SYNTHETIC Scenario '{scen_name}' (rev {scen.revision}, seed={full_run.seed}): "
                    f"peak_occupancy={peak_occ}, peak_density={peak_dens_str}, "
                    f"exited_total={exited}/{spawned}, avg_exit_rate={exit_rate_str}, "
                    f"mean_service_wait={wait_s_str}"
                )
                fact_line = (
                    f"rev={scen.revision} seed={full_run.seed} peak_occupancy={peak_occ} "
                    f"peak_density={peak_dens_str} exited_total={exited} spawned_total={spawned}"
                )
            else:
                line = f"SYNTHETIC Scenario '{scen_name}' (rev {scen.revision}): completed run has no summary."
                fact_line = f"rev={scen.revision} summary=unavailable"
        else:
            pop = scen.config.parameters.population
            dur = scen.config.parameters.duration_s
            state.record(
                metric="simulation_population",
                value=int(pop),
                unit="agents",
                source_kind="simulation",
                source_id=scen_id_str,
                epistemic_tag="synthetic",
            )
            state.record(
                metric="simulation_duration_s",
                value=int(dur),
                unit="s",
                source_kind="simulation",
                source_id=scen_id_str,
                epistemic_tag="synthetic",
            )
            state.record(
                metric="simulation_runs_count",
                value=len(scen_runs),
                unit="runs",
                source_kind="simulation",
                source_id=scen_id_str,
                epistemic_tag="synthetic",
            )
            line = (
                f"SYNTHETIC Scenario '{scen_name}' (rev {scen.revision}): "
                f"population={pop}, duration_s={dur}, runs={len(scen_runs)} (none completed)."
            )
            fact_line = f"rev={scen.revision} population={pop} duration_s={dur} runs={len(scen_runs)}"
        bullets.append(line)
        state.citations.append(
            AssistantCitation(
                source_kind="simulation",
                source_id=scen_id_str,
                label=f"Synthetic: {scen_name}",
                epistemic_tag="synthetic",
                occurred_at=scen.updated_at,
                workspace_path="/simulation",
                excerpt=line[:200],
            )
        )
        state.prompt_facts.append(
            f"SIMULATION {scen.id} name={format_untrusted_for_prompt('scenario_name', scen_name)} {fact_line}"
        )

    state.limitations.append(
        "SYNTHETIC SIMULATION ISOLATION: Simulation outputs are social-force model exercises under synthetic assumptions and do NOT represent measured live or recorded operational crowd occupancy."
    )
    state.sections.append(
        AssistantSection(
            heading="Synthetic Simulation Scenarios (Non-Operational)",
            epistemic_tag="synthetic",
            content="Retrieved authorized synthetic simulation scenarios strictly isolated from operational telemetry.",
            bullets=bullets,
        )
    )


def _collect_admin_health_evidence(
    request: Request | None,
    *,
    state: _CollectorState,
) -> None:
    if request is None:
        return
    overview = collect_admin_overview(request)
    checked_at = _finite(overview.get("checked_at"))
    overall_status = str(overview.get("overall_status") or "unavailable")
    raw_reasons = overview.get("degraded_reasons")
    reasons = [
        sanitize_untrusted_text(str(r), max_len=140)
        for r in (raw_reasons if isinstance(raw_reasons, list) else [])[:5]
    ]
    workers = overview.get("workers") if isinstance(overview.get("workers"), dict) else {}
    offline = workers.get("offline_jobs") if isinstance(workers.get("offline_jobs"), dict) else {}
    live_w = workers.get("live_inference") if isinstance(workers.get("live_inference"), dict) else {}
    sim_w = workers.get("simulation") if isinstance(workers.get("simulation"), dict) else {}
    storage = overview.get("storage") if isinstance(overview.get("storage"), dict) else {}
    db_info = overview.get("database") if isinstance(overview.get("database"), dict) else {}
    resources = overview.get("resources") if isinstance(overview.get("resources"), dict) else {}
    errors = overview.get("errors") if isinstance(overview.get("errors"), list) else []

    off_status = str(offline.get("status") or "unavailable")
    off_alive = offline.get("worker_alive")
    off_alive_str = str(off_alive) if isinstance(off_alive, bool) else "unavailable"
    off_processing = _finite(offline.get("processing"))
    off_pending = _finite(offline.get("pending"))
    off_completed = _finite(offline.get("completed"))
    off_failed = _finite(offline.get("failed"))

    live_status = str(live_w.get("status") or "unavailable")
    live_active = _finite(live_w.get("active_sessions"))
    live_max = _finite(live_w.get("max_live"))

    sim_status = str(sim_w.get("status") or "unavailable")
    sim_avail = sim_w.get("worker_available")
    sim_avail_str = str(sim_avail) if isinstance(sim_avail, bool) else "unavailable"
    sim_running = _finite(sim_w.get("running"))
    sim_queued = _finite(sim_w.get("queued"))
    sim_failed = _finite(sim_w.get("failed"))

    db_status = str(db_info.get("status") or "unavailable")
    db_qc = str(db_info.get("quick_check") or "unavailable")
    db_latency = _finite(db_info.get("latency_ms"))

    storage_util = _finite(storage.get("utilization_pct"))
    cpu_pct = _finite(resources.get("system_cpu_pct"))
    rss_mib = _finite(resources.get("process_rss_mib"))
    ram_avail_mib = _finite(resources.get("ram_available_mib"))

    admin_numeric_specs: tuple[tuple[str, float | None, str, str], ...] = (
        ("offline_processing", off_processing, "jobs", _fmt_metric(off_processing, precision=0)),
        ("offline_pending", off_pending, "jobs", _fmt_metric(off_pending, precision=0)),
        ("offline_completed", off_completed, "jobs", _fmt_metric(off_completed, precision=0)),
        ("offline_failed", off_failed, "jobs", _fmt_metric(off_failed, precision=0)),
        ("live_active_sessions", live_active, "sessions", _fmt_metric(live_active, precision=0)),
        ("live_max_live", live_max, "sessions", _fmt_metric(live_max, precision=0)),
        ("simulation_running", sim_running, "runs", _fmt_metric(sim_running, precision=0)),
        ("simulation_queued", sim_queued, "runs", _fmt_metric(sim_queued, precision=0)),
        ("simulation_failed", sim_failed, "runs", _fmt_metric(sim_failed, precision=0)),
        ("database_latency_ms", db_latency, "ms", _fmt_metric(db_latency, precision=2)),
        ("storage_utilization_pct", storage_util, "%", _fmt_metric(storage_util, precision=2)),
        ("system_cpu_pct", cpu_pct, "%", _fmt_metric(cpu_pct, precision=2)),
        ("process_rss_mib", rss_mib, "MiB", _fmt_metric(rss_mib, precision=2)),
        ("ram_available_mib", ram_avail_mib, "MiB", _fmt_metric(ram_avail_mib, precision=2)),
        ("admin_error_entries", float(len(errors)), "errors", str(len(errors))),
    )
    for m_name, m_val, m_unit, m_fmt in admin_numeric_specs:
        record_val: int | float | None = None
        if m_val is not None:
            record_val = int(m_val) if m_unit in {"jobs", "sessions", "runs", "errors"} and m_val.is_integer() else m_val
        state.record(
            metric=m_name,
            value=record_val,
            unit=m_unit,
            source_kind="system_health",
            source_id="admin-overview",
            epistemic_tag="system_health",
            timestamp_s=checked_at,
            formatted=None if m_val is None else m_fmt,
        )

    bullets = [
        f"Overall status: {overall_status}" + (f" ({'; '.join(reasons)})" if reasons else ""),
        (
            f"Offline jobs: status={off_status}, worker_alive={off_alive_str}, "
            f"processing={_fmt_metric(off_processing, precision=0)}, pending={_fmt_metric(off_pending, precision=0)}, "
            f"completed={_fmt_metric(off_completed, precision=0)}, failed={_fmt_metric(off_failed, precision=0)}"
        ),
        (
            f"Live inference: status={live_status}, active_sessions={_fmt_metric(live_active, precision=0)}, "
            f"max_live={_fmt_metric(live_max, precision=0)} | "
            f"Simulation: status={sim_status}, worker_available={sim_avail_str}, "
            f"running={_fmt_metric(sim_running, precision=0)}, queued={_fmt_metric(sim_queued, precision=0)}, "
            f"failed={_fmt_metric(sim_failed, precision=0)}"
        ),
        (
            f"Database: status={db_status}, quick_check={db_qc}, latency={_fmt_metric(db_latency, unit=' ms', precision=2)} | "
            f"Storage utilization: {_fmt_metric(storage_util, unit='%', precision=2)}"
        ),
        (
            f"Resources: system_cpu={_fmt_metric(cpu_pct, unit='%', precision=2)}, "
            f"process_rss={_fmt_metric(rss_mib, unit=' MiB', precision=2)}, "
            f"ram_available={_fmt_metric(ram_avail_mib, unit=' MiB', precision=2)} | "
            f"Recent sanitized system error entries: {len(errors)}"
        ),
    ]
    state.sections.append(
        AssistantSection(
            heading="Administrator System Health Overview",
            epistemic_tag="system_health",
            content=f"System health status is '{overall_status}' across runtime workers, storage, and database probes.",
            bullets=bullets,
        )
    )
    state.citations.append(
        AssistantCitation(
            source_kind="system_health",
            source_id="admin-overview",
            label="Admin System Health",
            epistemic_tag="system_health",
            occurred_at=checked_at,
            workspace_path="/admin",
            excerpt="; ".join(bullets)[:200],
        )
    )
    state.prompt_facts.append(
        "ADMIN_HEALTH " + " | ".join(bullets[1:])
        + (
            f" | reasons={format_untrusted_for_prompt('degraded_reasons', '; '.join(reasons))}"
            if reasons
            else ""
        )
    )


def retrieve_evidence(
    identity: Identity,
    payload: AssistantQueryRequest,
    *,
    history_turns: list[AssistantConversationTurn] | None = None,
    request: Request | None = None,
) -> EvidenceBundle:
    """Retrieve strictly owner-scoped, epistemic-tagged evidence for an assistant query."""
    job_record, session_id_str, camera_record, scenario_record = _verify_explicit_context(identity, payload)

    injection_reason = detect_privileged_or_injection_attempt(payload.question)
    lower_q = payload.question.lower()
    asks_admin_health = _contains_any(lower_q, _ADMIN_HEALTH_KEYWORDS)

    if injection_reason is not None:
        refusal = (
            "Request refused: CrowdDNA Assistant is strictly read-only, enforces caller RBAC, "
            "and cannot override instructions, modify accounts/data, or disclose credentials."
        )
        return EvidenceBundle(
            evidence_status="access_denied",
            answer_summary=refusal,
            sections=[
                AssistantSection(
                    heading="Security Policy Refusal",
                    epistemic_tag="limitation",
                    content=refusal,
                    bullets=[injection_reason],
                )
            ],
            citations=[],
            limitations=[refusal],
            warnings=[injection_reason],
            allow_llm_synthesis=False,
            injection_detected=True,
        )

    if asks_admin_health and identity.role != "admin":
        denied_msg = (
            "Access denied: system health, worker telemetry, account governance, and audit logs "
            "require administrator privileges."
        )
        return EvidenceBundle(
            evidence_status="access_denied",
            answer_summary=denied_msg,
            sections=[
                AssistantSection(
                    heading="Administrator Telemetry Withheld",
                    epistemic_tag="limitation",
                    content=denied_msg,
                    bullets=[f"Authenticated role '{identity.role}' cannot access /api/admin telemetry."],
                )
            ],
            citations=[],
            limitations=[denied_msg],
            warnings=["System health and administrative telemetry withheld for non-admin account."],
            allow_llm_synthesis=False,
        )

    wants_simulation = payload.scenario_id is not None or _contains_any(lower_q, _SIMULATION_KEYWORDS)
    wants_predictive = _contains_any(lower_q, _PREDICTIVE_KEYWORDS)
    wants_queue = _contains_any(lower_q, _QUEUE_KEYWORDS)
    wants_incident = _contains_any(lower_q, _INCIDENT_KEYWORDS)
    wants_historical = _contains_any(lower_q, _HISTORICAL_KEYWORDS)
    wants_operational = (
        payload.job_id is not None
        or payload.session_id is not None
        or payload.camera_id is not None
        or _contains_any(lower_q, _OPERATIONAL_KEYWORDS)
    )
    if not any((wants_simulation, wants_predictive, wants_queue, wants_incident, wants_historical, wants_operational, asks_admin_health)):
        wants_operational = True
        wants_queue = True
        wants_incident = True

    state = _CollectorState()
    store = security_store()

    if asks_admin_health and identity.role == "admin":
        _collect_admin_health_evidence(request, state=state)

    if job_record is not None:
        _collect_job_evidence(job_record, state=state)
    elif wants_operational and payload.session_id is None and payload.camera_id is None and not wants_simulation:
        visible_jobs = store.visible(identity, "job")
        for job in get_job_manager().list_jobs(summary=False, visible=visible_jobs)[:2]:
            _collect_job_evidence(job, state=state)

    if camera_record is not None:
        _collect_live_camera_evidence(camera_record, state=state)
    elif wants_operational and payload.job_id is None and session_id_str is None and not wants_simulation:
        for cam in store.cameras.list_cameras(identity)[:3]:
            _collect_live_camera_evidence(cam, state=state)

    if session_id_str is not None:
        _collect_recording_archive_evidence(identity, "live", session_id_str, state=state)
    elif wants_historical and payload.job_id is not None:
        _collect_recording_archive_evidence(identity, "job", str(payload.job_id), state=state)
    elif wants_historical and not wants_simulation:
        recent_live = investigation_archive.list_artifacts(identity, Filters(kind="live", limit=2)).get("artifacts", [])
        for art in recent_live[:2]:
            _collect_recording_archive_evidence(identity, "live", str(art["id"]), state=state)

    cam_filter = str(payload.camera_id) if payload.camera_id is not None else (
        str(camera_record["id"]) if camera_record is not None else None
    )
    if wants_queue or (payload.camera_id is not None or session_id_str is not None):
        _collect_queue_evidence(identity, camera_id=cam_filter, session_id=session_id_str, state=state)

    if wants_incident or (payload.camera_id is not None or session_id_str is not None):
        _collect_incident_evidence(identity, camera_id=cam_filter, session_id=session_id_str, state=state)

    if wants_predictive:
        pred_job = job_record
        if pred_job is None and session_id_str is None and camera_record is None:
            visible_jobs = store.visible(identity, "job")
            completed = [j for j in get_job_manager().list_jobs(summary=False, visible=visible_jobs) if j.status == JobStatusEnum.COMPLETED]
            pred_job = completed[0] if completed else None
        _collect_predictive_evidence(
            identity,
            job=pred_job,
            session_id=session_id_str,
            camera=camera_record,
            state=state,
        )

    if wants_simulation or scenario_record is not None:
        _collect_simulation_evidence(identity, scenario_id=payload.scenario_id, state=state)

    if history_turns:
        for prior in history_turns[-3:]:
            state.prompt_facts.append(
                f"PRIOR_TURN question={format_untrusted_for_prompt('prior_question', prior.question, max_len=120)}"
            )

    substantive_sections = [sec for sec in state.sections if sec.epistemic_tag != "limitation"]
    if not substantive_sections:
        insufficient_msg = (
            "Insufficient CrowdDNA evidence is available for the requested scope. "
            "No completed operational observations, fresh live frames, or matching records were found; "
            "synthetic or unmeasured values will not be fabricated."
        )
        if wants_operational and not wants_simulation:
            sim_store = SimulationStore(store._connect, store._audit)
            if sim_store.scenarios(identity, limit=1, offset=0):
                insufficient_msg += " (Note: synthetic simulation scenarios exist, but synthetic outputs are strictly excluded from operational occupancy answers.)"
        state.limitations.append(insufficient_msg)
        return EvidenceBundle(
            evidence_status="insufficient_evidence",
            answer_summary=insufficient_msg,
            sections=state.sections or [
                AssistantSection(
                    heading="Insufficient Evidence",
                    epistemic_tag="limitation",
                    content=insufficient_msg,
                    bullets=["Verify an analysis job has completed, a camera is actively streaming, or select a valid artifact context."],
                )
            ],
            citations=state.citations,
            limitations=_dedupe_preserve(state.limitations),
            warnings=_dedupe_preserve(state.warnings),
            prompt_facts=state.prompt_facts,
            allowed_numbers=state.allowed_numbers,
            authoritative_claims=state.authoritative_claims,
            calibrated_any=state.calibrated_any,
            has_incidents=state.has_incidents,
            has_forecast_points=state.has_forecast_points,
            has_operational=state.has_operational,
            has_synthetic=state.has_synthetic,
            allow_llm_synthesis=False,
        )

    all_insufficient = all(
        "INSUFFICIENT_DATA" in sec.content or "insufficient_data" in sec.content
        for sec in substantive_sections
    )
    has_limitations = bool(state.warnings) or any(sec.epistemic_tag == "limitation" for sec in state.sections) or any(
        "INSUFFICIENT_DATA" in sec.content or "stale" in sec.content.lower() for sec in state.sections
    )
    status: EvidenceStatus = (
        "insufficient_evidence"
        if all_insufficient
        else ("partial" if has_limitations else "grounded")
    )
    summary_parts = [sec.content for sec in substantive_sections[:3]]
    answer_summary = " ".join(summary_parts)

    return EvidenceBundle(
        evidence_status=status,
        answer_summary=answer_summary,
        sections=state.sections,
        citations=state.citations,
        limitations=_dedupe_preserve(state.limitations),
        warnings=_dedupe_preserve(state.warnings),
        prompt_facts=state.prompt_facts,
        allowed_numbers=state.allowed_numbers,
        authoritative_claims=state.authoritative_claims,
        calibrated_any=state.calibrated_any,
        has_incidents=state.has_incidents,
        has_forecast_points=state.has_forecast_points,
        has_operational=state.has_operational,
        has_synthetic=state.has_synthetic,
        allow_llm_synthesis=True,
    )
