"""Authoritative spatial passage intelligence, trip classification, and CSV exports."""

from __future__ import annotations

import csv
import io
import json
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from crowdflow_dna.api.operational_measurement import (
    OperationalEvaluator,
    Point,
    _continuous_elapsed,
    _zone_side,
    footpoints,
)
from crowdflow_dna.api.operational_models import Incident, PassageGateChange, Shape, _cross
from crowdflow_dna.api.operational_store import OperationalConflict
from crowdflow_dna.api.schemas.inference import InferenceResultDTO
from crowdflow_dna.api.spatial_archive import (
    MAX_BYTES,
    ArchiveUnavailable,
    MediaIndex,
    recording_frames,
    upload_frames,
)

MAX_JSON_TRACKS = 2000
MAX_JSON_SERIES = 1200
MAX_TRACK_IDENTITY_CACHE = 4096
MAX_TRACK_EVENT_HISTORY = 256
_PASSAGE_RUN_NS = uuid5(UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8"), "crowddna:m98d:passage")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True)
class PassageObservation:
    """One analyzed frame observation anchored to explicit epoch and clock metadata."""

    ordinal: int
    epoch: int
    seconds: float
    media_us: int | None
    step: int
    max_gap: float
    points: Mapping[int, Point]
    valid: bool = True
    geometry_revision: int | None = None
    gate_revision: int | None = None


@dataclass(frozen=True)
class _GateHit:
    """One timestamped gate crossing or zone entry with optional spatial disambiguation."""

    role: str
    shape_id: UUID
    shape_name: str
    shape_kind: str
    time_s: float
    ordinal: int
    line_direction: str | None
    segment_pos: float | None
    hit_point: Point
    move_vec: Point | None


@dataclass
class _TrackSegment:
    """Mutable builder for one contiguous same-epoch track observation segment."""

    track_id: int
    epoch: int
    segment_index: int
    first_time_s: float
    last_time_s: float
    first_media_us: int | None
    last_media_us: int | None
    peak_media_us: int | None
    observed_samples: int = 1
    gap_interrupted: bool = False
    ambiguous_ordering: bool = False
    events_truncated: bool = False
    last_point: Point | None = None
    entry_time_s: float | None = None
    midpoint_time_s: float | None = None
    exit_time_s: float | None = None
    zones_visited: list[str] = field(default_factory=list)
    zone_ids_visited: set[str] = field(default_factory=set)
    gates_crossed: list[str] = field(default_factory=list)
    gate_roles: list[str] = field(default_factory=list)
    gate_hits: list[_GateHit] = field(default_factory=list)
    line_directions: list[str] = field(default_factory=list)


def _safe_csv_cell(value: Any) -> str:
    """Prevent spreadsheet formula execution on exported string cells."""
    if value is None:
        return ""
    text = str(value)
    if text.startswith(_FORMULA_PREFIXES):
        return "'" + text
    return text


def _resolve_roles(
    shapes: Sequence[Shape],
    gates: PassageGateChange | Mapping[str, Any] | None,
) -> tuple[dict[str, set[UUID]], dict[UUID, str], str]:
    """Resolve effective role mappings and report whether gates are user-configured."""
    by_id = {shape.id: shape for shape in shapes}
    if gates is not None:
        raw_entry = gates.entry_ids if isinstance(gates, PassageGateChange) else gates.get("entry_ids", [])
        raw_mid = gates.midpoint_ids if isinstance(gates, PassageGateChange) else gates.get("midpoint_ids", [])
        raw_exit = gates.exit_ids if isinstance(gates, PassageGateChange) else gates.get("exit_ids", [])
        role_sets = {
            "entry": {UUID(str(item)) for item in raw_entry if UUID(str(item)) in by_id},
            "midpoint": {UUID(str(item)) for item in raw_mid if UUID(str(item)) in by_id},
            "exit": {UUID(str(item)) for item in raw_exit if UUID(str(item)) in by_id},
        }
        has_any = any(role_sets.values())
        if has_any:
            shape_role = {sid: role for role, ids in role_sets.items() for sid in ids}
            return role_sets, shape_role, "configured"

    line_ids = {shape.id for shape in shapes if shape.kind == "line"}
    if line_ids:
        role_sets = {"entry": set(), "midpoint": line_ids, "exit": set()}
        shape_role = {sid: "midpoint" for sid in line_ids}
        return role_sets, shape_role, "implicit_lines"

    return {"entry": set(), "midpoint": set(), "exit": set()}, {}, "no_gates"


def _segment_direction(directions: Sequence[str]) -> str:
    """Classify overall observed line-crossing direction without guessing unobserved motion."""
    has_fwd = "A → B" in directions
    has_rev = "B → A" in directions
    if has_fwd and has_rev:
        return "mixed"
    if has_fwd:
        return "A → B"
    if has_rev:
        return "B → A"
    return "none"


def _line_crossing_fraction(
    a: Point, b: Point, prev_point: Point, curr_point: Point,
) -> float | None:
    """Return segment intersection fraction s in [0, 1] along prev->curr when strictly established."""
    d0 = _cross(a, b, prev_point)
    d1 = _cross(a, b, curr_point)
    if not ((d0 > 0.0 and d1 < 0.0) or (d0 < 0.0 and d1 > 0.0)):
        return None
    denom = d0 - d1
    if denom == 0.0:
        return None
    s = d0 / denom
    if not (0.0 <= s <= 1.0):
        return None
    x = prev_point[0] + s * (curr_point[0] - prev_point[0])
    y = prev_point[1] + s * (curr_point[1] - prev_point[1])
    if (
        min(a[0], b[0]) - 1e-12 <= x <= max(a[0], b[0]) + 1e-12
        and min(a[1], b[1]) - 1e-12 <= y <= max(a[1], b[1]) + 1e-12
    ):
        return s
    return None


def _has_supported_direction(seg: _TrackSegment) -> bool:
    """Verify crossed line directions agree coherently with observed gate-to-gate progression."""
    if _segment_direction(seg.line_directions) == "mixed":
        return False
    line_hits = [hit for hit in seg.gate_hits if hit.line_direction is not None]
    if len(line_hits) >= 2:
        first_hit, last_hit = line_hits[0], line_hits[-1]
        cdx = last_hit.hit_point[0] - first_hit.hit_point[0]
        cdy = last_hit.hit_point[1] - first_hit.hit_point[1]
        c_len = hypot(cdx, cdy)
        if c_len > 1e-6:
            for hit in (first_hit, last_hit):
                if hit.move_vec is None:
                    continue
                v_len = hypot(hit.move_vec[0], hit.move_vec[1])
                if v_len > 1e-9:
                    cos_align = (hit.move_vec[0] * cdx + hit.move_vec[1] * cdy) / (v_len * c_len)
                    if cos_align < -0.5:
                        return False
    return True


def _classify_trip(
    seg: _TrackSegment,
    *,
    has_entry_and_exit: bool,
    expected_order: tuple[str, ...],
) -> tuple[str, str | None]:
    """Distinguish forward/reverse complete trips, partial fragments, ambiguous hits, and unavailable states."""
    if not has_entry_and_exit or seg.observed_samples < 2 or seg.events_truncated:
        return "unavailable", None
    if seg.ambiguous_ordering or not _has_supported_direction(seg):
        return "ambiguous", None
    roles = [hit.role for hit in seg.gate_hits]
    if not roles:
        return "partial", None
    if len(roles) != len(set(roles)):
        return "ambiguous", None

    reverse_order = tuple(reversed(expected_order))
    fwd_ranks = [expected_order.index(role) for role in roles if role in expected_order]
    is_fwd_mono = len(fwd_ranks) == len(roles) and all(curr > prev for prev, curr in zip(fwd_ranks, fwd_ranks[1:]))
    rev_ranks = [reverse_order.index(role) for role in roles if role in reverse_order]
    is_rev_mono = len(rev_ranks) == len(roles) and all(curr > prev for prev, curr in zip(rev_ranks, rev_ranks[1:]))

    if tuple(roles) == expected_order:
        return "complete", "forward"
    if tuple(roles) == reverse_order:
        return "complete", "reverse"
    if is_fwd_mono or is_rev_mono:
        return "partial", None
    return "ambiguous", None


def _finalize_segment(
    seg: _TrackSegment,
    *,
    has_entry_and_exit: bool,
    expected_order: tuple[str, ...],
) -> dict[str, Any]:
    """Produce a serializable, scientifically bounded track journey summary."""
    status, trip_direction = _classify_trip(
        seg,
        has_entry_and_exit=has_entry_and_exit,
        expected_order=expected_order,
    )
    return {
        "trip_id": f"e{seg.epoch}-t{seg.track_id}-s{seg.segment_index}",
        "track_id": seg.track_id,
        "epoch": seg.epoch,
        "segment_index": seg.segment_index,
        "trip_status": status,
        "trip_direction": trip_direction,
        "direction": _segment_direction(seg.line_directions),
        "entry_time_s": round(seg.entry_time_s, 4) if seg.entry_time_s is not None else None,
        "midpoint_time_s": round(seg.midpoint_time_s, 4) if seg.midpoint_time_s is not None else None,
        "exit_time_s": round(seg.exit_time_s, 4) if seg.exit_time_s is not None else None,
        "first_time_s": round(seg.first_time_s, 4),
        "last_time_s": round(seg.last_time_s, 4),
        "duration_s": round(max(0.0, seg.last_time_s - seg.first_time_s), 4),
        "first_media_us": seg.first_media_us,
        "last_media_us": seg.last_media_us,
        "peak_media_us": seg.peak_media_us,
        "observed_samples": seg.observed_samples,
        "gap_interrupted": seg.gap_interrupted,
        "events_truncated": seg.events_truncated,
        "zones_visited": list(seg.zones_visited),
        "zone_ids_visited": sorted(seg.zone_ids_visited),
        "gates_crossed": list(seg.gates_crossed),
    }


def _row_revision_key(row: dict[str, Any]) -> tuple[int | None, int | None]:
    return (row.get("geometry_revision"), row.get("gate_revision"))


def _split_runs(rows: Sequence[dict[str, Any]], *, split_on_discontinuity: bool = True) -> list[list[dict[str, Any]]]:
    """Group series observations into homogeneous chronological runs."""
    runs: list[list[dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        prev = rows[idx - 1] if idx > 0 else None
        starts_new = (
            prev is None
            or row["valid"] != prev["valid"]
            or row["epoch"] != prev["epoch"]
            or _row_revision_key(row) != _row_revision_key(prev)
            or (split_on_discontinuity and row["valid"] and not row["contiguous"])
        )
        if starts_new:
            runs.append([row])
        else:
            runs[-1].append(row)
    return runs


def _aggregate_bucket(bucket: Sequence[dict[str, Any]], *, is_valid: bool) -> dict[str, Any]:
    """Aggregate one slice into a time-bucket summary without masquerading as homogeneous or exact evidence."""
    start_s = float(bucket[0]["seconds"])
    end_s = float(bucket[-1]["seconds"])
    mid_s = round((start_s + end_s) / 2.0, 4)
    cum = int(bucket[-1]["cumulative_passages"])
    epochs = sorted({int(r["epoch"]) for r in bucket if r.get("epoch") is not None})
    geo_revs = sorted({int(r["geometry_revision"]) for r in bucket if r.get("geometry_revision") is not None})
    gate_revs = sorted({int(r["gate_revision"]) for r in bucket if r.get("gate_revision") is not None})
    mixed_epochs = len(epochs) > 1
    mixed_revisions = len(geo_revs) > 1 or len(gate_revs) > 1
    homogeneous = (
        not mixed_epochs
        and not mixed_revisions
        and all(bool(r["valid"]) == is_valid for r in bucket)
        and all(bool(r["contiguous"]) for r in bucket[1:])
    )
    is_contiguous = (
        homogeneous
        and is_valid
        and bool(bucket[0]["contiguous"])
    )
    base: dict[str, Any] = {
        "ordinal": None,
        "epoch": None if mixed_epochs else (epochs[0] if epochs else bucket[0].get("epoch")),
        "epochs": epochs,
        "geometry_revision": None if len(geo_revs) > 1 else (geo_revs[0] if geo_revs else None),
        "geometry_revisions": geo_revs,
        "gate_revision": None if len(gate_revs) > 1 else (gate_revs[0] if gate_revs else None),
        "gate_revisions": gate_revs,
        "homogeneous": homogeneous,
        "mixed_epochs": mixed_epochs,
        "mixed_revisions": mixed_revisions,
        "seconds": mid_s,
        "media_us": None,
        "valid": is_valid,
        "contiguous": is_contiguous,
        "zone_occupancy": {},
        "aggregated": True,
        "bucket_start_s": round(start_s, 4),
        "bucket_end_s": round(end_s, 4),
        "bucket_start_ordinal": int(bucket[0]["ordinal"]),
        "bucket_end_ordinal": int(bucket[-1]["ordinal"]),
        "bucket_start_media_us": bucket[0]["media_us"],
        "bucket_end_media_us": bucket[-1]["media_us"],
        "sample_count": len(bucket),
    }
    if not is_valid:
        return base | {
            "occupancy": None,
            "midpoint_passages": 0,
            "cumulative_passages": cum,
            "a_to_b": 0,
            "b_to_a": 0,
            "mean_occupancy": None,
            "peak_occupancy": None,
            "min_occupancy": None,
            "valid_sample_count": 0,
        }
    valid_rows = [r for r in bucket if r["valid"] and r["occupancy"] is not None]
    occ_vals = [float(r["occupancy"]) for r in valid_rows]
    mean_occ = round(sum(occ_vals) / len(occ_vals), 2) if occ_vals else None
    peak_occ = max(occ_vals) if occ_vals else None
    min_occ = min(occ_vals) if occ_vals else None
    return base | {
        "occupancy": mean_occ,
        "midpoint_passages": sum(int(r["midpoint_passages"]) for r in bucket),
        "cumulative_passages": cum,
        "a_to_b": sum(int(r["a_to_b"]) for r in bucket),
        "b_to_a": sum(int(r["b_to_a"]) for r in bucket),
        "mean_occupancy": mean_occ,
        "peak_occupancy": peak_occ,
        "min_occupancy": min_occ,
        "valid_sample_count": len(valid_rows),
    }


def _bound_series(raw_series: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Bound oversized series into time-bucket aggregates while preserving gap, epoch, and revision provenance."""
    if len(raw_series) <= MAX_JSON_SERIES:
        return [{**row, "aggregated": False} for row in raw_series], False

    runs = _split_runs(raw_series, split_on_discontinuity=True)

    if len(runs) <= MAX_JSON_SERIES:
        budgets = [1] * len(runs)
        remaining = MAX_JSON_SERIES - len(runs)
        total_excess = sum(len(run) - 1 for run in runs)
        if remaining > 0 and total_excess > 0:
            for idx, run in enumerate(runs):
                if len(run) > 1:
                    share = int((remaining * (len(run) - 1)) // total_excess)
                    budgets[idx] = min(len(run), 1 + share)
            leftover = MAX_JSON_SERIES - sum(budgets)
            for idx, run in enumerate(runs):
                if leftover <= 0:
                    break
                if budgets[idx] < len(run):
                    add = min(leftover, len(run) - budgets[idx])
                    budgets[idx] += add
                    leftover -= add

        bounded: list[dict[str, Any]] = []
        for run, budget in zip(runs, budgets, strict=True):
            is_valid = bool(run[0]["valid"])
            step = (len(run) + budget - 1) // budget
            for start in range(0, len(run), step):
                bounded.append(_aggregate_bucket(run[start : start + step], is_valid=is_valid))
        return bounded, True

    # Extreme-gap regime: first attempt chronological sub-splitting across coarse windows so
    # epochs, revisions, and unsupported intervals remain segregated within MAX_JSON_SERIES.
    split_windows = max(1, MAX_JSON_SERIES // 3)
    split_step = (len(raw_series) + split_windows - 1) // split_windows
    chron_subruns = [
        sub
        for start in range(0, len(raw_series), split_step)
        for sub in _split_runs(raw_series[start : start + split_step], split_on_discontinuity=False)
    ]
    if len(chron_subruns) <= MAX_JSON_SERIES:
        bounded_chron: list[dict[str, Any]] = []
        break_next = False
        prev_identity: tuple[int | None, int | None, int | None] | None = None
        for sub in chron_subruns:
            is_valid = bool(sub[0]["valid"])
            bucket = _aggregate_bucket(sub, is_valid=is_valid)
            identity = (sub[0]["epoch"], sub[0].get("geometry_revision"), sub[0].get("gate_revision"))
            if not is_valid:
                break_next = True
                prev_identity = None
            else:
                if break_next or (prev_identity is not None and identity != prev_identity):
                    bucket["contiguous"] = False
                break_next = False
                prev_identity = identity
            bounded_chron.append(bucket)
        return bounded_chron, True

    # Pathological (>1,200 alternating epoch/revision transitions): coalesce into <= MAX_JSON_SERIES // 2
    # windows and explicitly mark mixed-epoch / mixed-revision buckets as non-homogeneous.
    max_windows = max(1, MAX_JSON_SERIES // 2)
    step = (len(raw_series) + max_windows - 1) // max_windows
    bounded_fallback: list[dict[str, Any]] = []
    must_break_next = False
    for start in range(0, len(raw_series), step):
        window = raw_series[start : start + step]
        valid_rows = [row for row in window if row["valid"]]
        invalid_rows = [row for row in window if not row["valid"]]
        single_epoch = len({row["epoch"] for row in window}) == 1
        single_rev = len({_row_revision_key(row) for row in window}) == 1
        fully_contiguous = (
            bool(valid_rows)
            and not invalid_rows
            and single_epoch
            and single_rev
            and all(row["contiguous"] for row in window[1:])
        )
        if fully_contiguous:
            bucket = _aggregate_bucket(window, is_valid=True)
            if must_break_next:
                bucket["contiguous"] = False
                must_break_next = False
            bounded_fallback.append(bucket)
            continue

        if not valid_rows:
            bounded_fallback.append(_aggregate_bucket(window, is_valid=False))
            must_break_next = True
            continue

        valid_bucket = _aggregate_bucket(valid_rows, is_valid=True)
        valid_bucket["contiguous"] = False
        bounded_fallback.append(valid_bucket)
        if invalid_rows:
            bounded_fallback.append(_aggregate_bucket(invalid_rows, is_valid=False))
        must_break_next = True
    return bounded_fallback, True


class PassageAccumulator:
    """Stateful single-pass accumulator for batch and bounded live incremental passage metrics."""

    def __init__(
        self,
        *,
        shapes: Sequence[Shape],
        gates: PassageGateChange | Mapping[str, Any] | None,
        revision: int | None,
        clock: str,
        evaluation_mode: str = "retrospective",
        total_recording_observations: int | None = None,
        series_limit: int | None = None,
        max_track_history: int | None = None,
    ) -> None:
        role_sets, shape_role, gate_mode = _resolve_roles(shapes, gates)
        self.revision = revision
        self.clock = clock
        self.evaluation_mode = evaluation_mode
        self.total_recording_observations = total_recording_observations
        self.role_sets = role_sets
        self.shape_role = shape_role
        self.gate_mode = gate_mode
        self.required_roles = [role for role in ("entry", "midpoint", "exit") if role_sets[role]]
        self.has_entry_and_exit = gate_mode == "configured" and bool(role_sets["entry"]) and bool(role_sets["exit"])
        self.expected_order: tuple[str, ...] = (
            ("entry", "midpoint", "exit") if role_sets["midpoint"] else ("entry", "exit")
        )
        self.gate_revision = gates.get("gate_revision") if isinstance(gates, Mapping) else None
        self.shape_by_id = {shape.id: shape for shape in shapes}
        self.zones = [shape for shape in shapes if shape.kind == "zone"]
        self.lines = [shape for shape in shapes if shape.kind == "line"]
        self.series_limit = series_limit
        self.max_track_history = max_track_history
        self.identity_cache_limit = (
            max(32, max_track_history * 2)
            if max_track_history is not None and max_track_history < MAX_TRACK_IDENTITY_CACHE // 2
            else (MAX_TRACK_IDENTITY_CACHE if max_track_history is not None else None)
        )

        self.evaluator = OperationalEvaluator(list(shapes), _PASSAGE_RUN_NS)
        self.active: dict[int, _TrackSegment] = {}
        self.next_segment_idx: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.seen_track_ever: OrderedDict[int, None] = OrderedDict()
        self._evicted_segment_floor = 0
        self.identity_history_evictions = 0
        self.track_events_truncated_count = 0
        self.resumed_after_interrupt = False
        self.completed_segments: deque[dict[str, Any]] | list[dict[str, Any]] = (
            deque(maxlen=max_track_history) if max_track_history is not None else []
        )
        self._closed_counts: dict[str, int] = {
            "complete": 0,
            "forward_complete": 0,
            "reverse_complete": 0,
            "partial": 0,
            "ambiguous": 0,
            "unavailable": 0,
        }
        self._closed_total = 0

        self.series: deque[dict[str, Any]] | list[dict[str, Any]] = (
            deque(maxlen=series_limit) if series_limit is not None else []
        )
        self.analyzed_observations = 0
        self.valid_observations = 0
        self.observed_duration_s = 0.0
        self.occupancy_sum = 0
        self.peak_occupancy = 0
        self.peak_occupancy_time_s: float | None = None
        self.peak_occupancy_media_us: int | None = None
        self.peak_passage_count = 0
        self.peak_passage_time_s: float | None = None
        self.peak_passage_media_us: int | None = None
        self.cumulative_passages = 0
        self.forward_passages = 0
        self.reverse_passages = 0
        self.zone_peak_time: dict[UUID, float | None] = {zone.id: None for zone in self.zones}
        self.zone_peak_occ: dict[UUID, int] = {zone.id: 0 for zone in self.zones}

    def _record_finalized(self, row: dict[str, Any]) -> None:
        status = row["trip_status"]
        self._closed_total += 1
        if status in self._closed_counts:
            self._closed_counts[status] += 1
        if status == "complete":
            if row.get("trip_direction") == "forward":
                self._closed_counts["forward_complete"] += 1
            elif row.get("trip_direction") == "reverse":
                self._closed_counts["reverse_complete"] += 1
        self.completed_segments.append(row)

    def close_active(self, *, interrupted: bool) -> None:
        """Finalize any currently open track segments (e.g., at stream end, gap, or epoch reset)."""
        for seg in self.active.values():
            if interrupted:
                seg.gap_interrupted = True
            self._record_finalized(
                _finalize_segment(seg, has_entry_and_exit=self.has_entry_and_exit, expected_order=self.expected_order)
            )
        self.active.clear()

    def _mark_events_truncated(self, seg: _TrackSegment) -> None:
        if not seg.events_truncated:
            seg.events_truncated = True
            self.track_events_truncated_count += 1

    def _evict_inactive_identities(self) -> None:
        if self.identity_cache_limit is None:
            return
        while len(self.next_segment_idx) > self.identity_cache_limit:
            evict_key = next((k for k in self.next_segment_idx if k[1] not in self.active), None)
            if evict_key is None:
                _, evicted_next = self.next_segment_idx.popitem(last=False)
            else:
                evicted_next = self.next_segment_idx.pop(evict_key)
            self._evicted_segment_floor = max(self._evicted_segment_floor, evicted_next)
            self.identity_history_evictions += 1
        while len(self.seen_track_ever) > self.identity_cache_limit:
            evict_tid = next((k for k in self.seen_track_ever if k not in self.active), None)
            if evict_tid is None:
                self.seen_track_ever.popitem(last=False)
            else:
                del self.seen_track_ever[evict_tid]

    def _build_gate_hit(self, seg: _TrackSegment, prev_point: Point | None, incident: Incident, ordinal: int) -> _GateHit | None:
        if incident.shape_id is None:
            return None
        shape = self.shape_by_id.get(incident.shape_id)
        role = self.shape_role.get(incident.shape_id)
        if shape and incident.type in {"A → B", "B → A"}:
            if len(seg.line_directions) < MAX_TRACK_EVENT_HISTORY:
                seg.line_directions.append(incident.type)
            else:
                self._mark_events_truncated(seg)
        if role is None:
            return None
        should_record = (shape and shape.kind == "line" and incident.type in {"A → B", "B → A"}) or (
            shape and shape.kind == "zone" and incident.type == "Entry"
        )
        if not should_record or shape is None:
            return None
        curr_point = seg.last_point
        move_vec: Point | None = None
        segment_pos: float | None = None
        hit_point = curr_point or (0.0, 0.0)
        if prev_point is not None and curr_point is not None:
            move_vec = (curr_point[0] - prev_point[0], curr_point[1] - prev_point[1])
            if shape.kind == "line" and len(shape.points) >= 2:
                segment_pos = _line_crossing_fraction(shape.points[0], shape.points[1], prev_point, curr_point)
                if segment_pos is not None:
                    hit_point = (
                        prev_point[0] + segment_pos * move_vec[0],
                        prev_point[1] + segment_pos * move_vec[1],
                    )
        return _GateHit(
            role=role,
            shape_id=shape.id,
            shape_name=shape.name,
            shape_kind=shape.kind,
            time_s=incident.time,
            ordinal=ordinal,
            line_direction=incident.type if shape.kind == "line" else None,
            segment_pos=segment_pos,
            hit_point=hit_point,
            move_vec=move_vec,
        )

    def _commit_step_hits(self, seg: _TrackSegment, hits: list[_GateHit]) -> None:
        if not hits:
            return
        if len(hits) == 1:
            ordered = hits
        else:
            all_lines_positioned = all(h.shape_kind == "line" and h.segment_pos is not None for h in hits)
            if all_lines_positioned:
                ordered = sorted(hits, key=lambda h: float(h.segment_pos or 0.0))
                if any(
                    float(b.segment_pos or 0.0) - float(a.segment_pos or 0.0) <= 1e-6
                    for a, b in zip(ordered, ordered[1:])
                ):
                    seg.ambiguous_ordering = True
            else:
                seg.ambiguous_ordering = True
                ordered = hits

        if seg.gate_hits:
            prev_hit = seg.gate_hits[-1]
            if ordered[0].time_s <= prev_hit.time_s or ordered[0].ordinal <= prev_hit.ordinal:
                seg.ambiguous_ordering = True

        for hit in ordered:
            if len(seg.gate_hits) < MAX_TRACK_EVENT_HISTORY:
                seg.gate_hits.append(hit)
                seg.gate_roles.append(hit.role)
                seg.gates_crossed.append(hit.shape_name)
                if hit.role == "entry" and seg.entry_time_s is None:
                    seg.entry_time_s = hit.time_s
                elif hit.role == "midpoint" and seg.midpoint_time_s is None:
                    seg.midpoint_time_s = hit.time_s
                elif hit.role == "exit" and seg.exit_time_s is None:
                    seg.exit_time_s = hit.time_s
            else:
                self._mark_events_truncated(seg)

    def observe_frame(self, frame: PassageObservation) -> None:
        """Ingest one analyzed or invalid frame observation without extrapolating across gaps."""
        self.analyzed_observations += 1
        elapsed = (
            _continuous_elapsed(
                self.evaluator.previous,
                frame.epoch,
                frame.ordinal,
                frame.seconds,
                frame.step,
                frame.max_gap,
            )
            if frame.valid
            else 0.0
        )
        contiguous = bool(elapsed)
        if self.analyzed_observations > 1 and not contiguous:
            self.close_active(interrupted=True)
            self.resumed_after_interrupt = True

        incidents = self.evaluator.observe(
            frame=frame.ordinal,
            ordinal=frame.ordinal,
            epoch=frame.epoch,
            time=frame.seconds,
            step=frame.step,
            max_gap=frame.max_gap,
            points=frame.points,
            valid=frame.valid,
        )

        if not frame.valid:
            self.series.append(
                {
                    "ordinal": frame.ordinal,
                    "epoch": frame.epoch,
                    "geometry_revision": frame.geometry_revision,
                    "gate_revision": frame.gate_revision,
                    "seconds": round(frame.seconds, 4),
                    "media_us": frame.media_us,
                    "valid": False,
                    "contiguous": False,
                    "occupancy": None,
                    "midpoint_passages": 0,
                    "cumulative_passages": self.cumulative_passages,
                    "a_to_b": 0,
                    "b_to_a": 0,
                    "zone_occupancy": {},
                }
            )
            return

        self.valid_observations += 1
        self.observed_duration_s += elapsed
        observed_ids = set(frame.points.keys())

        for vanished_id in [tid for tid in self.active if tid not in observed_ids]:
            self._record_finalized(
                _finalize_segment(
                    self.active.pop(vanished_id),
                    has_entry_and_exit=self.has_entry_and_exit,
                    expected_order=self.expected_order,
                )
            )

        prev_points: dict[int, Point | None] = {}
        for tid in observed_ids:
            seg = self.active.get(tid)
            pt = frame.points[tid]
            if seg is None:
                key = (frame.epoch, tid)
                seg_idx = self.next_segment_idx.get(key, self._evicted_segment_floor)
                self.next_segment_idx[key] = seg_idx + 1
                self.next_segment_idx.move_to_end(key)
                was_seen = tid in self.seen_track_ever
                self.seen_track_ever[tid] = None
                self.seen_track_ever.move_to_end(tid)
                seg = _TrackSegment(
                    track_id=tid,
                    epoch=frame.epoch,
                    segment_index=seg_idx,
                    first_time_s=frame.seconds,
                    last_time_s=frame.seconds,
                    first_media_us=frame.media_us,
                    last_media_us=frame.media_us,
                    peak_media_us=frame.media_us,
                    last_point=pt,
                    gap_interrupted=was_seen and (self.resumed_after_interrupt or seg_idx > 0),
                )
                self.active[tid] = seg
                prev_points[tid] = None
            else:
                key = (frame.epoch, tid)
                if key in self.next_segment_idx:
                    self.next_segment_idx.move_to_end(key)
                if tid in self.seen_track_ever:
                    self.seen_track_ever.move_to_end(tid)
                prev_points[tid] = seg.last_point
                seg.last_point = pt
                seg.last_time_s = frame.seconds
                seg.last_media_us = frame.media_us
                seg.observed_samples += 1

            for zone in self.zones:
                if _zone_side(pt, zone.points) >= 0:
                    zid = str(zone.id)
                    if zid not in seg.zone_ids_visited:
                        seg.zone_ids_visited.add(zid)
                        seg.zones_visited.append(zone.name)

        self._evict_inactive_identities()
        self.resumed_after_interrupt = False

        step_midpoint = 0
        step_fwd = 0
        step_rev = 0
        step_hits: dict[int, list[_GateHit]] = {}
        for inc in incidents:
            if inc.track is not None and inc.track in self.active:
                hit = self._build_gate_hit(self.active[inc.track], prev_points.get(inc.track), inc, frame.ordinal)
                if hit is not None:
                    step_hits.setdefault(inc.track, []).append(hit)
            if inc.shape_id is None:
                continue
            role = self.shape_role.get(inc.shape_id)
            shape = self.shape_by_id.get(inc.shape_id)
            if role == "midpoint" and (
                (shape and shape.kind == "line" and inc.type in {"A → B", "B → A"})
                or (shape and shape.kind == "zone" and inc.type == "Entry")
            ):
                step_midpoint += 1
                if inc.type == "A → B":
                    step_fwd += 1
                elif inc.type == "B → A":
                    step_rev += 1

        for tid, hits in step_hits.items():
            self._commit_step_hits(self.active[tid], hits)

        if not self.role_sets["midpoint"] and self.gate_mode == "configured":
            for inc in incidents:
                if inc.shape_id is not None and inc.type in {"A → B", "B → A"}:
                    if inc.type == "A → B":
                        step_fwd += 1
                    else:
                        step_rev += 1

        self.cumulative_passages += step_midpoint
        self.forward_passages += step_fwd
        self.reverse_passages += step_rev

        occ = len(frame.points)
        self.occupancy_sum += occ
        if occ > self.peak_occupancy or (
            occ == self.peak_occupancy and self.peak_occupancy_time_s is None and self.valid_observations == 1
        ):
            self.peak_occupancy = occ
            self.peak_occupancy_time_s = round(frame.seconds, 4)
            self.peak_occupancy_media_us = frame.media_us

        if step_midpoint > self.peak_passage_count:
            self.peak_passage_count = step_midpoint
            self.peak_passage_time_s = round(frame.seconds, 4)
            self.peak_passage_media_us = frame.media_us

        zone_occ_map: dict[str, int] = {}
        for metric in self.evaluator.metrics:
            if metric.shape_id in self.zone_peak_occ:
                zone_occ_map[str(metric.shape_id)] = metric.occupancy
                if metric.occupancy > self.zone_peak_occ[metric.shape_id]:
                    self.zone_peak_occ[metric.shape_id] = metric.occupancy
                    self.zone_peak_time[metric.shape_id] = round(frame.seconds, 4)

        self.series.append(
            {
                "ordinal": frame.ordinal,
                "epoch": frame.epoch,
                "geometry_revision": frame.geometry_revision,
                "gate_revision": frame.gate_revision,
                "seconds": round(frame.seconds, 4),
                "media_us": frame.media_us,
                "valid": True,
                "contiguous": contiguous,
                "occupancy": occ,
                "midpoint_passages": step_midpoint,
                "cumulative_passages": self.cumulative_passages,
                "a_to_b": step_fwd,
                "b_to_a": step_rev,
                "zone_occupancy": zone_occ_map,
            }
        )

    def snapshot(self, *, max_tracks: int | None = None, include_active: bool = False) -> dict[str, Any]:
        """Build a detached, authoritative passage intelligence report from accumulated state."""
        active_preview = (
            [
                _finalize_segment(seg, has_entry_and_exit=self.has_entry_and_exit, expected_order=self.expected_order)
                for seg in self.active.values()
            ]
            if include_active
            else []
        )
        all_tracks = sorted(
            [*self.completed_segments, *active_preview],
            key=lambda row: (row["first_time_s"], row["epoch"], row["track_id"], row["segment_index"]),
        )
        active_fwd = sum(
            1 for row in active_preview if row["trip_status"] == "complete" and row.get("trip_direction") == "forward"
        )
        active_rev = sum(
            1 for row in active_preview if row["trip_status"] == "complete" and row.get("trip_direction") == "reverse"
        )
        forward_complete_trips = self._closed_counts["forward_complete"] + active_fwd
        reverse_complete_trips = self._closed_counts["reverse_complete"] + active_rev
        complete_trips = forward_complete_trips + reverse_complete_trips
        partial_trips = self._closed_counts["partial"] + sum(1 for r in active_preview if r["trip_status"] == "partial")
        ambiguous_trips = self._closed_counts["ambiguous"] + sum(1 for r in active_preview if r["trip_status"] == "ambiguous")
        unavailable_trips = self._closed_counts["unavailable"] + sum(
            1 for r in active_preview if r["trip_status"] == "unavailable"
        )

        total_dir = self.forward_passages + self.reverse_passages
        directional_balance = (
            round((self.forward_passages - self.reverse_passages) / total_dir, 4) if total_dir > 0 else None
        )
        mean_occupancy = (
            round(self.occupancy_sum / self.valid_observations, 2) if self.valid_observations > 0 else 0.0
        )
        passage_rate = (
            round(self.cumulative_passages / (self.observed_duration_s / 60.0), 2)
            if self.observed_duration_s > 0
            else None
        )
        coverage_pct = (
            round(100.0 * self.valid_observations / self.analyzed_observations, 1)
            if self.analyzed_observations > 0
            else 0.0
        )

        metrics_by_id = {row.shape_id: row for row in self.evaluator.metrics}
        zone_rows = [
            {
                "id": str(zone.id),
                "name": zone.name,
                "role": self.shape_role.get(zone.id),
                "occupancy": metrics_by_id[zone.id].occupancy,
                "peak_occupancy": metrics_by_id[zone.id].peak_occupancy,
                "peak_time_s": self.zone_peak_time.get(zone.id),
                "entries": metrics_by_id[zone.id].entries,
                "exits": metrics_by_id[zone.id].exits,
                "person_seconds": round(metrics_by_id[zone.id].person_seconds, 2),
            }
            for zone in self.zones
        ]
        line_rows = [
            {
                "id": str(line.id),
                "name": line.name,
                "role": self.shape_role.get(line.id),
                "forward": metrics_by_id[line.id].forward,
                "reverse": metrics_by_id[line.id].reverse,
                "total": metrics_by_id[line.id].forward + metrics_by_id[line.id].reverse,
            }
            for line in self.lines
        ]

        raw_series = list(self.series)
        media_seek_supported = any(row["media_us"] is not None for row in raw_series)
        bounded_series, series_downsampled = _bound_series(raw_series)
        series_window_truncated = self.series_limit is not None and self.analyzed_observations > len(raw_series)

        total_tracks = self._closed_total + len(active_preview)
        returned_tracks = all_tracks[:max_tracks] if max_tracks is not None else all_tracks
        truncated = len(returned_tracks) < total_tracks
        track_history_truncated = (
            self.max_track_history is not None and self._closed_total > len(self.completed_segments)
        )
        return {
            "summary": {
                "revision": self.revision,
                "gate_revision": self.gate_revision,
                "evaluation_mode": self.evaluation_mode,
                "retrospective": self.evaluation_mode == "retrospective",
                "clock": self.clock,
                "gate_mode": self.gate_mode,
                "configured_roles": self.required_roles,
                "complete_trip_evidence": "available" if self.has_entry_and_exit else "unavailable",
                "media_seek_supported": media_seek_supported,
                "mean_occupancy": mean_occupancy,
                "peak_occupancy": self.peak_occupancy,
                "peak_occupancy_time_s": self.peak_occupancy_time_s,
                "peak_occupancy_media_us": self.peak_occupancy_media_us,
                "total_midpoint_passages": self.cumulative_passages,
                "peak_passage_time_s": self.peak_passage_time_s,
                "peak_passage_media_us": self.peak_passage_media_us,
                "peak_passage_count": self.peak_passage_count,
                "passage_rate_per_min": passage_rate,
                "complete_trips": complete_trips,
                "forward_complete_trips": forward_complete_trips,
                "reverse_complete_trips": reverse_complete_trips,
                "partial_trips": partial_trips,
                "ambiguous_trips": ambiguous_trips,
                "unavailable_trips": unavailable_trips,
                "forward_passages": self.forward_passages,
                "reverse_passages": self.reverse_passages,
                "directional_balance": directional_balance,
                "observed_duration_s": round(self.observed_duration_s, 3),
                "analyzed_observations": self.analyzed_observations,
                "total_recording_observations": (
                    self.total_recording_observations
                    if self.total_recording_observations is not None
                    else self.analyzed_observations
                ),
                "valid_observations": self.valid_observations,
                "valid_coverage_pct": coverage_pct,
                "total_series_observations": self.analyzed_observations,
                "series_limit": self.series_limit,
                "series_downsampled": series_downsampled,
                "series_window_truncated": series_window_truncated,
                "track_history_limit": self.max_track_history,
                "track_history_truncated": track_history_truncated,
                "identity_cache_limit": self.identity_cache_limit,
                "identity_history_evictions": self.identity_history_evictions,
                "track_event_history_limit": MAX_TRACK_EVENT_HISTORY,
                "track_events_truncated": self.track_events_truncated_count,
                "retained_tracks_count": len(returned_tracks),
            },
            "gates": {
                "revision": self.revision,
                "gate_revision": self.gate_revision,
                "entry_ids": [str(item) for item in self.role_sets["entry"]],
                "midpoint_ids": [str(item) for item in self.role_sets["midpoint"]],
                "exit_ids": [str(item) for item in self.role_sets["exit"]],
            },
            "zones": zone_rows,
            "lines": line_rows,
            "series": bounded_series,
            "tracks": returned_tracks,
            "total_tracks": total_tracks,
            "total_matching": total_tracks,
            "truncated": truncated,
        }


def evaluate_passage_intelligence(
    *,
    shapes: Sequence[Shape],
    gates: PassageGateChange | Mapping[str, Any] | None,
    frames: Iterable[PassageObservation],
    revision: int | None,
    clock: str,
    evaluation_mode: str = "retrospective",
    total_recording_observations: int | None = None,
    max_tracks: int | None = None,
) -> dict[str, Any]:
    """Compute authoritative passage metrics, time series, and track journeys."""
    accumulator = PassageAccumulator(
        shapes=shapes,
        gates=gates,
        revision=revision,
        clock=clock,
        evaluation_mode=evaluation_mode,
        total_recording_observations=total_recording_observations,
    )
    for frame in frames:
        accumulator.observe_frame(frame)
    accumulator.close_active(interrupted=False)
    return accumulator.snapshot(max_tracks=max_tracks, include_active=False)


def filter_passage_tracks(
    report: dict[str, Any],
    *,
    zone_id: str | None = None,
    direction: str | None = None,
    trip_status: str | None = None,
    track_id: int | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Filter track journeys across the complete dataset before applying pagination."""
    filtered = report["tracks"]
    if zone_id:
        filtered = [row for row in filtered if zone_id in row["zone_ids_visited"]]
    if direction:
        filtered = [row for row in filtered if row["direction"] == direction]
    if trip_status in {"complete", "partial", "ambiguous", "unavailable"}:
        filtered = [row for row in filtered if row["trip_status"] == trip_status]
    if track_id is not None:
        filtered = [row for row in filtered if row["track_id"] == track_id]

    total_matching = len(filtered)
    start = max(0, offset)
    paged = filtered[start : start + limit] if limit is not None else filtered[start:]
    truncated = len(paged) + start < total_matching
    return {
        **report,
        "tracks": paged,
        "total_tracks": report.get("total_tracks", len(report["tracks"])),
        "total_matching": total_matching,
        "filtered_count": total_matching,
        "limit": limit,
        "offset": start,
        "truncated": truncated,
    }


def _points_from_spatial_tracks(tracks: Sequence[Mapping[str, Any]]) -> dict[int, Point]:
    return {
        int(row["track_id"]): (float(row["point"]["u"]), float(row["point"]["v"]))
        for row in tracks
    }


def job_passage_observations(
    result: InferenceResultDTO,
    tracks: Sequence[Mapping[str, Any]],
    media: MediaIndex | None = None,
    *,
    artifact: UUID | None = None,
) -> tuple[list[PassageObservation], str]:
    """Build ordered passage observations using verified M9.8B media mapping when available."""
    meta = result.metadata
    if not meta or meta.fps <= 0 or meta.width <= 0 or meta.height <= 0:
        raise OperationalConflict("Source dimensions and cadence are required for passage intelligence.")
    max_gap = 1.75 * max(1, meta.sample_rate) / meta.fps

    if media is not None and media.ticks:
        try:
            _, rows = upload_frames(
                artifact or UUID(int=0),
                media,
                result,
                list(tracks),
                0,
                media.ticks[-1] + 1,
            )
            verified: list[PassageObservation] = []
            for row in rows:
                obs = row["observation"]
                verified.append(
                    PassageObservation(
                        ordinal=int(obs["ordinal"]),
                        epoch=int(obs["epoch"]),
                        seconds=float(obs["seconds"]),
                        media_us=int(row["media_us"]),
                        step=int(obs["sample_step"]),
                        max_gap=max_gap,
                        points=_points_from_spatial_tracks(obs["tracks"]),
                        valid=bool(obs["valid"]),
                    )
                )
            return verified, "media_pts"
        except ArchiveUnavailable:
            pass

    frames: list[PassageObservation] = []
    from crowdflow_dna.api.operational_runner import _job_frames

    for analyzed_frame, stamp, step, frame_max_gap, points, valid in _job_frames(result, tracks):
        frames.append(
            PassageObservation(
                ordinal=analyzed_frame,
                epoch=0,
                seconds=stamp,
                media_us=None,
                step=step,
                max_gap=frame_max_gap,
                points=points,
                valid=valid,
            )
        )
    return frames, "source"


def recording_passage_observations(
    root: Path,
    media: MediaIndex | None = None,
    *,
    artifact: UUID | None = None,
) -> tuple[list[PassageObservation], str]:
    """Build ordered passage observations reusing M9.8B recording verification when available."""
    session = json.loads((root / "session.json").read_bytes())
    config, meta = session["config"], session["metadata"]
    width = int(meta["width"])
    height = int(meta["height"])
    fps = float(meta.get("source_fps") or config.get("source_fps") or 25.0)
    step = max(1, int(config.get("interval") or 1))
    max_gap = 1.75 * step / max(fps, 1.0)
    clock = "session_source_aligned" if meta.get("timestamp_origin") == "nominal_file_grid" else "session_receipt"

    rev_by_obs: dict[int, tuple[int | None, int | None]] = {}
    source = root / "observations.jsonl"
    raw_rows: list[dict[str, Any]] = []
    with source.open("rb") as stream:
        while line := stream.readline(MAX_BYTES):
            row = json.loads(line)
            raw_rows.append(row)
            rev_by_obs[int(row["observation"])] = (
                row.get("geometry_revision"),
                row.get("gate_revision"),
            )

    if media is not None and media.ticks:
        try:
            scene, rows = recording_frames(
                artifact or UUID(int=0),
                media,
                root,
                0,
                media.ticks[-1] + 1,
            )
            verified: list[PassageObservation] = []
            for row in rows:
                obs = row["observation"]
                seq_num = int(row["sequence"])
                g_rev, gt_rev = rev_by_obs.get(seq_num, (obs.get("geometry_revision"), None))
                verified.append(
                    PassageObservation(
                        ordinal=int(obs["ordinal"]),
                        epoch=int(obs["epoch"]),
                        seconds=float(obs["seconds"]),
                        media_us=int(row["media_us"]),
                        step=int(obs["sample_step"]),
                        max_gap=max_gap,
                        points=_points_from_spatial_tracks(obs["tracks"]),
                        valid=bool(obs["valid"]),
                        geometry_revision=g_rev,
                        gate_revision=gt_rev,
                    )
                )
            if verified:
                return verified, scene.clock
        except ArchiveUnavailable:
            pass

    frames: list[PassageObservation] = []
    for row in raw_rows:
        valid = bool(row.get("valid", True))
        points = footpoints(row.get("tracks", []), width, height) if valid else {}
        frames.append(
            PassageObservation(
                ordinal=int(row["source_frame_index"]),
                epoch=int(row["epoch"]),
                seconds=float(row["timestamp_s"]),
                media_us=None,
                step=step,
                max_gap=max_gap,
                points=points,
                valid=valid,
                geometry_revision=row.get("geometry_revision"),
                gate_revision=row.get("gate_revision"),
            )
        )
    if not frames:
        raise OperationalConflict("No analyzed observations exist in this recording.")
    return frames, clock


def passage_to_csv(report: dict[str, Any], *, kind: str, artifact: str) -> str:
    """Serialize authoritative passage tracks and provenance header into safe RFC 4180 CSV."""
    summary = report["summary"]
    buf = io.StringIO()
    meta_lines = [
        f"# artifact={_safe_csv_cell(f'{kind}/{artifact}')}",
        f"# geometry_revision={summary.get('revision')}",
        f"# gate_revision={summary.get('gate_revision')}",
        f"# evaluation_mode={_safe_csv_cell(summary.get('evaluation_mode'))}",
        f"# retrospective={summary.get('retrospective')}",
        f"# total_recording_observations={summary.get('total_recording_observations')}",
        f"# clock={_safe_csv_cell(summary.get('clock'))}",
        f"# gate_mode={_safe_csv_cell(summary.get('gate_mode'))}",
        f"# complete_trip_evidence={_safe_csv_cell(summary.get('complete_trip_evidence'))}",
        f"# media_seek_supported={summary.get('media_seek_supported')}",
        f"# complete_trips={summary.get('complete_trips')}",
        f"# forward_complete_trips={summary.get('forward_complete_trips')}",
        f"# reverse_complete_trips={summary.get('reverse_complete_trips')}",
        f"# partial_trips={summary.get('partial_trips')}",
        f"# ambiguous_trips={summary.get('ambiguous_trips')}",
        f"# unavailable_trips={summary.get('unavailable_trips')}",
        f"# total_midpoint_passages={summary.get('total_midpoint_passages')}",
        f"# observed_duration_s={summary.get('observed_duration_s')}",
        f"# valid_coverage_pct={summary.get('valid_coverage_pct')}",
        f"# total_tracks={report.get('total_tracks', len(report['tracks']))}",
        f"# retained_track_limit={summary.get('track_history_limit')}",
        f"# track_history_truncated={summary.get('track_history_truncated')}",
        f"# series_window_truncated={summary.get('series_window_truncated')}",
        f"# track_events_truncated={summary.get('track_events_truncated')}",
        f"# exported_rows={len(report['tracks'])}",
    ]
    buf.write("\n".join(meta_lines) + "\n")

    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "trip_id",
            "epoch",
            "track_id",
            "segment_index",
            "trip_status",
            "trip_direction",
            "direction",
            "entry_time_s",
            "midpoint_time_s",
            "exit_time_s",
            "first_time_s",
            "last_time_s",
            "duration_s",
            "observed_samples",
            "gap_interrupted",
            "zones_visited",
            "gates_crossed",
        ]
    )
    for row in report["tracks"]:
        writer.writerow(
            [
                _safe_csv_cell(row.get("trip_id") or f"e{row['epoch']}-t{row['track_id']}-s{row['segment_index']}"),
                row["epoch"],
                row["track_id"],
                row["segment_index"],
                _safe_csv_cell(row["trip_status"]),
                _safe_csv_cell(row.get("trip_direction") or ""),
                _safe_csv_cell(row["direction"]),
                row["entry_time_s"] if row["entry_time_s"] is not None else "",
                row["midpoint_time_s"] if row["midpoint_time_s"] is not None else "",
                row["exit_time_s"] if row["exit_time_s"] is not None else "",
                row["first_time_s"],
                row["last_time_s"],
                row["duration_s"],
                row["observed_samples"],
                str(row["gap_interrupted"]).lower(),
                _safe_csv_cell("; ".join(row["zones_visited"])),
                _safe_csv_cell("; ".join(row["gates_crossed"])),
            ]
        )
    return buf.getvalue()
