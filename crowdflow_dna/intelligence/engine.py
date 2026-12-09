"""Deterministic, evidence-backed crowd intelligence and reporting engine for M9.5."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from crowdflow_dna.indicators.validation_registry import load_validation_records

if TYPE_CHECKING:
    from crowdflow_dna.api.schemas.inference import JobResponse
from crowdflow_dna.intelligence.schemas import (
    ChartSeriesInsight,
    CombinedDiagnosticReport,
    EpistemicStatement,
    FrameExplanation,
    LiveObservationInsight,
    MeasurementCitation,
    QuantitativeFindings,
    SelectedEvidenceFrame,
    SpatialAnalysisSummary,
    SpatialCellSummary,
    TemporalEpisode,
)

_ALERT_RANK = {"NORMAL": 0, "ELEVATED": 1, "HIGH": 2, "CRITICAL": 3}
_UNAVAILABLE_STATES = {"INSUFFICIENT_DATA", "CALIBRATION_REQUIRED", "UNAVAILABLE"}

_INDICATOR_META: dict[str, tuple[str, str]] = {
    "IND_OCCUPANCY": (
        "Density & Spatial Coverage",
        "Bounding-box union area includes corners/background and excludes physical depth; thresholded only as a pixel proxy.",
    ),
    "IND_ACCUMULATION": (
        "Pedestrian Activity & Accumulation",
        "Positive count slope dN/dt can reflect tracker recovery after occlusion as well as genuine pedestrian inflow.",
    ),
    "IND_MOVEMENT_REDUCTION": (
        "Movement & Flow Kinematics",
        "Uses a fixed 5.0 px/s stagnation threshold without physical perspective scaling; cannot separate voluntary waiting from gridlock.",
    ),
    "IND_COUNTER_FLOW": (
        "Movement & Flow Kinematics",
        "Symmetric 50/50 opposing lanes collapse ||mean(unit_v)|| <= 0.1; stationary filtering (<5 px/s) reduces sensitivity when >70% is stalled.",
    ),
    "IND_DIVERGENCE": (
        "Movement & Flow Kinematics",
        "Measures polar directional disorder (1 - Phi), NOT physical divergence div(v); calm opposing bidirectional corridors trigger elevated values.",
    ),
    "IND_BOTTLENECK": (
        "Persistence & Bottleneck Conditions",
        "Combines visual union coverage and stagnation without geometric wall/chokepoint detection (geometry_constriction_verified=false).",
    ),
    "IND_FLOW_INSTABILITY": (
        "Movement & Flow Kinematics",
        "Frame-averaged speed CV dampens local stop-and-go waves in very dense scenes and does not measure biomechanical pressure.",
    ),
    "IND_COMBINED_CONGESTION": (
        "Persistence & Bottleneck Conditions",
        "Experimental composite with 32.79% verified precision in M6 tests; awaiting independent multi-rater human behavioral labels.",
    ),
}


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _entry_dict(entry: Any) -> dict[str, Any]:
    if isinstance(entry, Mapping):
        return dict(entry)
    if hasattr(entry, "model_dump"):
        return dict(entry.model_dump())
    return {}


def _selected_count(entry: Mapping[str, Any], counting_mode: str = "discrete_tracking") -> int:
    keys = (
        ("density_assisted_count", "estimated_count", "density_map_count", "active_tracks", "pedestrian_count")
        if counting_mode == "standalone_density"
        else ("density_assisted_count", "estimated_count", "active_tracks", "pedestrian_count")
    )
    for key in keys:
        num = _safe_float(entry.get(key))
        if num is not None:
            return max(0, int(round(num)))
    return 0


def _detect_indicator_contradictions(
    inds: Mapping[str, Mapping[str, Any]],
    *,
    stagnant_ratio: float | None,
    flow_order: float | None,
    raw_detections: int | None,
    prev_raw: int | None = None,
) -> list[str]:
    """Identify measurable tensions across simultaneous indicators without guessing causality."""
    tensions: list[str] = []
    div_state = str((inds.get("IND_DIVERGENCE") or {}).get("state") or "NORMAL")
    cf_state = str((inds.get("IND_COUNTER_FLOW") or {}).get("state") or "NORMAL")
    slow_state = str((inds.get("IND_MOVEMENT_REDUCTION") or {}).get("state") or "NORMAL")
    occ_state = str((inds.get("IND_OCCUPANCY") or {}).get("state") or "NORMAL")
    acc_state = str((inds.get("IND_ACCUMULATION") or {}).get("state") or "NORMAL")

    if div_state in {"HIGH", "CRITICAL"} and cf_state == "NORMAL" and stagnant_ratio is not None and stagnant_ratio < 0.25:
        tensions.append(
            "Indicator tension: Movement Flow Divergence is elevated while Counter-Flow is NORMAL and slow fraction is below 25%; this commonly occurs on steady opposing walkways where polar order (1 - Phi) triggers false disorder."
        )
    if slow_state in {"HIGH", "CRITICAL"} and stagnant_ratio is not None and stagnant_ratio < 0.35:
        tensions.append(
            "Indicator tension: Slow Movement Ratio alert reflects temporal EMA persistence despite <35% slow pedestrians on this frame."
        )
    if occ_state in {"HIGH", "CRITICAL"} and slow_state == "NORMAL" and flow_order is not None and flow_order >= 0.70:
        tensions.append(
            "Indicator tension: High Spatial Coverage co-occurs with aligned, moving flow (order >= 0.70), consistent with dense orderly transit rather than congestion gridlock."
        )
    if acc_state in {"HIGH", "CRITICAL"} and raw_detections is not None and prev_raw is not None and (raw_detections - prev_raw) < 0:
        tensions.append(
            "Indicator tension: Increasing Accumulation window slope remains elevated even though raw detector boxes decreased from the previous frame."
        )
    return tensions


def _indicator_map(entry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    mapped: dict[str, dict[str, Any]] = {}
    for item in entry.get("indicators") or []:
        data = _entry_dict(item)
        iid = str(data.get("indicator_id", ""))
        if not iid:
            continue
        existing = mapped.get(iid)
        rank_new = _ALERT_RANK.get(str(data.get("state", "NORMAL")), -1)
        rank_old = _ALERT_RANK.get(str(existing.get("state", "NORMAL")), -1) if existing else -2
        if existing is None or rank_new > rank_old:
            mapped[iid] = data
    return mapped


def _normalize_offline_timeline(job_dict: dict[str, Any]) -> tuple[list[dict[str, Any]], float, int]:
    result = job_dict.get("result") or {}
    meta = result.get("metadata") or {}
    counting_mode = str(job_dict.get("counting_mode") or "discrete_tracking")
    fps = _safe_float(meta.get("fps")) or 30.0
    if fps <= 0:
        fps = 30.0
    sample_rate = max(1, _safe_int(meta.get("sample_rate")) or 1)
    effective_fps = fps / float(sample_rate)

    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(result.get("timeline") or []):
        item = _entry_dict(raw)
        frame_idx = _safe_int(item.get("frame_index"))
        if frame_idx is None:
            frame_idx = idx
        src_idx = _safe_int(item.get("source_frame_index"))
        if src_idx is None:
            src_idx = frame_idx * sample_rate + 1
        ts = _safe_float(item.get("timestamp_s"))
        if ts is None:
            ts = round(float(frame_idx) / max(1e-6, effective_fps), 3)

        regions = [_entry_dict(r) for r in (item.get("region_measurements") or [])]
        reg0 = regions[0] if regions else {}
        union_cov = _safe_float(reg0.get("bbox_union_coverage_proxy"))
        sum_cov = _safe_float(item.get("bbox_coverage_proxy"))
        speed_px_s = _safe_float(reg0.get("mean_speed_px_s"))

        rows.append({
            "sample_index": idx,
            "frame_index": frame_idx,
            "source_frame_index": src_idx,
            "timestamp_s": ts,
            "status": str(item.get("status") or "AVAILABLE"),
            "selected_count": _selected_count(item, counting_mode),
            "raw_detections": _safe_int(item.get("pedestrian_count")),
            "active_tracks": _safe_int(item.get("active_tracks")),
            "unique_identities": _safe_int(item.get("unique_identities")),
            "density_map_count": _safe_float(item.get("density_map_count")),
            "estimation_method": str(item.get("estimation_method") or "DISCRETE_TRACK"),
            "density_mode": str(item.get("density_mode") or "IMAGE_PROXY"),
            "density_ped_m2": _safe_float(item.get("density_ped_m2")),
            "mean_speed_mps": _safe_float(item.get("mean_speed_mps")),
            "mean_speed_px_s": speed_px_s,
            "union_coverage": union_cov if union_cov is not None else sum_cov,
            "sum_coverage": sum_cov,
            "flow_order_param": _safe_float(item.get("flow_order_param")),
            "stagnant_ratio": _safe_float(item.get("stagnant_ratio")),
            "counterflow_ratio": _safe_float(item.get("counterflow_ratio")),
            "regions": regions,
            "indicators": [_entry_dict(i) for i in (item.get("indicators") or [])],
            "fresh": True,
            "observed_interval_s": None,
        })
    return rows, fps, sample_rate


def _normalize_live_rows(session_meta: dict[str, Any], raw_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], float, int]:
    meta = session_meta.get("metadata") or {}
    cfg = session_meta.get("config") or {}
    fps = _safe_float(meta.get("source_fps")) or 25.0
    if fps <= 0:
        fps = 25.0
    sample_rate = max(1, _safe_int(cfg.get("interval")) or 1)

    counting_mode = str(cfg.get("counting_mode") or "discrete_tracking")

    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_rows):
        regions = [_entry_dict(r) for r in (raw.get("regions") or [])]
        reg0 = regions[0] if regions else {}
        win = _entry_dict(raw.get("window"))
        union_cov = _safe_float(reg0.get("bbox_union_coverage_proxy"))
        sum_cov = _safe_float(reg0.get("bbox_coverage_proxy"))
        rows.append({
            "sample_index": idx,
            "frame_index": idx,
            "source_frame_index": _safe_int(raw.get("source_frame_index")) or (idx + 1),
            "timestamp_s": _safe_float(raw.get("timestamp_s")) or float(idx),
            "status": "AVAILABLE" if raw.get("valid", True) else "UNAVAILABLE",
            "selected_count": _selected_count(raw, counting_mode),
            "raw_detections": _safe_int(raw.get("pedestrian_count")),
            "active_tracks": _safe_int(raw.get("active_tracks")),
            "unique_identities": None,
            "density_map_count": _safe_float(raw.get("density_map_count")),
            "estimation_method": str(cfg.get("counting_mode") or "discrete_tracking").upper(),
            "density_mode": str(raw.get("density_mode") or meta.get("calibration") or "IMAGE_PROXY"),
            "density_ped_m2": _safe_float(raw.get("physical_density_m2")),
            "mean_speed_mps": None,
            "mean_speed_px_s": _safe_float(reg0.get("mean_speed_px_s")),
            "union_coverage": union_cov if union_cov is not None else sum_cov,
            "sum_coverage": sum_cov,
            "flow_order_param": _safe_float(win.get("mean_flow_order_param")),
            "stagnant_ratio": _safe_float(win.get("mean_stagnant_ratio")),
            "counterflow_ratio": _safe_float(win.get("mean_counterflow_ratio")),
            "regions": regions,
            "indicators": [_entry_dict(i) for i in (raw.get("indicators") or [])],
            "fresh": bool(raw.get("fresh", True)),
            "observed_interval_s": _safe_float(raw.get("observed_interval_s")),
        })
    return rows, fps, sample_rate


def _step_analysis(rows: list[dict[str, Any]], fps: float, sample_rate: int) -> tuple[float, list[float], int]:
    nominal_dt = float(sample_rate) / max(1e-6, fps)
    deltas = [
        rows[i]["timestamp_s"] - rows[i - 1]["timestamp_s"]
        for i in range(1, len(rows))
        if rows[i]["timestamp_s"] > rows[i - 1]["timestamp_s"]
    ]
    if deltas:
        nominal_dt = max(1e-3, float(median(deltas)))

    weights: list[float] = []
    gaps = 0
    for i, row in enumerate(rows):
        if i + 1 < len(rows):
            dt = max(0.0, rows[i + 1]["timestamp_s"] - row["timestamp_s"])
            if dt > 1.8 * nominal_dt:
                gaps += 1
            weights.append(min(dt if dt > 0 else nominal_dt, 2.0 * nominal_dt))
        else:
            weights.append(nominal_dt)
        obs_gap = row.get("observed_interval_s")
        if i > 0 and obs_gap is not None and obs_gap > 1.8 * nominal_dt:
            gaps += 1
    return nominal_dt, weights, gaps


def _weighted_mean(values: list[float | None], weights: list[float]) -> float | None:
    num = 0.0
    den = 0.0
    for val, w in zip(values, weights):
        if val is not None:
            num += val * w
            den += w
    return round(num / den, 4) if den > 0 else None


def _explain_normalized_frame(
    rows: list[dict[str, Any]],
    sample_index: int,
    nominal_dt: float,
    is_calibrated: bool,
    counting_mode: str,
) -> FrameExplanation:
    if not rows:
        raise IndexError("Timeline contains no frames to explain.")
    idx = max(0, min(sample_index, len(rows) - 1))
    cur = rows[idx]
    prev = rows[idx - 1] if idx > 0 else None

    src_frame = cur["source_frame_index"]
    ts = float(cur["timestamp_s"])
    sel = cur["selected_count"]
    raw = cur["raw_detections"]
    tracks = cur["active_tracks"]
    union_cov = cur["union_coverage"]
    stag = cur["stagnant_ratio"]
    cflow = cur["counterflow_ratio"]
    order = cur["flow_order_param"]
    speed_px = cur["mean_speed_px_s"]
    speed_mps = cur["mean_speed_mps"]
    density_map = cur["density_map_count"]
    inds = _indicator_map(cur)

    # 1. Temporal sufficiency and gap classification
    insufficient_ind_count = sum(1 for ind in inds.values() if ind.get("state") in _UNAVAILABLE_STATES)
    if cur["status"] == "EMPTY_SCENE" or (sel == 0 and (raw or 0) == 0 and (tracks or 0) == 0):
        temporal_suff = "EMPTY_SCENE"
    elif cur["status"] in {"UNAVAILABLE", "DETECTOR_ERROR", "MODEL_ERROR"}:
        temporal_suff = "UNAVAILABLE"
    elif cur["status"] == "INSUFFICIENT_DATA" or (order is None and stag is None) or insufficient_ind_count >= 3:
        temporal_suff = "WARMUP_OR_GAP"
    else:
        temporal_suff = "SUFFICIENT"

    dt_prev = (ts - prev["timestamp_s"]) if prev else None
    has_gap = dt_prev is not None and dt_prev > 1.8 * nominal_dt
    sampling_note = (
        f"Sample #{idx + 1} of {len(rows)} (source frame #{src_frame} at {ts:.2f}s; nominal cadence {nominal_dt:.2f}s/sample)."
    )
    if has_gap and dt_prev is not None:
        sampling_note += f" Sampling gap detected: +{dt_prev:.2f}s since previous observation (exceeds nominal {nominal_dt:.2f}s)."
    if not cur.get("fresh", True):
        sampling_note += " Marked STALE relative to freshness threshold."

    # 2. Citations (only traceable non-null numbers)
    citations: list[MeasurementCitation] = [
        MeasurementCitation(
            metric="selected_headcount",
            value=str(sel),
            unit=f"pedestrians ({cur['estimation_method'].lower()})",
        )
    ]
    if raw is not None:
        citations.append(MeasurementCitation(metric="raw_detections", value=str(raw), unit="boxes"))
    if tracks is not None:
        citations.append(MeasurementCitation(metric="active_tracks", value=str(tracks), unit="tracks"))
    if density_map is not None:
        citations.append(MeasurementCitation(metric="density_map_count", value=f"{density_map:.1f}", unit="CSRNet integral"))
    if union_cov is not None:
        citations.append(MeasurementCitation(metric="bbox_union_coverage", value=f"{union_cov * 100:.1f}", unit="% image area"))
    if stag is not None:
        citations.append(MeasurementCitation(metric="stagnant_ratio", value=f"{stag * 100:.1f}", unit="% slow/stopped"))
    if cflow is not None:
        citations.append(MeasurementCitation(metric="counterflow_ratio", value=f"{cflow * 100:.1f}", unit="% opposing"))
    if order is not None:
        citations.append(MeasurementCitation(metric="flow_order_param", value=f"{order:.2f}", unit="0-1 alignment"))
    if is_calibrated and speed_mps is not None:
        citations.append(MeasurementCitation(metric="mean_speed_mps", value=f"{speed_mps:.2f}", unit="m/s"))
    elif speed_px is not None:
        citations.append(MeasurementCitation(metric="mean_speed_px_s", value=f"{speed_px:.1f}", unit="px/s (image proxy)"))

    # 3. What is happening
    active_alerts = [
        ind for ind in inds.values() if ind.get("state") in {"ELEVATED", "HIGH", "CRITICAL"}
    ]
    active_alerts.sort(key=lambda item: _ALERT_RANK.get(str(item.get("state")), 0), reverse=True)

    if temporal_suff == "EMPTY_SCENE":
        what_happening = f"No pedestrians were detected in source frame #{src_frame} ({ts:.2f}s)."
    elif temporal_suff == "UNAVAILABLE":
        what_happening = f"Measurements for source frame #{src_frame} ({ts:.2f}s) are unavailable due to status '{cur['status']}'."
    else:
        count_phrase = f"Estimated crowd headcount is {sel} pedestrians"
        if tracks is not None and raw is not None and sel != tracks:
            count_phrase += f" ({tracks} tracked identities, {raw} raw YOLO boxes)"
        elif tracks is not None:
            count_phrase += f" across {tracks} active tracked identities"
        flow_bits: list[str] = []
        if stag is not None:
            if stag >= 0.65:
                flow_bits.append(f"mostly stationary/slow movement ({stag * 100:.0f}% below 5 px/s)")
            elif stag >= 0.35:
                flow_bits.append(f"mixed moving and stationary pedestrians ({stag * 100:.0f}% slow)")
            else:
                flow_bits.append(f"predominantly moving flow ({(1.0 - stag) * 100:.0f}% above stagnation cutoff)")
        if order is not None:
            if order >= 0.70:
                flow_bits.append(f"aligned direction (order {order:.2f})")
            elif order < 0.35:
                flow_bits.append(f"multidirectional or opposing movement (order {order:.2f})")
        if active_alerts:
            top = active_alerts[0]
            flow_bits.append(f"with {top.get('name')} at {top.get('state')}")
        what_happening = count_phrase + (": " + ", ".join(flow_bits) + "." if flow_bits else ".")

    # 4. What changed vs preceding observations
    if prev is None:
        what_changed = "This is the initial sampled observation; baseline comparisons begin with subsequent samples."
    else:
        delta_count = sel - prev["selected_count"]
        parts: list[str] = []
        if delta_count == 0:
            parts.append("headcount remained unchanged")
        elif delta_count > 0:
            parts.append(f"estimated headcount rose by +{delta_count} ({prev['selected_count']} -> {sel})")
        else:
            parts.append(f"estimated headcount decreased by {delta_count} ({prev['selected_count']} -> {sel})")
        if stag is not None and prev["stagnant_ratio"] is not None:
            dstag = (stag - prev["stagnant_ratio"]) * 100.0
            if abs(dstag) >= 5.0:
                parts.append(f"slow fraction {'increased' if dstag > 0 else 'fell'} by {abs(dstag):.1f} pp")
        if union_cov is not None and prev["union_coverage"] is not None:
            dcov = (union_cov - prev["union_coverage"]) * 100.0
            if abs(dcov) >= 2.0:
                parts.append(f"bounding-box coverage shifted {dcov:+.1f} pp")
        prev_alerts = {
            k for k, v in _indicator_map(prev).items() if v.get("state") in {"ELEVATED", "HIGH", "CRITICAL"}
        }
        cur_alerts = {k for k in active_alerts_ids(active_alerts)}
        entered = cur_alerts - prev_alerts
        cleared = prev_alerts - cur_alerts
        if entered:
            names = [inds[k].get("name", k) for k in sorted(entered)]
            parts.append(f"newly elevated: {', '.join(names)}")
        if cleared:
            names = [str(_indicator_map(prev)[k].get("name", k)) for k in sorted(cleared)]
            parts.append(f"cleared to baseline: {', '.join(names)}")
        what_changed = "Compared with the prior sample: " + "; ".join(parts) + "."

    # 5. Why it matters & caveats
    if temporal_suff == "EMPTY_SCENE":
        why_matters = "Confirms clear passage at this timestamp with zero observed pedestrian occupancy."
    elif temporal_suff == "WARMUP_OR_GAP":
        why_matters = (
            "Temporal indicators require filled sliding-window velocity history before interpreting accumulation, slowdown, or instability."
        )
    elif active_alerts:
        top_names = ", ".join(str(item.get("name")) for item in active_alerts[:3])
        why_matters = (
            f"Co-occurring elevated readings ({top_names}) identify a period worth reviewing visually in the video to verify whether crowding reflects normal intersection waiting/bidirectional traffic or localized slowing."
        )
    else:
        why_matters = "All active indicators remain at baseline without persistent spatial concentration or widespread slowdown."

    limitations: list[str] = []
    if not is_calibrated:
        limitations.append("Mode A uncalibrated camera: coverage and speed reflect pixel space rather than physical m² or m/s.")
    if temporal_suff == "WARMUP_OR_GAP":
        limitations.append("Temporal window incomplete (warmup frames or recent observation gap); uncomputed indicators are marked unavailable rather than zero.")
    if counting_mode in {"hybrid", "standalone_density"} and density_map is None:
        limitations.append("CSRNet density map integral unavailable on this frame; fell back to discrete detector/tracker counts.")
    if sel >= 45:
        limitations.append("Dense-crowd occlusion can cause YOLOv8s to undercount occluded pedestrians and bias mean speed upward toward unobstructed movers.")
    for alert in active_alerts[:2]:
        meta = _INDICATOR_META.get(str(alert.get("indicator_id")))
        if meta:
            limitations.append(meta[1])
    tensions = _detect_indicator_contradictions(
        inds,
        stagnant_ratio=stag,
        flow_order=order,
        raw_detections=raw,
        prev_raw=prev["raw_detections"] if prev else None,
    )
    for tension in tensions:
        if tension not in limitations:
            limitations.append(tension)
    if not limitations:
        limitations.append("Heuristic indicators remain UNVALIDATED against independent human consensus labels.")

    regime_note = (
        "Mode B PHYSICAL calibration active."
        if is_calibrated
        else "Mode A IMAGE_PROXY active (uncalibrated camera; physical crowd density/pressure disabled)."
    )

    epistemic = [
        EpistemicStatement(category="measured_fact", statement=what_happening),
        EpistemicStatement(category="supported_interpretation", statement=why_matters),
        EpistemicStatement(
            category="possible_cause",
            statement=(
                "Possible explanations include voluntary queuing, bidirectional corridor crossing, or localized flow constriction; optical inspection of the frame is needed to confirm."
                if active_alerts or (stag is not None and stag >= 0.4)
                else "Observed counts and velocities match routine scene passage."
            ),
        ),
        EpistemicStatement(category="unknown", statement=limitations[0]),
    ]

    return FrameExplanation(
        frame_index=cur["frame_index"],
        source_frame_index=src_frame,
        timestamp_s=round(ts, 3),
        what_happening=what_happening,
        what_changed=what_changed,
        supporting_measurements=citations,
        why_it_matters=why_matters,
        limitations=limitations,
        sampling_note=sampling_note,
        temporal_sufficiency=temporal_suff,
        regime_note=regime_note,
        epistemic_statements=epistemic,
    )


def active_alerts_ids(alerts: list[dict[str, Any]]) -> list[str]:
    """Return non-empty indicator IDs for an alert subset."""
    return [str(item.get("indicator_id")) for item in alerts if item.get("indicator_id")]


def _build_episodes(
    rows: list[dict[str, Any]],
    validation_records: Mapping[str, Any],
) -> list[TemporalEpisode]:
    if not rows:
        return []
    series: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        for ind in row.get("indicators") or []:
            iid = str(ind.get("indicator_id") or "")
            rid = str(ind.get("region_id") or "global_scene")
            if iid:
                series[(iid, rid)].append((idx, ind))

    episodes: list[TemporalEpisode] = []
    ep_counter = 1
    for (iid, rid), items in sorted(series.items()):
        active: list[tuple[int, dict[str, Any]]] = []
        gap_tolerance = 1
        misses = 0

        def flush(segment: list[tuple[int, dict[str, Any]]], end_recovered: bool, rec_s: float | None) -> None:
            nonlocal ep_counter
            if not segment:
                return
            if len(segment) < 2 and len(rows) >= 5:
                return
            first_idx, first_ind = segment[0]
            last_idx, _ = segment[-1]
            peak_idx, peak_ind = max(
                segment,
                key=lambda pair: (
                    _ALERT_RANK.get(str(pair[1].get("state", "NORMAL")), 0),
                    _safe_float(pair[1].get("value")) or 0.0,
                ),
            )
            onset_row = rows[first_idx]
            peak_row = rows[peak_idx]
            end_row = rows[last_idx]
            onset_s = float(onset_row["timestamp_s"])
            end_s = float(end_row["timestamp_s"])
            rec = validation_records.get(iid)
            category, default_caveat = _INDICATOR_META.get(
                iid, ("Crowd Behaviour", "Heuristic indicator without independent human validation.")
            )
            evidence_level = (
                rec.evidence_level.value
                if rec is not None
                else str((peak_ind.get("metadata") or {}).get("evidence_level") or "IMPLEMENTATION_VERIFIED")
            )
            val_status = str(peak_ind.get("validation_status") or "UNVALIDATED_EXPERIMENTAL_HEURISTIC")
            peak_val = round(_safe_float(peak_ind.get("value")) or 0.0, 3)
            unit = str(peak_ind.get("unit") or "")
            peak_state = str(peak_ind.get("state") or "ELEVATED")
            name = str(peak_ind.get("name") or iid)
            dur = max(0.0, round(end_s - onset_s, 2))
            summary = (
                f"{name} reached {peak_state} ({peak_val} {unit}) in {rid} for {dur:.1f}s "
                f"across {len(segment)} observations ({onset_s:.1f}s–{end_s:.1f}s)"
                + (f", returning to baseline at {rec_s:.1f}s." if end_recovered and rec_s is not None else " and persisted through clip end.")
            )
            episodes.append(
                TemporalEpisode(
                    episode_id=f"EP-{ep_counter:03d}",
                    indicator_id=iid,
                    indicator_name=name,
                    category=category,
                    peak_state=peak_state,
                    onset_frame=onset_row["source_frame_index"],
                    onset_sample_index=first_idx,
                    onset_s=round(onset_s, 2),
                    peak_frame=peak_row["source_frame_index"],
                    peak_sample_index=peak_idx,
                    peak_s=round(float(peak_row["timestamp_s"]), 2),
                    end_frame=end_row["source_frame_index"],
                    end_sample_index=last_idx,
                    end_s=round(end_s, 2),
                    duration_s=dur,
                    recovered=end_recovered,
                    recovery_s=round(rec_s, 2) if rec_s is not None else None,
                    peak_value=peak_val,
                    unit=unit,
                    affected_regions=[rid],
                    supporting_observations=len(segment),
                    validation_status=val_status,
                    evidence_level=evidence_level,
                    summary=summary,
                    caveat=default_caveat,
                )
            )
            ep_counter += 1

        for sample_idx, ind in items:
            state = str(ind.get("state") or "NORMAL")
            if state in {"ELEVATED", "HIGH", "CRITICAL"}:
                active.append((sample_idx, ind))
                misses = 0
            elif active:
                if misses < gap_tolerance and state == "NORMAL":
                    misses += 1
                else:
                    rec_s = float(rows[sample_idx]["timestamp_s"]) if state == "NORMAL" else None
                    flush(active, state == "NORMAL", rec_s)
                    active = []
                    misses = 0
        if active:
            flush(active, False, None)

    episodes.sort(key=lambda ep: (-_ALERT_RANK.get(ep.peak_state, 0), ep.onset_s, -ep.duration_s))
    return episodes


def _zone_label(row: int, col: int, n_rows: int, n_cols: int) -> str:
    vert = "Upper" if row == 0 else ("Lower" if row == n_rows - 1 else "Middle")
    horz = "Left" if col < n_cols // 3 else ("Right" if col >= (2 * n_cols) // 3 else "Center")
    return f"{vert}-{horz}"


def _build_spatial_analysis(
    rows: list[dict[str, Any]],
    mot_predictions: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
    fps: float,
    sample_rate: int,
    virtual_lines: Sequence[Mapping[str, Any]],
    is_calibrated: bool,
) -> SpatialAnalysisSummary:
    reg_acc: dict[str, dict[str, Any]] = {}
    for row in rows:
        for reg in row.get("regions") or []:
            rid = str(reg.get("region_id") or "global_scene")
            bucket = reg_acc.setdefault(
                rid,
                {
                    "region_id": rid,
                    "region_name": str(reg.get("region_name") or rid),
                    "counts": [],
                    "covs": [],
                    "stags": [],
                    "speeds": [],
                },
            )
            bucket["counts"].append(_safe_int(reg.get("pedestrian_count")) or 0)
            cov = _safe_float(reg.get("bbox_union_coverage_proxy")) or _safe_float(reg.get("bbox_coverage_proxy"))
            if cov is not None:
                bucket["covs"].append(cov)
            stag = _safe_float(reg.get("stagnant_ratio"))
            if stag is not None:
                bucket["stags"].append(stag)
            spd = _safe_float(reg.get("mean_speed_px_s"))
            if spd is not None:
                bucket["speeds"].append(spd)

    region_summaries = [
        {
            "region_id": rid,
            "region_name": data["region_name"],
            "mean_count": round(sum(data["counts"]) / max(1, len(data["counts"])), 1),
            "peak_count": max(data["counts"], default=0),
            "peak_union_coverage_pct": round(max(data["covs"], default=0.0) * 100.0, 1),
            "mean_stagnant_pct": round(sum(data["stags"]) / len(data["stags"]) * 100.0, 1) if data["stags"] else None,
            "mean_speed_px_s": round(sum(data["speeds"]) / len(data["speeds"]), 1) if data["speeds"] else None,
        }
        for rid, data in reg_acc.items()
    ]

    vlines = [_entry_dict(v) for v in virtual_lines]
    n_rows, n_cols = 4, 6
    coord_regime = "PHYSICAL" if is_calibrated else "IMAGE_PROXY"

    if not mot_predictions or width <= 0 or height <= 0:
        findings = [
            "Region-level summary computed without per-track spatial grid (MOT coordinates unavailable or standalone density mode)."
        ]
        if region_summaries:
            r0 = region_summaries[0]
            findings.append(
                f"{r0['region_name']} peaked at {r0['peak_count']} tracked entities and {r0['peak_union_coverage_pct']:.1f}% union box coverage."
            )
        return SpatialAnalysisSummary(
            available=bool(region_summaries),
            coordinate_regime=coord_regime,
            dominant_flow_description="Per-track spatial flow vectors require tracked bounding boxes.",
            region_summaries=region_summaries,
            virtual_lines=vlines,
            findings=findings,
            limitations=[
                "Directional flow map requires MOT bounding-box trajectories.",
                "Spatial summaries in Mode A reflect pixel coordinates rather than metric ground areas.",
            ],
        )

    frame_set: set[int] = set()
    cell_frame_counts: dict[tuple[int, int, int], int] = defaultdict(int)
    track_history: dict[int, list[tuple[int, float, float]]] = defaultdict(list)

    for pred in mot_predictions:
        f = _safe_int(pred.get("frame"))
        tid = _safe_int(pred.get("track_id"))
        x = _safe_float(pred.get("x"))
        y = _safe_float(pred.get("y"))
        w = _safe_float(pred.get("w"))
        h = _safe_float(pred.get("h"))
        if None in (f, tid, x, y, w, h):
            continue
        assert f is not None and tid is not None and x is not None and y is not None and w is not None and h is not None
        cx = max(0.0, min(float(width) - 1e-3, x + 0.5 * w))
        cy = max(0.0, min(float(height) - 1e-3, y + h))
        col = min(n_cols - 1, max(0, int((cx / float(width)) * n_cols)))
        row_i = min(n_rows - 1, max(0, int((cy / float(height)) * n_rows)))
        frame_set.add(f)
        cell_frame_counts[(f, row_i, col)] += 1
        track_history[tid].append((f, cx, cy))

    total_frames = max(1, len(frame_set))
    cell_totals: dict[tuple[int, int], list[int]] = defaultdict(list)
    for (_, row_i, col), cnt in cell_frame_counts.items():
        cell_totals[(row_i, col)].append(cnt)

    cell_dx: dict[tuple[int, int], list[float]] = defaultdict(list)
    cell_dy: dict[tuple[int, int], list[float]] = defaultdict(list)
    global_dx: list[float] = []
    global_dy: list[float] = []
    for pts in track_history.values():
        pts.sort(key=lambda item: item[0])
        for i in range(1, len(pts)):
            f0, x0, y0 = pts[i - 1]
            f1, x1, y1 = pts[i]
            df = f1 - f0
            if df <= 0 or df > max(2, sample_rate * 2):
                continue
            dt = float(df) / max(1e-6, fps)
            vx = (x1 - x0) / dt
            vy = (y1 - y0) / dt
            col = min(n_cols - 1, max(0, int((x1 / float(width)) * n_cols)))
            row_i = min(n_rows - 1, max(0, int((y1 / float(height)) * n_rows)))
            cell_dx[(row_i, col)].append(vx)
            cell_dy[(row_i, col)].append(vy)
            global_dx.append(vx)
            global_dy.append(vy)

    cells: list[SpatialCellSummary] = []
    for row_i in range(n_rows):
        for col in range(n_cols):
            counts = cell_totals.get((row_i, col), [])
            mean_occ = round(sum(counts) / float(total_frames), 2)
            peak_occ = max(counts, default=0)
            vxs = cell_dx.get((row_i, col), [])
            vys = cell_dy.get((row_i, col), [])
            mdx = round(sum(vxs) / len(vxs), 1) if vxs else None
            mdy = round(sum(vys) / len(vys), 1) if vys else None
            mspd = (
                round(math.hypot(sum(vxs) / len(vxs), sum(vys) / len(vys)), 1)
                if vxs and vys
                else None
            )
            cells.append(
                SpatialCellSummary(
                    row=row_i,
                    col=col,
                    label=f"{_zone_label(row_i, col, n_rows, n_cols)} (R{row_i + 1},C{col + 1})",
                    mean_occupancy=mean_occ,
                    peak_occupancy=peak_occ,
                    mean_dx_px_s=mdx,
                    mean_dy_px_s=mdy,
                    mean_speed_px_s=mspd,
                    sample_vectors=len(vxs),
                )
            )

    ranked_cells = sorted(cells, key=lambda c: (c.mean_occupancy, c.peak_occupancy), reverse=True)
    hotspots = [
        f"{c.label}: avg {c.mean_occupancy:.2f} tracks/frame, peak {c.peak_occupancy}"
        for c in ranked_cells[:3]
        if c.peak_occupancy > 0
    ]

    if global_dx and global_dy:
        gx = sum(global_dx) / len(global_dx)
        gy = sum(global_dy) / len(global_dy)
        net_mag = math.hypot(gx, gy)
        speeds = [math.hypot(x, y) for x, y in zip(global_dx, global_dy)]
        mean_mag = sum(speeds) / len(speeds) if speeds else 0.0
        if net_mag < max(3.0, 0.2 * mean_mag):
            flow_desc = "Balanced multi-directional or bidirectional flow (low net vector alignment across frame grid)."
        else:
            horiz = "east/right" if gx > 3.0 else ("west/left" if gx < -3.0 else "neutral")
            vert = "south/foreground" if gy > 3.0 else ("north/background" if gy < -3.0 else "neutral")
            flow_desc = f"Net trajectory drift leans {horiz} ({gx:+.1f} px/s) and {vert} ({gy:+.1f} px/s) across {len(global_dx)} track steps."
    else:
        flow_desc = "Insufficient consecutive track steps to summarize directional flow."

    findings: list[str] = []
    if hotspots:
        findings.append(f"Highest persistent spatial concentration observed in {hotspots[0]}.")
    else:
        findings.append("No concentrated spatial hotspots observed across the video grid.")
    findings.append(flow_desc)
    if vlines:
        line_notes = [f"{v.get('line_name', 'Line')}: {v.get('in_count', 0)} in / {v.get('out_count', 0)} out" for v in vlines[:2]]
        findings.append("Virtual crossing totals: " + "; ".join(line_notes) + ".")

    return SpatialAnalysisSummary(
        available=True,
        grid_rows=n_rows,
        grid_cols=n_cols,
        coordinate_regime=coord_regime,
        cells=cells,
        hotspots=hotspots,
        dominant_flow_description=flow_desc,
        region_summaries=region_summaries,
        virtual_lines=vlines,
        findings=findings,
        limitations=[
            "Grid heatmaps project 2D bbox bottom-center footpoints; oblique foreground objects span larger pixel cells.",
            "Occlusion in dense clusters causes spatial under-reporting where tracks are missed."
            if any(r["selected_count"] >= 45 for r in rows)
            else "Mode A coordinates are uncalibrated pixel regions unless planar homography is supplied.",
        ],
    )


def _summarize_chart(
    chart_id: str,
    title: str,
    unit: str,
    rows: list[dict[str, Any]],
    weights: list[float],
    values: list[float | None],
    interpretation_fn: Any,
    limitation: str,
    unavailable_reason: str | None = None,
) -> ChartSeriesInsight:
    valid_pairs = [(idx, v) for idx, v in enumerate(values) if v is not None]
    missing = len(values) - len(valid_pairs)
    if not valid_pairs:
        return ChartSeriesInsight(
            chart_id=chart_id,
            title=title,
            unit=unit,
            supported=False,
            unavailable_reason=unavailable_reason or "No valid measurements recorded in this artifact.",
            valid_points=0,
            missing_points=len(values),
            interpretation=unavailable_reason or f"{title} is unavailable for this run.",
            limitation=limitation,
        )
    peak_idx, peak_val = max(valid_pairs, key=lambda pair: pair[1])
    min_val = min(v for _, v in valid_pairs)
    mean_val = _weighted_mean(values, weights)
    peak_row = rows[peak_idx]
    return ChartSeriesInsight(
        chart_id=chart_id,
        title=title,
        unit=unit,
        supported=True,
        valid_points=len(valid_pairs),
        missing_points=missing,
        min_value=round(min_val, 3),
        mean_value=round(mean_val, 3) if mean_val is not None else None,
        peak_value=round(peak_val, 3),
        peak_s=round(float(peak_row["timestamp_s"]), 2),
        peak_frame=peak_row["source_frame_index"],
        interpretation=interpretation_fn(min_val, mean_val or 0.0, peak_val, peak_row, missing),
        limitation=limitation,
    )


def _build_chart_insights(
    rows: list[dict[str, Any]],
    weights: list[float],
    counting_mode: str,
    is_calibrated: bool,
) -> list[ChartSeriesInsight]:
    def ind_values(iid: str) -> list[float | None]:
        out: list[float | None] = []
        for r in rows:
            ind = _indicator_map(r).get(iid)
            if ind and ind.get("state") not in _UNAVAILABLE_STATES:
                out.append(_safe_float(ind.get("value")))
            else:
                out.append(None)
        return out

    charts = [
        _summarize_chart(
            "estimated_count",
            "Estimated Crowd Headcount",
            "pedestrians",
            rows,
            weights,
            [float(r["selected_count"]) for r in rows],
            lambda mn, mean, pk, pr, _m: (
                f"Estimated simultaneous headcount averaged {mean:.1f} and peaked at {pk:.0f} on frame #{pr['source_frame_index']} ({pr['timestamp_s']:.2f}s)."
            ),
            "Represents simultaneous frame headcount in camera FOV, NOT total unique individuals crossing the video.",
        ),
        _summarize_chart(
            "occupancy_accumulation",
            "Spatial Union Coverage & Accumulation",
            "% image area",
            rows,
            weights,
            [r["union_coverage"] * 100.0 if r["union_coverage"] is not None else None for r in rows],
            lambda _mn, mean, pk, pr, miss: (
                f"Bounding-box union footprint averaged {mean:.1f}% and peaked at {pk:.1f}% on frame #{pr['source_frame_index']} ({miss} gaps preserved)."
            ),
            "Image-space bounding-box union overestimates true body silhouette area and cannot measure physical ped/m² without Mode B calibration.",
        ),
        _summarize_chart(
            "movement_speed",
            "Mean Pedestrian Speed",
            "m/s" if is_calibrated else "px/s",
            rows,
            weights,
            [
                r["mean_speed_mps"] if is_calibrated else r["mean_speed_px_s"]
                for r in rows
            ],
            lambda mn, mean, pk, pr, _m: (
                f"Measured speed averaged {mean:.2f} {'m/s' if is_calibrated else 'px/s'} and peaked at {pk:.2f} on frame #{pr['source_frame_index']}."
            ),
            (
                "Calibrated Mode B ground-plane speed assumes flat walkway geometry."
                if is_calibrated
                else "Uncalibrated Mode A pixel speed varies with distance from the camera."
            ),
            unavailable_reason="Speed telemetry unavailable (standalone density mode or legacy artifact without track kinematics).",
        ),
        _summarize_chart(
            "counterflow_disorder",
            "Counterflow & Directional Disorder",
            "ratio (0-1)",
            rows,
            weights,
            ind_values("IND_DIVERGENCE"),
            lambda _mn, mean, pk, pr, miss: (
                f"Directional disorder averaged {mean:.2f} (peaking at {pk:.2f} at {pr['timestamp_s']:.2f}s); {miss} warmup/gap samples omitted as gaps."
            ),
            "Polar order metric treats steady bidirectional opposing streams as high disorder; check spatial vectors before flagging turbulence.",
            unavailable_reason="Directional metrics require at least two tracked velocity samples beyond warmup.",
        ),
        _summarize_chart(
            "concentration_slowdown",
            "Concentration & Slowdown Index",
            "index (0-1)",
            rows,
            weights,
            ind_values("IND_BOTTLENECK"),
            lambda _mn, mean, pk, pr, _m: (
                f"Visual concentration-slowdown product averaged {mean:.2f} and reached {pk:.2f} at frame #{pr['source_frame_index']}."
            ),
            "Measures visual overlap x slow fraction without confirming physical walls or chokepoint geometry.",
            unavailable_reason="Requires combined union coverage and valid velocity stagnation history.",
        ),
        _summarize_chart(
            "instability_congestion",
            "Flow Instability & Composite Congestion (Experimental)",
            "score (0-1)",
            rows,
            weights,
            ind_values("IND_COMBINED_CONGESTION"),
            lambda _mn, mean, pk, pr, _m: (
                f"Experimental composite heuristic averaged {mean:.2f} (peak {pk:.2f} at {pr['timestamp_s']:.2f}s)."
            ),
            "EXPERIMENTAL HEURISTIC (32.79% M6 precision): unweighted/linear indicator blend pending independent human annotations.",
            unavailable_reason="Composite score unavailable during warmup or in density-only artifacts.",
        ),
        _summarize_chart(
            "sufficiency_gaps",
            "Observation Data Sufficiency",
            "% valid indicators",
            rows,
            weights,
            [
                (
                    100.0
                    * sum(1 for i in _indicator_map(r).values() if i.get("state") not in _UNAVAILABLE_STATES)
                    / max(1, len(_indicator_map(r)))
                )
                if _indicator_map(r)
                else (100.0 if r["status"] in {"AVAILABLE", "EMPTY_SCENE"} else 0.0)
                for r in rows
            ],
            lambda mn, mean, _pk, _pr, _m: (
                f"Indicator sufficiency averaged {mean:.1f}% across frames (minimum {mn:.1f}% during warmup/gaps)."
            ),
            "Measures whether required input telemetry and temporal windows existed, NOT statistical prediction accuracy.",
        ),
    ]
    if counting_mode == "standalone_density":
        charts[2] = ChartSeriesInsight(
            chart_id="movement_speed",
            title="Mean Pedestrian Speed",
            unit="px/s",
            supported=False,
            unavailable_reason="Hidden in standalone_density mode because CSRNet estimates static headcount without per-object trajectories.",
            interpretation="Speed chart is omitted because standalone CSRNet produces density maps without frame-to-frame identities.",
            limitation="Switch to discrete_tracking or hybrid mode to evaluate pedestrian speeds.",
        )
    return charts


def _assemble_report(
    artifact_id: str,
    source_type: str,
    source_metadata: dict[str, Any],
    analysis_configuration: dict[str, Any],
    rows: list[dict[str, Any]],
    fps: float,
    sample_rate: int,
    mot_predictions: Sequence[Mapping[str, Any]],
    virtual_lines: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
    is_calibrated: bool,
    counting_mode: str,
) -> CombinedDiagnosticReport:
    nominal_dt, weights, gaps = _step_analysis(rows, fps, sample_rate)
    expected_duration = _safe_float(source_metadata.get("duration_seconds")) or (rows[-1]["timestamp_s"] if rows else 0.0)
    observed_span = max(0.0, rows[-1]["timestamp_s"] - rows[0]["timestamp_s"]) if len(rows) > 1 else 0.0

    insufficient_frames = sum(1 for r in rows if r["status"] == "INSUFFICIENT_DATA" or (r["flow_order_param"] is None and r["stagnant_ratio"] is None))
    empty_frames = sum(1 for r in rows if r["selected_count"] == 0 and (r["raw_detections"] or 0) == 0 and (r["active_tracks"] or 0) == 0)

    sel_vals = [float(r["selected_count"]) for r in rows]
    mean_sel = _weighted_mean(sel_vals, weights) or 0.0
    if rows:
        peak_sel_idx = max(range(len(rows)), key=lambda i: rows[i]["selected_count"])
        peak_sel = rows[peak_sel_idx]["selected_count"]
        peak_sel_frame = rows[peak_sel_idx]["source_frame_index"]
        peak_sel_s = round(float(rows[peak_sel_idx]["timestamp_s"]), 2)
    else:
        peak_sel_idx, peak_sel, peak_sel_frame, peak_sel_s = 0, 0, None, None

    raw_vals = [float(r["raw_detections"]) if r["raw_detections"] is not None else None for r in rows]
    trk_vals = [float(r["active_tracks"]) if r["active_tracks"] is not None else None for r in rows]
    dmap_vals = [r["density_map_count"] for r in rows]
    uniq_vals = [r["unique_identities"] for r in rows if r["unique_identities"] is not None]
    cov_vals = [r["union_coverage"] * 100.0 if r["union_coverage"] is not None else None for r in rows]
    stag_vals = [r["stagnant_ratio"] * 100.0 if r["stagnant_ratio"] is not None else None for r in rows]
    cflow_vals = [r["counterflow_ratio"] * 100.0 if r["counterflow_ratio"] is not None else None for r in rows]
    ord_vals = [r["flow_order_param"] for r in rows]
    spd_px_vals = [r["mean_speed_px_s"] for r in rows]
    spd_mps_vals = [r["mean_speed_mps"] if is_calibrated else None for r in rows]
    dens_vals = [r["density_ped_m2"] if is_calibrated else None for r in rows]

    cum_unique = max(uniq_vals) if uniq_vals else None
    peak_raw = max((int(v) for v in raw_vals if v is not None), default=None)
    peak_trk = max((int(v) for v in trk_vals if v is not None), default=None)

    quant = QuantitativeFindings(
        analyzed_frames=len(rows),
        expected_duration_s=round(float(expected_duration), 2),
        observed_span_s=round(float(observed_span), 2),
        sampling_gaps=gaps,
        insufficient_frames=insufficient_frames,
        empty_frames=empty_frames,
        counting_mode=counting_mode,
        calibration_mode="PHYSICAL" if is_calibrated else "IMAGE_PROXY",
        mean_selected_headcount=round(mean_sel, 2),
        peak_selected_headcount=peak_sel,
        peak_selected_frame=peak_sel_frame,
        peak_selected_s=peak_sel_s,
        mean_raw_detections=_weighted_mean(raw_vals, weights),
        peak_raw_detections=peak_raw,
        mean_active_tracks=_weighted_mean(trk_vals, weights),
        peak_active_tracks=peak_trk,
        cumulative_unique_identities=cum_unique,
        mean_density_map_count=_weighted_mean(dmap_vals, weights),
        peak_density_map_count=round(max((v for v in dmap_vals if v is not None), default=0.0), 2) if any(v is not None for v in dmap_vals) else None,
        mean_union_coverage_pct=_weighted_mean(cov_vals, weights),
        peak_union_coverage_pct=round(max((v for v in cov_vals if v is not None), default=0.0), 2) if any(v is not None for v in cov_vals) else None,
        mean_stagnant_pct=_weighted_mean(stag_vals, weights),
        peak_stagnant_pct=round(max((v for v in stag_vals if v is not None), default=0.0), 2) if any(v is not None for v in stag_vals) else None,
        mean_counterflow_pct=_weighted_mean(cflow_vals, weights),
        peak_counterflow_pct=round(max((v for v in cflow_vals if v is not None), default=0.0), 2) if any(v is not None for v in cflow_vals) else None,
        mean_flow_order=_weighted_mean(ord_vals, weights),
        min_flow_order=round(min((v for v in ord_vals if v is not None), default=0.0), 3) if any(v is not None for v in ord_vals) else None,
        mean_speed_px_s=_weighted_mean(spd_px_vals, weights),
        mean_speed_mps=_weighted_mean(spd_mps_vals, weights),
        peak_density_ped_m2=round(max((v for v in dens_vals if v is not None), default=0.0), 3) if any(v is not None for v in dens_vals) else None,
        note_occupancy_vs_unique=(
            f"Simultaneous scene occupancy peaked at {peak_sel} pedestrians (active tracks peak: {peak_trk if peak_trk is not None else 'N/A'}), whereas cumulative unique tracked IDs totaled {cum_unique if cum_unique is not None else 'N/A'} across the full clip (including entries/exits and any ID switches)."
        ),
    )

    validation_records = load_validation_records()
    episodes = _build_episodes(rows, validation_records)
    spatial = _build_spatial_analysis(
        rows, mot_predictions, width, height, fps, sample_rate, virtual_lines, is_calibrated
    )
    charts = _build_chart_insights(rows, weights, counting_mode, is_calibrated)

    # Selected key evidence frames (up to 4 unique sample indices)
    evidence_targets: list[tuple[str, int]] = []
    if rows:
        evidence_targets.append(("Peak Headcount", peak_sel_idx))
        if episodes:
            ep0 = episodes[0]
            evidence_targets.append((f"Peak {ep0.indicator_name}", ep0.peak_sample_index))
            evidence_targets.append((f"Episode Onset ({ep0.episode_id})", ep0.onset_sample_index))
        else:
            evidence_targets.append(("Midpoint Baseline", len(rows) // 2))
    seen_indices: set[int] = set()
    selected_evidence: list[SelectedEvidenceFrame] = []
    for role, s_idx in evidence_targets:
        if s_idx in seen_indices or not rows:
            continue
        seen_indices.add(s_idx)
        expl = _explain_normalized_frame(rows, s_idx, nominal_dt, is_calibrated, counting_mode)
        selected_evidence.append(
            SelectedEvidenceFrame(
                role=role,
                sample_index=s_idx,
                source_frame_index=expl.source_frame_index,
                timestamp_s=expl.timestamp_s,
                explanation=expl,
            )
        )

    # Executive Summary & Chronological Narrative
    if not rows:
        exec_summary = "No analyzed frames were recorded for this artifact."
        chronological = ["Artifact contains zero analyzed frame records."]
    elif empty_frames == len(rows):
        exec_summary = (
            f"Zero pedestrians were detected across all {len(rows)} analyzed observations ({quant.expected_duration_s:.1f}s)."
        )
        chronological = [f"Throughout the {quant.expected_duration_s:.1f}s sequence, every sampled frame remained empty."]
    else:
        ep_text = (
            f"{len(episodes)} sustained indicator episode(s) were detected (longest/most prominent: {episodes[0].summary})"
            if episodes
            else "No sustained elevated crowd indicator episodes persisted beyond baseline thresholds."
        )
        exec_summary = (
            f"Across {len(rows)} sampled frames ({quant.expected_duration_s:.1f}s under {counting_mode}, "
            f"{quant.calibration_mode}), simultaneous crowd headcount averaged {quant.mean_selected_headcount:.1f} "
            f"and peaked at {quant.peak_selected_headcount} pedestrians (frame #{quant.peak_selected_frame} at {quant.peak_selected_s}s). {ep_text}"
        )
        thirds = max(1, len(rows) // 3)
        early_mean = _weighted_mean(sel_vals[:thirds], weights[:thirds]) or 0.0
        mid_mean = _weighted_mean(sel_vals[thirds : 2 * thirds], weights[thirds : 2 * thirds]) or early_mean
        late_mean = _weighted_mean(sel_vals[2 * thirds :], weights[2 * thirds :]) or mid_mean
        chronological = [
            f"Opening segment ({rows[0]['timestamp_s']:.1f}s–{rows[min(len(rows) - 1, thirds - 1)]['timestamp_s']:.1f}s): average estimated headcount of {early_mean:.1f} pedestrians ({insufficient_frames} warmup/gap sample(s) excluded from window kinematics).",
            f"Middle segment: average estimated headcount shifted to {mid_mean:.1f} pedestrians"
            + (f", reaching peak simultaneous count ({peak_sel}) at {peak_sel_s}s." if peak_sel_s is not None else "."),
            f"Closing segment: average estimated headcount settled at {late_mean:.1f} pedestrians"
            + (f"; {episodes[0].indicator_name} persisted until {episodes[0].end_s:.1f}s." if episodes else " with indicators within baseline."),
        ]

    # Possible explanations & investigation recommendations
    possible: list[str] = []
    recs: list[str] = []
    if episodes:
        top_ep = episodes[0]
        possible.append(
            f"Elevated {top_ep.indicator_name} may reflect normal pedestrian queuing, crossing flows, or localized slowing; visual verification around {top_ep.onset_s:.1f}s–{top_ep.end_s:.1f}s is required before drawing behavioral conclusions."
        )
        recs.append(
            f"Inspect frame #{top_ep.peak_frame} ({top_ep.peak_s:.1f}s) in Frame Analysis to distinguish voluntary waiting or laminar opposing walkways from genuine localized slowing."
        )
    else:
        possible.append("Observed occupancy and velocities are consistent with routine unobstructed passage for this camera view.")
        recs.append("Spot-check Peak Headcount frame (#{0}) to verify detector recall under scene lighting and perspective.".format(peak_sel_frame or 1))

    if not is_calibrated:
        recs.append("Provide four surveyed ground-plane control points for Mode B calibration if physical metrics (ped/m², m/s) are needed.")
    if peak_sel >= 45:
        recs.append("Because dense scenes (>=45 pedestrians) experience occlusion misses, inspect raw vs CSRNet hybrid estimates carefully and do not treat discrete tracks as complete ground-truth census.")
    if gaps > 0:
        recs.append(f"Review the {gaps} sampling interval gap(s) where frame intervals exceeded {nominal_dt:.2f}s before interpreting count slope or speed spikes.")

    limitations = [
        "All 8 behavioral indicators carry experimental or benchmark-proxy status; independent human behavioral annotation remains PENDING_INDEPENDENT_HUMAN_ANNOTATIONS.",
        "Benchmark error metrics (e.g. MOT20 / PETS2009) describe audited evaluation sequences and must NOT be equated with statistical accuracy on unseen uploaded videos.",
        "High data sufficiency (%) indicates complete window inputs, NOT statistical prediction confidence.",
    ]
    if not is_calibrated:
        limitations.append("Mode A uncalibrated regime active: pixel-space bounding-box union and px/s speeds are viewpoint-dependent and exclude crowd-crush/safety inference.")
    if counting_mode in {"hybrid", "standalone_density"}:
        limitations.append("CSRNet density integration reflects ShanghaiTech-A training prior and may carry domain-shift bias on differing camera angles.")
    if peak_sel >= 45:
        limitations.append("Dense-crowd occlusion audit (M6) documented negative count bias (-12.85 MOT20-01 to -70.05 MOT20-05) and +22.7 to +25.1 px/s upward speed bias toward foreground pedestrians.")
    seen_tensions: set[str] = set()
    for idx_r, row_r in enumerate(rows):
        row_tensions = _detect_indicator_contradictions(
            _indicator_map(row_r),
            stagnant_ratio=row_r["stagnant_ratio"],
            flow_order=row_r["flow_order_param"],
            raw_detections=row_r["raw_detections"],
            prev_raw=rows[idx_r - 1]["raw_detections"] if idx_r > 0 else None,
        )
        for tension in row_tensions:
            if tension not in seen_tensions:
                seen_tensions.add(tension)
                if len(possible) < 4:
                    possible.append(tension)
                if tension not in limitations:
                    limitations.append(tension)

    return CombinedDiagnosticReport(
        artifact_id=artifact_id,
        source_type="offline_job" if source_type == "offline_job" else "live_recording",
        generated_at=datetime.now(timezone.utc).isoformat(),
        source_metadata=source_metadata,
        analysis_configuration=analysis_configuration,
        executive_summary=exec_summary,
        quantitative_findings=quant,
        chronological_narrative=chronological,
        significant_intervals=episodes,
        spatial_findings=spatial,
        chart_insights=charts,
        selected_evidence_frames=selected_evidence,
        possible_explanations=possible,
        investigation_recommendations=recs,
        reliability_and_limitations=limitations,
        epistemic_notice="Measured counts and image/calibrated metrics reflect direct detector/tracker outputs; behavioral indicator labels and possible causes require human visual review and are not safety certifications.",
    )


def _to_job_dict(job: JobResponse | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a Pydantic JobResponse or mapping payload to a plain dict."""
    if isinstance(job, Mapping):
        return dict(job)
    model_dump = getattr(job, "model_dump", None)
    return model_dump() if callable(model_dump) else dict(job)  # type: ignore[arg-type]


def explain_job_frame(job: JobResponse | Mapping[str, Any], frame_index: int) -> FrameExplanation:
    """Compute a grounded natural-language explanation for one sampled frame of a job."""
    job_dict = _to_job_dict(job)
    result = job_dict.get("result") or {}
    rows, fps, sample_rate = _normalize_offline_timeline(job_dict)
    nominal_dt, _, _ = _step_analysis(rows, fps, sample_rate)
    is_calibrated = bool((result.get("calibration") or {}).get("is_calibrated"))
    counting_mode = str(job_dict.get("counting_mode") or "discrete_tracking")
    return _explain_normalized_frame(rows, frame_index, nominal_dt, is_calibrated, counting_mode)


def analyze_job(job: JobResponse | Mapping[str, Any]) -> CombinedDiagnosticReport:
    """Generate a combined CrowdDNA intelligence report for a completed offline job."""
    job_dict = _to_job_dict(job)
    result = job_dict.get("result") or {}
    meta = result.get("metadata") or {}
    calibration = result.get("calibration") or {}
    model_info = result.get("model_info") or {}
    rows, fps, sample_rate = _normalize_offline_timeline(job_dict)

    width = _safe_int(meta.get("width")) or 0
    height = _safe_int(meta.get("height")) or 0
    is_calibrated = bool(calibration.get("is_calibrated"))
    counting_mode = str(job_dict.get("counting_mode") or "discrete_tracking")
    src_name = Path(str(job_dict.get("source_filename") or "uploaded_video")).name

    source_meta = {
        "source_filename": src_name,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_seconds": _safe_float(meta.get("duration_seconds")) or 0.0,
        "frame_count": _safe_int(meta.get("frame_count")) or len(rows),
        "sample_rate": sample_rate,
    }
    config_meta = {
        "counting_mode": counting_mode,
        "detector_model": meta.get("detector_model") or "yolov8s.pt",
        "tracker_type": meta.get("tracker_type") or "botsort",
        "calibration_method": calibration.get("calibration_method") or ("planar_homography" if is_calibrated else "uncalibrated"),
        "is_calibrated": is_calibrated,
        "model_name": model_info.get("name"),
        "model_backend": model_info.get("backend"),
    }
    return _assemble_report(
        artifact_id=str(job_dict.get("job_id") or "unknown"),
        source_type="offline_job",
        source_metadata=source_meta,
        analysis_configuration=config_meta,
        rows=rows,
        fps=fps,
        sample_rate=sample_rate,
        mot_predictions=result.get("mot_predictions") or [],
        virtual_lines=result.get("virtual_lines") or [],
        width=width,
        height=height,
        is_calibrated=is_calibrated,
        counting_mode=counting_mode,
    )


def analyze_live_recording(
    session_meta: Mapping[str, Any],
    raw_rows: Sequence[Mapping[str, Any]],
) -> CombinedDiagnosticReport:
    """Generate a combined intelligence report for a completed or stopped Live recording."""
    session_dict = dict(session_meta)
    rows, fps, sample_rate = _normalize_live_rows(session_dict, raw_rows)
    meta = session_dict.get("metadata") or {}
    cfg = session_dict.get("config") or {}
    width = _safe_int(meta.get("width")) or 0
    height = _safe_int(meta.get("height")) or 0
    is_calibrated = str(meta.get("calibration") or "IMAGE_PROXY") == "PHYSICAL"
    counting_mode = str(cfg.get("counting_mode") or "discrete_tracking")

    source_meta = {
        "source_id": (session_dict.get("source") or {}).get("id") or "live_source",
        "source_kind": (session_dict.get("source") or {}).get("kind") or "live",
        "width": width,
        "height": height,
        "fps": fps,
        "duration_seconds": round(float(rows[-1]["timestamp_s"] - rows[0]["timestamp_s"]), 2) if len(rows) > 1 else 0.0,
        "sample_rate": sample_rate,
    }
    config_meta = {
        "counting_mode": counting_mode,
        "sampling": cfg.get("sampling") or "fixed",
        "interval": sample_rate,
        "calibration_regime": meta.get("calibration") or "IMAGE_PROXY",
        "detector_model": meta.get("detector_model"),
        "detector_device": meta.get("detector_device"),
        "is_calibrated": is_calibrated,
    }
    mot_rows = [
        {"frame": r["source_frame_index"], **trk}
        for r, raw in zip(rows, raw_rows)
        for trk in (raw.get("tracks") or [])
    ]
    return _assemble_report(
        artifact_id=str(session_dict.get("id") or "live-session"),
        source_type="live_recording",
        source_metadata=source_meta,
        analysis_configuration=config_meta,
        rows=rows,
        fps=fps,
        sample_rate=sample_rate,
        mot_predictions=mot_rows,
        virtual_lines=[],
        width=width,
        height=height,
        is_calibrated=is_calibrated,
        counting_mode=counting_mode,
    )


def explain_live_observation(
    row: Mapping[str, Any],
    previous_row: Mapping[str, Any] | None,
    counting_mode: str,
    is_calibrated: bool,
) -> LiveObservationInsight:
    """Generate a compact sub-millisecond observation explanation for live WebSocket telemetry."""
    count = _selected_count(row)
    tracks = _safe_int(row.get("active_tracks"))
    fresh = bool(row.get("fresh", True))
    valid = bool(row.get("valid", True))
    win = row.get("window") or {}
    stag = _safe_float(win.get("mean_stagnant_ratio"))
    order = _safe_float(win.get("mean_flow_order_param"))
    alerts = [
        ind
        for ind in (row.get("indicators") or [])
        if str(ind.get("state")) in {"ELEVATED", "HIGH", "CRITICAL"}
    ]
    alerts.sort(key=lambda item: _ALERT_RANK.get(str(item.get("state")), 0), reverse=True)

    if not valid:
        headline = "Current live observation invalid or failed detector check."
    elif count == 0 and (tracks or 0) == 0:
        headline = "Scene currently clear (0 pedestrians detected)."
    else:
        headline = f"{count} estimated pedestrians"
        if tracks is not None and tracks != count:
            headline += f" ({tracks} tracked)"
        if alerts:
            headline += f" · {alerts[0].get('name')} {alerts[0].get('state')}"
        elif stag is not None and stag >= 0.55:
            headline += f" · slowed movement ({stag * 100:.0f}% below 5 px/s)"
        else:
            headline += " · baseline movement"

    if previous_row is None:
        what_changed = "Initial live observation received."
    else:
        prev_count = _selected_count(previous_row)
        delta = count - prev_count
        if delta == 0:
            what_changed = "Headcount steady since prior observation."
        else:
            what_changed = f"Headcount shifted {delta:+d} ({prev_count} -> {count}) from prior frame."

    supporting = [f"count={count}"]
    if tracks is not None:
        supporting.append(f"tracks={tracks}")
    if stag is not None:
        supporting.append(f"slow={stag * 100:.0f}%")
    if order is not None:
        supporting.append(f"order={order:.2f}")
    if row.get("density_map_count") is not None:
        supporting.append(f"csrnet={float(row['density_map_count']):.1f}")

    if not fresh:
        temporal_status = "Stale observation (age exceeds freshness limit)."
    elif order is None and stag is None:
        temporal_status = "Window warmup in progress."
    else:
        temporal_status = "Fresh continuous window."

    caveat = (
        "Mode B PHYSICAL density active; heuristic behavioral labels pending human validation."
        if is_calibrated
        else f"Mode A image-space proxy ({counting_mode}); indicators unvalidated for life-safety decisions."
    )
    return LiveObservationInsight(
        headline=headline,
        what_changed=what_changed,
        supporting_metrics=supporting,
        temporal_status=temporal_status,
        caveat=caveat,
    )
