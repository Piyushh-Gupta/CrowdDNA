"""Gap-aware causal temporal feature extraction for offline jobs, live sessions, and raw series."""

from __future__ import annotations

from collections import deque
import math
import statistics
from typing import Any, Mapping, Sequence

from crowdflow_dna.predictive.schemas import TemporalFeaturePoint


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


_BASIS_ALIASES: dict[str, str] = {
    "density_assisted_hybrid": "density_assisted",
    "density_assisted_count": "density_assisted",
    "standalone": "standalone_density",
    "density_map_count": "standalone_density",
    "pedestrian_count": "raw_detections",
    "estimated_count": "session_mode_count",
}


def normalize_occupancy_basis(raw: Any) -> str | None:
    """Normalize an occupancy basis label into a canonical identifier."""
    if not isinstance(raw, str):
        return None
    normalized = "_".join(raw.strip().lower().replace("-", "_").split())
    if not normalized:
        return None
    return _BASIS_ALIASES.get(normalized, normalized)


def _compute_mad(values: Sequence[float], med: float) -> float:
    if not values:
        return 0.0
    deviations = [abs(v - med) for v in values]
    return float(statistics.median(deviations))


def extract_predictive_series(
    raw_points: Sequence[Mapping[str, Any]],
    *,
    gap_threshold_s: float = 2.0,
    baseline_window_points: int = 20,
    ema_alpha: float = 0.25,
) -> tuple[list[TemporalFeaturePoint], int, int]:
    """Build causal temporal features without interpolating or bridging across gaps.

    Args:
        raw_points: Chronologically ordered observation mappings with ``timestamp_s`` and ``occupancy``.
        gap_threshold_s: Maximum allowed interval between adjacent valid observations before splitting continuity.
        baseline_window_points: Trailing lookback count for causal mean, std, median, and MAD.
        ema_alpha: Smoothing factor in (0, 1] for exponential moving average.

    Returns:
        Tuple of ``(feature_points, gap_count, invalid_or_stale_dropped)``.
    """
    points: list[TemporalFeaturePoint] = []
    gap_count = 0
    dropped = 0

    prev_valid_ts: float | None = None
    prev_valid_occ: float | None = None
    previous: Mapping[str, Any] | None = None
    interrupted = False
    ema_val: float | None = None
    rolling: deque[float] = deque(maxlen=max(3, baseline_window_points))

    for row in raw_points:
        ts = _finite(row.get("timestamp_s"))
        occ = _finite(row.get("occupancy"))
        ordinal = _finite(row.get("source_frame_index"))
        ordinal_required = row.get("source_frame_index") is not None or row.get("sampling_step") is not None
        if (
            row.get("valid") is False or row.get("fresh") is False
            or ts is None or occ is None or ts < 0.0 or occ < 0.0
            or (prev_valid_ts is not None and ts <= prev_valid_ts)
            or (ordinal_required and (ordinal is None or ordinal < 1 or not ordinal.is_integer()))
        ):
            dropped += 1
            interrupted = True
            continue

        gap_before = False
        dt = (ts - prev_valid_ts) if prev_valid_ts is not None else None
        obs_gap = _finite(row.get("observed_interval_s"))
        if previous is not None and (
            interrupted
            or _source_boundary(previous, row)
            or (dt is not None and dt > gap_threshold_s)
            or (obs_gap is not None and obs_gap > gap_threshold_s)
        ):
            gap_before = True
            gap_count += 1
            rolling.clear()
            ema_val = occ
            rate: float | None = None
        elif dt is not None and dt > 1e-4 and prev_valid_occ is not None:
            rate = (occ - prev_valid_occ) / dt
        else:
            rate = None

        # Causal trailing baseline statistics BEFORE or INCLUDING current point
        hist_slice = list(rolling)
        rolling.append(occ)
        if ema_val is None:
            ema_val = occ
        else:
            ema_val = ema_alpha * occ + (1.0 - ema_alpha) * ema_val

        r_mean: float | None = None
        r_std: float | None = None
        r_med: float | None = None
        r_mad: float | None = None
        robust_z: float | None = None
        if len(hist_slice) >= 3:
            r_mean = statistics.fmean(hist_slice)
            r_std = statistics.pstdev(hist_slice)
            r_med = statistics.median(hist_slice)
            r_mad = _compute_mad(hist_slice, r_med)
            scale = max(1.4826 * r_mad, r_std, 1.0)
            robust_z = (occ - r_med) / scale

        points.append(
            TemporalFeaturePoint(
                index=len(points),
                timestamp_s=round(ts, 4),
                occupancy=round(occ, 4),
                occupancy_basis=normalize_occupancy_basis(row.get("occupancy_basis")),
                active_tracks=_finite(row.get("active_tracks")),
                raw_detections=_finite(row.get("raw_detections")),
                rate_of_change_per_s=round(rate, 4) if rate is not None else None,
                rolling_mean=round(r_mean, 4) if r_mean is not None else None,
                rolling_std=round(r_std, 4) if r_std is not None else None,
                ema=round(ema_val, 4) if ema_val is not None else None,
                rolling_median=round(r_med, 4) if r_med is not None else None,
                rolling_mad=round(r_mad, 4) if r_mad is not None else None,
                robust_z=round(robust_z, 4) if robust_z is not None else None,
                stagnant_ratio=_finite(row.get("stagnant_ratio")),
                counterflow_ratio=_finite(row.get("counterflow_ratio")),
                flow_order_param=_finite(row.get("flow_order_param")),
                bbox_coverage_proxy=_finite(row.get("bbox_coverage_proxy")),
                physical_density_m2=_finite(row.get("physical_density_m2")),
                mean_speed_mps=_finite(row.get("mean_speed_mps")),
                gap_before=gap_before,
                valid=True,
            )
        )
        prev_valid_ts = ts
        prev_valid_occ = occ
        previous = row
        interrupted = False

    if points and interrupted:
        points[-1].continuity_ended = True
    return points, gap_count, dropped


def _source_boundary(previous: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Detect revision changes, occupancy basis switches, and missing sequenced observations."""
    if any(previous.get(key) != current.get(key) for key in ("epoch", "geometry_revision", "sampling_step")):
        return True
    if normalize_occupancy_basis(previous.get("occupancy_basis")) != normalize_occupancy_basis(
        current.get("occupancy_basis")
    ):
        return True
    a, b = _finite(previous.get("observation")), _finite(current.get("observation"))
    if a is not None and b is not None and b - a != 1:
        return True
    a, b = _finite(previous.get("source_frame_index")), _finite(current.get("source_frame_index"))
    step = _finite(current.get("sampling_step"))
    return a is not None and b is not None and (b <= a or (step is not None and b - a != step))


def extract_features_from_job(
    timeline: Sequence[Any],
    *,
    fps: float = 25.0,
    zone_id: str | None = None,
    calibrated: bool = False,
    gap_threshold_s: float = 2.0,
    sampling_step: int | None = None,
) -> tuple[list[TemporalFeaturePoint], int, int]:
    """Extract camera or zone-scoped temporal features from an offline job timeline."""
    raw_rows: list[dict[str, Any]] = []
    safe_fps = fps if fps and fps > 0 else 25.0

    for entry in timeline:
        data = entry.model_dump() if hasattr(entry, "model_dump") else dict(entry)
        source_index = data.get("source_frame_index")
        frame_index = _finite(data.get("frame_index"))
        if (
            source_index is None and sampling_step is not None and sampling_step > 0
            and frame_index is not None and frame_index >= 0 and frame_index.is_integer()
        ):
            source_index = int(frame_index) * sampling_step + 1
        ts = _finite(data.get("timestamp_s"))
        if ts is None:
            s_idx = _finite(source_index)
            if s_idx is not None:
                ts = max(0.0, (s_idx - 1.0) / safe_fps)
            elif frame_index is not None:
                ts = max(0.0, frame_index / safe_fps)

        if zone_id is not None:
            regions = data.get("region_measurements") or []
            matched = next(
                (r for r in regions if str(r.get("region_id")) == str(zone_id)),
                None,
            )
            if matched is None or matched.get("status") in {"UNAVAILABLE", "INSUFFICIENT_DATA"}:
                raw_rows.append({"timestamp_s": ts, "occupancy": None, "valid": False})
                continue
            occ = _finite(matched.get("pedestrian_count"))
            occupancy_basis = (
                normalize_occupancy_basis(matched.get("occupancy_basis"))
                or "zone_detections"
            )
            stagnant = _finite(matched.get("stagnant_ratio"))
            counterflow = _finite(matched.get("counterflow_ratio"))
            order = _finite(matched.get("flow_order_param"))
            coverage = _finite(matched.get("bbox_union_coverage_proxy")) or _finite(
                matched.get("bbox_coverage_proxy")
            )
        else:
            density_val = _finite(data.get("density_assisted_count"))
            tracks_val = _finite(data.get("active_tracks"))
            raw_val = _finite(data.get("pedestrian_count"))
            explicit_basis = normalize_occupancy_basis(data.get("occupancy_basis"))
            estimation_method = str(data.get("estimation_method") or "").strip().upper()
            if density_val is not None:
                occ = density_val
                if estimation_method == "STANDALONE_DENSITY":
                    inferred_basis = "standalone_density"
                elif estimation_method == "DISCRETE_TRACK" and tracks_val is not None and density_val == tracks_val:
                    inferred_basis = "active_tracks"
                else:
                    inferred_basis = "density_assisted"
            elif tracks_val is not None:
                occ = tracks_val
                inferred_basis = "active_tracks"
            elif raw_val is not None:
                occ = raw_val
                inferred_basis = "raw_detections"
            else:
                occ = None
                inferred_basis = None
            occupancy_basis = explicit_basis or inferred_basis
            stagnant = _finite(data.get("stagnant_ratio"))
            counterflow = _finite(data.get("counterflow_ratio"))
            order = _finite(data.get("flow_order_param"))
            coverage = _finite(data.get("bbox_coverage_proxy"))

        raw_rows.append(
            {
                "timestamp_s": ts,
                "occupancy": occ,
                "occupancy_basis": occupancy_basis,
                "source_frame_index": source_index,
                "epoch": data.get("epoch"),
                "geometry_revision": data.get("geometry_revision"),
                "sampling_step": sampling_step,
                "active_tracks": _finite(data.get("active_tracks")) if zone_id is None else None,
                "raw_detections": _finite(data.get("pedestrian_count")) if zone_id is None else None,
                "stagnant_ratio": stagnant,
                "counterflow_ratio": counterflow,
                "flow_order_param": order,
                "bbox_coverage_proxy": coverage,
                "physical_density_m2": _finite(data.get("density_ped_m2")) if calibrated and zone_id is None else None,
                "mean_speed_mps": _finite(data.get("mean_speed_mps")) if calibrated and zone_id is None else None,
                "valid": occ is not None and data.get("status") not in {"UNAVAILABLE", "DETECTOR_ERROR"},
            }
        )

    return extract_predictive_series(raw_rows, gap_threshold_s=gap_threshold_s)


def extract_features_from_live_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    zone_id: str | None = None,
    calibrated: bool = False,
    gap_threshold_s: float = 2.0,
) -> tuple[list[TemporalFeaturePoint], int, int]:
    """Extract temporal features from live session/recording JSONL observations."""
    raw_rows: list[dict[str, Any]] = []
    for row in rows:
        ts = _finite(row.get("timestamp_s"))
        valid_flag = row.get("valid") is not False and row.get("fresh") is not False
        win = row["window"] if isinstance(row.get("window"), Mapping) else {}

        if zone_id is not None:
            regions = row.get("regions") or []
            matched = next(
                (r for r in regions if isinstance(r, Mapping) and str(r.get("region_id")) == str(zone_id)),
                None,
            )
            if matched is None or matched.get("status") in {"UNAVAILABLE", "INSUFFICIENT_DATA"}:
                raw_rows.append({"timestamp_s": ts, "occupancy": None, "valid": False})
                continue
            occ = _finite(matched.get("pedestrian_count"))
            occupancy_basis = (
                normalize_occupancy_basis(matched.get("occupancy_basis"))
                or "zone_detections"
            )
            stagnant = _finite(matched.get("stagnant_ratio"))
            counterflow = _finite(matched.get("counterflow_ratio"))
            order = _finite(matched.get("flow_order_param"))
            coverage = _finite(matched.get("bbox_coverage_proxy"))
        else:
            est_val = _finite(row.get("estimated_count"))
            tracks_val = _finite(row.get("active_tracks"))
            raw_val = _finite(row.get("pedestrian_count"))
            explicit_basis = normalize_occupancy_basis(row.get("occupancy_basis"))
            density_mode = str(row.get("density_mode") or "").strip().lower()
            estimation_method = str(row.get("estimation_method") or "").strip().upper()
            if est_val is not None:
                occ = est_val
                if density_mode in {"standalone", "standalone_density"} or estimation_method == "STANDALONE_DENSITY":
                    inferred_basis = "standalone_density"
                elif estimation_method == "DISCRETE_TRACK" and tracks_val is not None and est_val == tracks_val:
                    inferred_basis = "active_tracks"
                else:
                    inferred_basis = "session_mode_count"
            elif tracks_val is not None:
                occ = tracks_val
                inferred_basis = "active_tracks"
            elif raw_val is not None:
                occ = raw_val
                inferred_basis = "raw_detections"
            else:
                occ = None
                inferred_basis = None
            occupancy_basis = explicit_basis or inferred_basis
            stagnant = _finite(win.get("stagnant_ratio"))
            counterflow = _finite(win.get("counterflow_ratio"))
            order = _finite(win.get("flow_order_param"))
            coverage = _finite(win.get("bbox_coverage_proxy"))

        raw_rows.append(
            {
                "timestamp_s": ts,
                "occupancy": occ,
                "occupancy_basis": occupancy_basis,
                "observation": row.get("observation"),
                "source_frame_index": row.get("source_frame_index"),
                "epoch": row.get("epoch"),
                "geometry_revision": row.get("geometry_revision"),
                "sampling_step": row.get("sampling_step"),
                "active_tracks": _finite(row.get("active_tracks")) if zone_id is None else None,
                "raw_detections": _finite(row.get("pedestrian_count")) if zone_id is None else None,
                "observed_interval_s": _finite(row.get("observed_interval_s")),
                "stagnant_ratio": stagnant,
                "counterflow_ratio": counterflow,
                "flow_order_param": order,
                "bbox_coverage_proxy": coverage,
                "physical_density_m2": _finite(row.get("physical_density_m2")) if calibrated and zone_id is None else None,
                "mean_speed_mps": None,
                "valid": valid_flag and occ is not None,
            }
        )

    return extract_predictive_series(raw_rows, gap_threshold_s=gap_threshold_s)
