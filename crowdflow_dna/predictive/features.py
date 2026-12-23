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
    ema_val: float | None = None
    rolling: deque[float] = deque(maxlen=max(3, baseline_window_points))

    for row in raw_points:
        ts = _finite(row.get("timestamp_s"))
        occ = _finite(row.get("occupancy"))
        if row.get("valid") is False or row.get("fresh") is False or ts is None or occ is None or ts < 0.0 or occ < 0.0:
            dropped += 1
            # Do not bridge rate-of-change or EMA blindly across invalid frames
            continue

        if prev_valid_ts is not None and ts <= prev_valid_ts:
            # Enforce strictly non-decreasing source/session timeline without fabricating future ticks
            if ts < prev_valid_ts:
                dropped += 1
                continue

        gap_before = False
        dt = (ts - prev_valid_ts) if prev_valid_ts is not None else None
        obs_gap = _finite(row.get("observed_interval_s"))
        if prev_valid_ts is not None and (
            (dt is not None and dt > gap_threshold_s)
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

    return points, gap_count, dropped


def extract_features_from_job(
    timeline: Sequence[Any],
    *,
    fps: float = 25.0,
    zone_id: str | None = None,
    calibrated: bool = False,
    gap_threshold_s: float = 2.0,
) -> tuple[list[TemporalFeaturePoint], int, int]:
    """Extract camera or zone-scoped temporal features from an offline job timeline."""
    raw_rows: list[dict[str, Any]] = []
    safe_fps = fps if fps and fps > 0 else 25.0

    for entry in timeline:
        data = entry.model_dump() if hasattr(entry, "model_dump") else dict(entry)
        ts = _finite(data.get("timestamp_s"))
        if ts is None:
            s_idx = _finite(data.get("source_frame_index"))
            f_idx = _finite(data.get("frame_index"))
            if s_idx is not None:
                ts = max(0.0, (s_idx - 1.0) / safe_fps)
            elif f_idx is not None:
                ts = max(0.0, f_idx / safe_fps)

        if zone_id is not None:
            regions = data.get("region_measurements") or []
            matched = next(
                (r for r in regions if str(r.get("region_id")) == str(zone_id)),
                None,
            )
            if matched is None:
                raw_rows.append({"timestamp_s": ts, "occupancy": None, "valid": False})
                continue
            occ = _finite(matched.get("pedestrian_count"))
            stagnant = _finite(matched.get("stagnant_ratio"))
            counterflow = _finite(matched.get("counterflow_ratio"))
            order = _finite(matched.get("flow_order_param"))
            coverage = _finite(matched.get("bbox_union_coverage_proxy")) or _finite(
                matched.get("bbox_coverage_proxy")
            )
        else:
            occ = next(
                (
                    val
                    for val in (
                        _finite(data.get("density_assisted_count")),
                        _finite(data.get("active_tracks")),
                        _finite(data.get("pedestrian_count")),
                    )
                    if val is not None
                ),
                None,
            )
            stagnant = _finite(data.get("stagnant_ratio"))
            counterflow = _finite(data.get("counterflow_ratio"))
            order = _finite(data.get("flow_order_param"))
            coverage = _finite(data.get("bbox_coverage_proxy"))

        raw_rows.append(
            {
                "timestamp_s": ts,
                "occupancy": occ,
                "active_tracks": _finite(data.get("active_tracks")),
                "raw_detections": _finite(data.get("pedestrian_count")),
                "stagnant_ratio": stagnant,
                "counterflow_ratio": counterflow,
                "flow_order_param": order,
                "bbox_coverage_proxy": coverage,
                "physical_density_m2": _finite(data.get("density_ped_m2")) if calibrated else None,
                "mean_speed_mps": _finite(data.get("mean_speed_mps")) if calibrated else None,
                "valid": occ is not None and data.get("status") != "UNAVAILABLE",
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
        win = row.get("window") if isinstance(row.get("window"), Mapping) else {}

        if zone_id is not None:
            regions = row.get("regions") or []
            matched = next(
                (r for r in regions if isinstance(r, Mapping) and str(r.get("region_id")) == str(zone_id)),
                None,
            )
            if matched is None:
                raw_rows.append({"timestamp_s": ts, "occupancy": None, "valid": False})
                continue
            occ = _finite(matched.get("pedestrian_count"))
            stagnant = _finite(matched.get("stagnant_ratio"))
            counterflow = _finite(matched.get("counterflow_ratio"))
            order = _finite(matched.get("flow_order_param"))
            coverage = _finite(matched.get("bbox_coverage_proxy"))
        else:
            occ = next(
                (
                    val
                    for val in (
                        _finite(row.get("estimated_count")),
                        _finite(row.get("active_tracks")),
                        _finite(row.get("pedestrian_count")),
                    )
                    if val is not None
                ),
                None,
            )
            stagnant = _finite(win.get("stagnant_ratio"))
            counterflow = _finite(win.get("counterflow_ratio"))
            order = _finite(win.get("flow_order_param"))
            coverage = _finite(win.get("bbox_coverage_proxy"))

        raw_rows.append(
            {
                "timestamp_s": ts,
                "occupancy": occ,
                "active_tracks": _finite(row.get("active_tracks")),
                "raw_detections": _finite(row.get("pedestrian_count")),
                "observed_interval_s": _finite(row.get("observed_interval_s")),
                "stagnant_ratio": stagnant,
                "counterflow_ratio": counterflow,
                "flow_order_param": order,
                "bbox_coverage_proxy": coverage,
                "physical_density_m2": _finite(row.get("physical_density_m2")) if calibrated else None,
                "mean_speed_mps": None,
                "valid": valid_flag and occ is not None,
            }
        )

    return extract_predictive_series(raw_rows, gap_threshold_s=gap_threshold_s)
