"""Short-horizon statistical occupancy forecaster with empirical residual bands."""

from __future__ import annotations

import math
import statistics
from typing import Sequence

from crowdflow_dna.predictive.schemas import (
    OccupancyForecastResult,
    PredictiveHorizonPoint,
    TemporalFeaturePoint,
)

FORECAST_WINDOW_POINTS = 30


def _trailing_contiguous(points: Sequence[TemporalFeaturePoint]) -> list[TemporalFeaturePoint]:
    if not points or points[-1].continuity_ended:
        return []
    segment: list[TemporalFeaturePoint] = []
    for pt in reversed(points):
        if not pt.valid:
            break
        segment.append(pt)
        if pt.gap_before:
            break
    segment.reverse()
    return segment


def _fit_linear_slope(ts_vals: Sequence[float], y_vals: Sequence[float]) -> tuple[float, float]:
    """Fit ordinary least-squares level (at last timestamp) and slope (ped/s)."""
    n = len(ts_vals)
    if n < 2:
        return float(y_vals[-1]), 0.0
    t_end = ts_vals[-1]
    xs = [t - t_end for t in ts_vals]
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(y_vals)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, y_vals))
    den = sum((x - mean_x) ** 2 for x in xs)
    slope = num / den if den > 1e-9 else 0.0
    level = mean_y - slope * mean_x
    return float(level), float(slope)


def damped_holt_extrapolate(
    ts_vals: Sequence[float],
    y_vals: Sequence[float],
    *,
    horizon_steps: int,
    step_s: float,
    alpha: float = 0.45,
    beta: float = 0.18,
    phi: float = 0.85,
) -> tuple[list[float], float, float]:
    """Compute Holt damped-trend predictions over future steps cleanly."""
    if len(y_vals) < 2:
        return [max(0.0, float(y_vals[-1]))] * horizon_steps, float(y_vals[-1]), 0.0

    level = float(y_vals[0])
    dt0 = max(1e-3, ts_vals[1] - ts_vals[0])
    trend_per_s = (float(y_vals[1]) - float(y_vals[0])) / dt0

    for idx in range(1, len(y_vals)):
        dt = max(1e-3, ts_vals[idx] - ts_vals[idx - 1])
        obs = float(y_vals[idx])
        prior_level = level
        predicted_level = prior_level + phi * trend_per_s * dt
        level = alpha * obs + (1.0 - alpha) * predicted_level
        inst_slope = (level - prior_level) / dt
        trend_per_s = beta * inst_slope + (1.0 - beta) * (phi * trend_per_s)

    preds: list[float] = []
    damped_accum = 0.0
    for k in range(1, horizon_steps + 1):
        damped_accum += (phi**k) * step_s
        preds.append(max(0.0, level + trend_per_s * damped_accum))
    return preds, level, trend_per_s


def _quantile_abs(abs_errors: Sequence[float], q: float) -> float:
    if not abs_errors:
        return 1.0
    s = sorted(abs_errors)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo)


def forecast_short_horizon(
    points: Sequence[TemporalFeaturePoint],
    *,
    horizon_s: float = 15.0,
    step_s: float = 5.0,
    min_history_points: int = 8,
    window_points: int = FORECAST_WINDOW_POINTS,
    scope_kind: str = "scene",
    scope_id: str | None = None,
) -> OccupancyForecastResult:
    """Forecast short-horizon occupancy with statistical baselines and empirical residual bands.

    Fails closed (`status="INSUFFICIENT_DATA"`, empty predictions) whenever contiguous
    observation history falls below ``min_history_points`` or timestamps span too little duration.
    """
    horizon_steps = max(1, min(12, int(round(horizon_s / step_s))))
    segment = _trailing_contiguous(points)
    if len(segment) < min_history_points:
        return OccupancyForecastResult(
            status="INSUFFICIENT_DATA",
            model_name="damped_holt_conformal",
            scope_kind="zone" if scope_kind == "zone" else "scene",
            scope_id=scope_id,
            horizon_s=horizon_s,
            step_s=step_s,
            origin_timestamp_s=segment[-1].timestamp_s if segment else None,
            origin_occupancy=segment[-1].occupancy if segment else None,
            recent_slope_per_s=None,
            contiguous_points=len(segment),
            residual_mae=None,
            residual_rmse=None,
            interval_method="insufficient_history",
            unavailable_reason=(
                f"Need at least {min_history_points} contiguous valid observations "
                f"(currently {len(segment)})."
            ),
            limitations=[
                "Forecasts require uninterrupted recent temporal continuity and fail closed across observation gaps.",
            ],
            points=[],
        )

    recent = segment[-max(min_history_points, window_points) :]
    ts_vals = [p.timestamp_s for p in recent]
    y_vals = [p.occupancy for p in recent]
    span_s = ts_vals[-1] - ts_vals[0]
    if span_s < max(2.0, step_s * 0.5):
        return OccupancyForecastResult(
            status="INSUFFICIENT_DATA",
            model_name="damped_holt_conformal",
            scope_kind="zone" if scope_kind == "zone" else "scene",
            scope_id=scope_id,
            horizon_s=horizon_s,
            step_s=step_s,
            origin_timestamp_s=ts_vals[-1],
            origin_occupancy=y_vals[-1],
            recent_slope_per_s=None,
            contiguous_points=len(segment),
            residual_mae=None,
            residual_rmse=None,
            interval_method="insufficient_duration",
            unavailable_reason=(
                f"Observed contiguous span ({span_s:.2f}s) is too brief for horizon {horizon_s:.1f}s."
            ),
            limitations=[
                "Temporal extrapolation requires multi-second baseline history before projecting forward.",
            ],
            points=[],
        )

    # One-step walk-forward residuals approximate band widths at the requested horizons.
    residual_abs: list[float] = []
    min_warm = min(6, len(y_vals) - 2)
    for split in range(min_warm, len(y_vals) - 1):
        preds_hist, _, _ = damped_holt_extrapolate(
            ts_vals[: split + 1], y_vals[: split + 1], horizon_steps=1, step_s=max(0.5, ts_vals[split + 1] - ts_vals[split])
        )
        residual_abs.append(abs(y_vals[split + 1] - preds_hist[0]))

    res_mae = round(statistics.fmean(residual_abs), 4) if residual_abs else None
    res_rmse = round(math.sqrt(statistics.fmean(e * e for e in residual_abs)), 4) if residual_abs else None
    q80_base = max(1.0, _quantile_abs(residual_abs, 0.80))
    q95_base = max(1.5, _quantile_abs(residual_abs, 0.95))

    holt_preds, _, holt_slope = damped_holt_extrapolate(
        ts_vals, y_vals, horizon_steps=horizon_steps, step_s=step_s
    )
    ols_level, ols_slope = _fit_linear_slope(ts_vals[-min(len(ts_vals), 12) :], y_vals[-min(len(y_vals), 12) :])
    last_y = y_vals[-1]
    t0 = ts_vals[-1]

    horizon_points: list[PredictiveHorizonPoint] = []
    phi_trend = 0.85
    for k in range(1, horizon_steps + 1):
        h_s = round(k * step_s, 3)
        pred_h = holt_preds[k - 1]
        # Horizon uncertainty widens proportional to sqrt(k) over empirical residuals
        scale = math.sqrt(k)
        w80 = q80_base * scale
        w95 = q95_base * scale
        damped_linear = max(0.0, ols_level + ols_slope * step_s * sum(phi_trend**j for j in range(1, k + 1)))
        horizon_points.append(
            PredictiveHorizonPoint(
                horizon_s=h_s,
                target_timestamp_s=round(t0 + h_s, 4),
                predicted_occupancy=round(pred_h, 3),
                lower_80=round(max(0.0, pred_h - w80), 3),
                upper_80=round(pred_h + w80, 3),
                lower_95=round(max(0.0, pred_h - w95), 3),
                upper_95=round(pred_h + w95, 3),
                persistence_baseline=round(max(0.0, last_y), 3),
                damped_trend_baseline=round(damped_linear, 3),
            )
        )

    return OccupancyForecastResult(
        status="EXPERIMENTAL",
        model_name="damped_holt_conformal",
        scope_kind="zone" if scope_kind == "zone" else "scene",
        scope_id=scope_id,
        horizon_s=horizon_s,
        step_s=step_s,
        origin_timestamp_s=round(t0, 4),
        origin_occupancy=round(last_y, 3),
        recent_slope_per_s=round(holt_slope, 4),
        contiguous_points=len(segment),
        residual_mae=res_mae,
        residual_rmse=res_rmse,
        interval_method="walk_forward_empirical_quantile_sqrt_steps",
        unavailable_reason=None,
        limitations=[
            "Short-horizon extrapolation assumes recent movement trend persists smoothly; sudden crowd arrivals/dispersals are outside model observability.",
            "Nominal 80% and 95% bands use trailing one-step residuals with heuristic horizon scaling. Actual coverage varies by source and horizon.",
        ],
        points=horizon_points,
    )
