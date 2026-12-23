"""Explainable historical-baseline temporal anomaly detector."""

from __future__ import annotations

import statistics
from typing import Sequence
from uuid import NAMESPACE_URL, uuid5

from crowdflow_dna.predictive.schemas import AnomalyFinding, TemporalFeaturePoint


def _flush_episode(
    episodes: list[AnomalyFinding],
    buf: list[TemporalFeaturePoint],
    *,
    kind: str,
    metric_name: str,
    metric_unit: str,
    persistence_s: float,
    calibrated: bool,
    artifact_id: str,
    explain_fn: callable,  # type: ignore[valid-type]
    limitations: list[str],
) -> None:
    if not buf:
        return
    start_t = buf[0].timestamp_s
    end_t = buf[-1].timestamp_s
    duration = max(0.0, end_t - start_t)
    if duration < persistence_s:
        return
    peak_pt = max(buf, key=lambda p: abs(p.robust_z or 0.0))
    peak_z = abs(peak_pt.robust_z or 0.0)
    severity = "critical" if peak_z >= 4.5 or duration >= max(persistence_s * 3.0, 10.0) else "warning"
    obs_val, base_med, base_mad, r_z, text = explain_fn(peak_pt, duration)
    episodes.append(
        AnomalyFinding(
            anomaly_id=str(uuid5(NAMESPACE_URL, f"crowddna:m912-anom:{artifact_id}:{kind}:{start_t:.3f}")),
            kind=kind,  # type: ignore[arg-type]
            severity=severity,  # type: ignore[arg-type]
            start_timestamp_s=round(start_t, 4),
            end_timestamp_s=round(end_t, 4),
            peak_timestamp_s=round(peak_pt.timestamp_s, 4),
            duration_s=round(duration, 3),
            metric_name=metric_name,
            metric_unit=metric_unit,
            observed_value=round(obs_val, 4),
            baseline_median=round(base_med, 4),
            baseline_mad=round(base_mad, 4),
            robust_z=round(r_z, 3),
            calibrated=calibrated,
            explanation=text,
            limitations=limitations,
        )
    )


def detect_temporal_anomalies(
    points: Sequence[TemporalFeaturePoint],
    *,
    artifact_id: str,
    z_threshold: float = 2.8,
    persistence_s: float = 1.5,
    calibrated: bool = False,
) -> list[AnomalyFinding]:
    """Identify sustained statistical anomalies in occupancy, accumulation slope, and movement pattern."""
    findings: list[AnomalyFinding] = []
    if len(points) < 6:
        return findings

    # 1. Occupancy Surge relative to causal trailing baseline
    occ_buf: list[TemporalFeaturePoint] = []
    for pt in points:
        if pt.gap_before:
            _flush_episode(
                findings,
                occ_buf,
                kind="occupancy_surge",
                metric_name="occupancy",
                metric_unit="pedestrians",
                persistence_s=persistence_s,
                calibrated=calibrated,
                artifact_id=artifact_id,
                explain_fn=lambda p, d: (
                    p.occupancy,
                    p.rolling_median or 0.0,
                    p.rolling_mad or 0.0,
                    p.robust_z or 0.0,
                    f"Observed occupancy reached {p.occupancy:.1f} vs causal baseline median "
                    f"{(p.rolling_median or 0.0):.1f} (MAD {(p.rolling_mad or 0.0):.1f}, z={(p.robust_z or 0.0):.2f}) for {d:.1f}s.",
                ),
                limitations=[
                    "Reflects image-space pedestrian count fluctuations relative to recent stream history.",
                ],
            )
            occ_buf = []
        if pt.robust_z is not None and pt.robust_z >= z_threshold and pt.occupancy >= 3.0:
            occ_buf.append(pt)
        else:
            _flush_episode(
                findings,
                occ_buf,
                kind="occupancy_surge",
                metric_name="occupancy",
                metric_unit="pedestrians",
                persistence_s=persistence_s,
                calibrated=calibrated,
                artifact_id=artifact_id,
                explain_fn=lambda p, d: (
                    p.occupancy,
                    p.rolling_median or 0.0,
                    p.rolling_mad or 0.0,
                    p.robust_z or 0.0,
                    f"Observed occupancy reached {p.occupancy:.1f} vs causal baseline median "
                    f"{(p.rolling_median or 0.0):.1f} (MAD {(p.rolling_mad or 0.0):.1f}, z={(p.robust_z or 0.0):.2f}) for {d:.1f}s.",
                ),
                limitations=[
                    "Reflects image-space pedestrian count fluctuations relative to recent stream history.",
                ],
            )
            occ_buf = []
    _flush_episode(
        findings,
        occ_buf,
        kind="occupancy_surge",
        metric_name="occupancy",
        metric_unit="pedestrians",
        persistence_s=persistence_s,
        calibrated=calibrated,
        artifact_id=artifact_id,
        explain_fn=lambda p, d: (
            p.occupancy,
            p.rolling_median or 0.0,
            p.rolling_mad or 0.0,
            p.robust_z or 0.0,
            f"Observed occupancy reached {p.occupancy:.1f} vs causal baseline median "
            f"{(p.rolling_median or 0.0):.1f} (MAD {(p.rolling_mad or 0.0):.1f}, z={(p.robust_z or 0.0):.2f}) for {d:.1f}s.",
        ),
        limitations=[
            "Reflects image-space pedestrian count fluctuations relative to recent stream history.",
        ],
    )

    # 2. Abnormal Positive Accumulation Slope (dN/dt)
    rates = [p.rate_of_change_per_s for p in points if p.rate_of_change_per_s is not None]
    if len(rates) >= 6:
        r_med = statistics.median(rates)
        r_mad = statistics.median(abs(v - r_med) for v in rates)
        r_scale = max(1.4826 * r_mad, 0.5)
        slope_buf: list[TemporalFeaturePoint] = []
        slope_z_map: dict[int, float] = {}
        for pt in points:
            if pt.gap_before or pt.rate_of_change_per_s is None:
                if slope_buf:
                    _emit_slope_finding(
                        findings,
                        slope_buf,
                        slope_z_map,
                        r_med,
                        r_mad,
                        persistence_s,
                        calibrated,
                        artifact_id,
                    )
                slope_buf = []
                continue
            rz = (pt.rate_of_change_per_s - r_med) / r_scale
            slope_z_map[pt.index] = rz
            if rz >= z_threshold and pt.rate_of_change_per_s > 0.5:
                slope_buf.append(pt)
            else:
                if slope_buf:
                    _emit_slope_finding(
                        findings,
                        slope_buf,
                        slope_z_map,
                        r_med,
                        r_mad,
                        persistence_s,
                        calibrated,
                        artifact_id,
                    )
                slope_buf = []
        if slope_buf:
            _emit_slope_finding(
                findings,
                slope_buf,
                slope_z_map,
                r_med,
                r_mad,
                persistence_s,
                calibrated,
                artifact_id,
            )

    # 3. Movement Pattern / Stagnation Shift (only where stagnant_ratio is present)
    stag_pts = [p for p in points if p.stagnant_ratio is not None]
    if len(stag_pts) >= 6:
        s_vals = [float(p.stagnant_ratio) for p in stag_pts if p.stagnant_ratio is not None]
        s_med = statistics.median(s_vals)
        s_mad = statistics.median(abs(v - s_med) for v in s_vals)
        s_scale = max(1.4826 * s_mad, 0.08)
        move_buf: list[TemporalFeaturePoint] = []
        move_z: dict[int, float] = {}
        for pt in points:
            if pt.gap_before or pt.stagnant_ratio is None:
                if move_buf:
                    _emit_movement_finding(
                        findings, move_buf, move_z, s_med, s_mad, persistence_s, calibrated, artifact_id
                    )
                move_buf = []
                continue
            rz = (pt.stagnant_ratio - s_med) / s_scale
            move_z[pt.index] = rz
            if rz >= z_threshold and pt.stagnant_ratio >= 0.45:
                move_buf.append(pt)
            else:
                if move_buf:
                    _emit_movement_finding(
                        findings, move_buf, move_z, s_med, s_mad, persistence_s, calibrated, artifact_id
                    )
                move_buf = []
        if move_buf:
            _emit_movement_finding(
                findings, move_buf, move_z, s_med, s_mad, persistence_s, calibrated, artifact_id
            )

    findings.sort(key=lambda item: (item.start_timestamp_s, item.kind))
    return findings


def _emit_slope_finding(
    findings: list[AnomalyFinding],
    buf: list[TemporalFeaturePoint],
    z_map: dict[int, float],
    med: float,
    mad: float,
    persistence_s: float,
    calibrated: bool,
    artifact_id: str,
) -> None:
    duration = max(0.0, buf[-1].timestamp_s - buf[0].timestamp_s)
    if duration < persistence_s:
        return
    peak_pt = max(buf, key=lambda p: z_map.get(p.index, 0.0))
    rz = z_map.get(peak_pt.index, 0.0)
    findings.append(
        AnomalyFinding(
            anomaly_id=str(
                uuid5(NAMESPACE_URL, f"crowddna:m912-anom:{artifact_id}:accumulation_spike:{buf[0].timestamp_s:.3f}")
            ),
            kind="accumulation_spike",
            severity="critical" if rz >= 4.5 else "warning",
            start_timestamp_s=round(buf[0].timestamp_s, 4),
            end_timestamp_s=round(buf[-1].timestamp_s, 4),
            peak_timestamp_s=round(peak_pt.timestamp_s, 4),
            duration_s=round(duration, 3),
            metric_name="rate_of_change_per_s",
            metric_unit="ped/s",
            observed_value=round(float(peak_pt.rate_of_change_per_s or 0.0), 4),
            baseline_median=round(med, 4),
            baseline_mad=round(mad, 4),
            robust_z=round(rz, 3),
            calibrated=calibrated,
            explanation=(
                f"Rapid count accumulation rate reached {(peak_pt.rate_of_change_per_s or 0.0):.2f} ped/s "
                f"vs sequence baseline median {med:.2f} ped/s (z={rz:.2f}) over {duration:.1f}s."
            ),
            limitations=[
                "Positive count rate-of-change can reflect post-occlusion detector recovery as well as real crowd inflow.",
            ],
        )
    )


def _emit_movement_finding(
    findings: list[AnomalyFinding],
    buf: list[TemporalFeaturePoint],
    z_map: dict[int, float],
    med: float,
    mad: float,
    persistence_s: float,
    calibrated: bool,
    artifact_id: str,
) -> None:
    duration = max(0.0, buf[-1].timestamp_s - buf[0].timestamp_s)
    if duration < persistence_s:
        return
    peak_pt = max(buf, key=lambda p: z_map.get(p.index, 0.0))
    rz = z_map.get(peak_pt.index, 0.0)
    findings.append(
        AnomalyFinding(
            anomaly_id=str(
                uuid5(NAMESPACE_URL, f"crowddna:m912-anom:{artifact_id}:movement_pattern_shift:{buf[0].timestamp_s:.3f}")
            ),
            kind="movement_pattern_shift",
            severity="warning",
            start_timestamp_s=round(buf[0].timestamp_s, 4),
            end_timestamp_s=round(buf[-1].timestamp_s, 4),
            peak_timestamp_s=round(peak_pt.timestamp_s, 4),
            duration_s=round(duration, 3),
            metric_name="stagnant_ratio",
            metric_unit="ratio",
            observed_value=round(float(peak_pt.stagnant_ratio or 0.0), 4),
            baseline_median=round(med, 4),
            baseline_mad=round(mad, 4),
            robust_z=round(rz, 3),
            calibrated=calibrated,
            explanation=(
                f"Low-movement ratio rose to {(peak_pt.stagnant_ratio or 0.0) * 100:.1f}% vs historical baseline "
                f"{med * 100:.1f}% (z={rz:.2f}) over {duration:.1f}s."
            ),
            limitations=[
                "Image-space velocity proxies cannot distinguish voluntary waiting/queuing from impeded crowd flow"
                + ("." if calibrated else " and remain uncalibrated in pixel space."),
            ],
        )
    )
