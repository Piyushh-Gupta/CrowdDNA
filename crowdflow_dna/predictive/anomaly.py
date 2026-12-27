"""Explainable historical-baseline temporal anomaly detector."""

from __future__ import annotations

from collections import deque
import statistics
from typing import Callable, Iterator, Sequence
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
    explain_fn: Callable[[TemporalFeaturePoint, float], tuple[float, float, float, float, str]],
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


def _is_segment_break(pt: TemporalFeaturePoint, prev_pt: TemporalFeaturePoint | None) -> bool:
    """Return True when continuity resets due to a gap or an occupancy basis switch."""
    if pt.gap_before:
        return True
    if prev_pt is None:
        return False
    return pt.occupancy_basis != prev_pt.occupancy_basis


def _explain_occupancy_surge(p: TemporalFeaturePoint, duration: float) -> tuple[float, float, float, float, str]:
    med = p.rolling_median or 0.0
    mad = p.rolling_mad or 0.0
    rz = p.robust_z or 0.0
    return (
        p.occupancy,
        med,
        mad,
        rz,
        f"Observed occupancy reached {p.occupancy:.1f} vs causal baseline median "
        f"{med:.1f} (MAD {mad:.1f}, z={rz:.2f}) for {duration:.1f}s.",
    )


def _flush_occupancy_surge(
    findings: list[AnomalyFinding],
    occ_buf: list[TemporalFeaturePoint],
    *,
    persistence_s: float,
    calibrated: bool,
    artifact_id: str,
) -> None:
    _flush_episode(
        findings,
        occ_buf,
        kind="occupancy_surge",
        metric_name="occupancy",
        metric_unit="pedestrians",
        persistence_s=persistence_s,
        calibrated=calibrated,
        artifact_id=artifact_id,
        explain_fn=_explain_occupancy_surge,
        limitations=[
            "Reflects image-space pedestrian count fluctuations relative to recent stream history.",
        ],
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
    prev_pt: TemporalFeaturePoint | None = None
    for pt in points:
        if not pt.valid:
            _flush_occupancy_surge(
                findings, occ_buf, persistence_s=persistence_s, calibrated=calibrated, artifact_id=artifact_id,
            )
            occ_buf = []
            prev_pt = None
            continue
        segment_break = _is_segment_break(pt, prev_pt)
        if segment_break:
            _flush_occupancy_surge(
                findings, occ_buf, persistence_s=persistence_s, calibrated=calibrated, artifact_id=artifact_id,
            )
            occ_buf = []
        basis_switched_without_gap = prev_pt is not None and not pt.gap_before and pt.occupancy_basis != prev_pt.occupancy_basis
        if (
            not basis_switched_without_gap
            and pt.robust_z is not None
            and pt.robust_z >= z_threshold
            and pt.occupancy >= 3.0
        ):
            occ_buf.append(pt)
        else:
            _flush_occupancy_surge(
                findings, occ_buf, persistence_s=persistence_s, calibrated=calibrated, artifact_id=artifact_id,
            )
            occ_buf = []
        prev_pt = pt
    _flush_occupancy_surge(
        findings, occ_buf, persistence_s=persistence_s, calibrated=calibrated, artifact_id=artifact_id,
    )

    # Each baseline precedes its candidate and restarts on a gap or occupancy basis switch.
    for metric, minimum, scale_floor, emit in (
        ("rate_of_change_per_s", 0.5, 0.5, _emit_slope_finding),
        ("stagnant_ratio", 0.45, 0.08, _emit_movement_finding),
    ):
        for episode, baselines in _causal_episodes(points, metric, minimum, scale_floor, z_threshold):
            peak = max(episode, key=lambda point: baselines[point.index][2])
            median, mad, _ = baselines[peak.index]
            z_scores = {idx: value[2] for idx, value in baselines.items()}
            emit(findings, episode, z_scores, median, mad, persistence_s, calibrated, artifact_id)

    findings.sort(key=lambda item: (item.start_timestamp_s, item.kind))
    return findings


def _causal_episodes(
    points: Sequence[TemporalFeaturePoint],
    metric: str,
    minimum: float,
    scale_floor: float,
    threshold: float,
) -> Iterator[tuple[list[TemporalFeaturePoint], dict[int, tuple[float, float, float]]]]:
    history: deque[float] = deque(maxlen=20)
    episode: list[TemporalFeaturePoint] = []
    baselines: dict[int, tuple[float, float, float]] = {}
    prev_pt: TemporalFeaturePoint | None = None
    for point in points:
        if not point.valid:
            history.clear()
            if episode:
                yield episode, baselines
                episode, baselines = [], {}
            prev_pt = None
            continue
        value = getattr(point, metric)
        if _is_segment_break(point, prev_pt) or value is None:
            history.clear()
            if episode:
                yield episode, baselines
                episode, baselines = [], {}
        hit = False
        if value is not None:
            if len(history) >= 6:
                median = statistics.median(history)
                mad = statistics.median(abs(sample - median) for sample in history)
                z_score = (value - median) / max(1.4826 * mad, scale_floor)
                if value >= minimum and z_score >= threshold:
                    hit = True
                    episode.append(point)
                    baselines[point.index] = (median, mad, z_score)
            history.append(value)
        if not hit and episode:
            yield episode, baselines
            episode, baselines = [], {}
        prev_pt = point
    if episode:
        yield episode, baselines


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
