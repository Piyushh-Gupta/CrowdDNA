"""Concrete implementations of CrowdDNA's 8 interpretable crowd-risk indicators.

Provides deterministic, traceable rule evaluations for occupancy, accumulation,
movement stagnation, counter-flow, divergence, bottlenecks, instability, and composite
congestion warning.

All 8 indicators remain ``UNVALIDATED_EXPERIMENTAL_HEURISTIC``: missing inputs
(such as uninitialized velocity on frame 0 or incomplete temporal windows) fail
closed to ``INSUFFICIENT_DATA`` instead of emitting synthetic zeros or false
alerts, and ``confidence`` reports a traceable input data-sufficiency ratio
rather than a calibrated statistical probability.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from crowdflow_dna.indicators.base import BaseIndicator
from crowdflow_dna.indicators.schemas import (
    IndicatorResult,
    IndicatorState,
    IndicatorThresholds,
)
from crowdflow_dna.measurement.schemas import (
    DensityMeasurement,
    FrameCountMeasurement,
    MeasurementStatus,
    RegionMeasurement,
    WindowAggregateMeasurement,
)

logger = logging.getLogger(__name__)

VALIDATION_STATUS_EXPERIMENTAL = "UNVALIDATED_EXPERIMENTAL_HEURISTIC"


def _insufficient_result(
    ind: BaseIndicator,
    region_id: str,
    timestamp_s: float,
    window_duration_s: float,
    input_measurements: List[str],
    calculation_method: str,
    evidence: Dict[str, object],
    explanation: str,
) -> IndicatorResult:
    """Build a uniform fail-closed INSUFFICIENT_DATA result."""
    ind._record_missing_data()
    return IndicatorResult(
        indicator_id=ind.indicator_id,
        name=ind.name,
        description=ind.description,
        state=IndicatorState.INSUFFICIENT_DATA,
        value=0.0,
        unit=ind.unit,
        region_id=region_id,
        timestamp_s=timestamp_s,
        window_duration_s=window_duration_s,
        input_measurements=input_measurements,
        calculation_method=calculation_method,
        evidence=evidence,
        explanation=explanation,
        confidence=0.0,
        evidence_quality="UNAVAILABLE",
        confidence_semantics="UNAVAILABLE",
        validation_status=VALIDATION_STATUS_EXPERIMENTAL,
    )


def _velocity_sufficiency(rm: RegionMeasurement) -> Tuple[float, str]:
    """Compute traceable velocity data-sufficiency ratio for a region."""
    peds = max(0, int(rm.pedestrian_count))
    valid_vel = max(0, int(getattr(rm, "valid_velocity_count", peds)))
    if peds == 0:
        return 0.0, "UNAVAILABLE"
    ratio = min(1.0, valid_vel / peds)
    quality = "COMPLETE" if ratio >= 0.999 else ("PARTIAL" if ratio > 0.0 else "UNAVAILABLE")
    return round(ratio, 3), quality


class HighOccupancyIndicator(BaseIndicator):
    """Detects high localized crowd occupancy using image-space bounding-box coverage."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=0.35,
            high_trigger=0.55,
            critical_trigger=0.75,
            elevated_release=0.25,
            high_release=0.45,
            critical_release=0.65,
            persistence_frames=3,
        )
        super().__init__(
            indicator_id="IND_OCCUPANCY",
            name="High Local Occupancy",
            description="Evaluates pedestrian spatial concentration using bounding-box area coverage proxy.",
            unit="ratio",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.bbox_coverage_proxy"],
                calculation_method="Image-space bounding box area divided by region pixel area.",
                evidence={"status": "Region measurement missing or corrupt"},
                explanation="Insufficient measurement data to evaluate local occupancy.",
            )

        val = region_measurement.bbox_coverage_proxy
        state, p_count = self._apply_hysteresis_state_machine(val)
        suff = float(frame_count.quality_score) if frame_count else 1.0
        suff = round(min(1.0, max(0.0, suff)), 3)
        eq = "COMPLETE" if suff >= 0.8 else ("PARTIAL" if suff > 0.0 else "UNAVAILABLE")

        explanation = (
            f"Region '{region_id}' bbox coverage proxy is {val:.2f} "
            f"(Elevated >= {self.thresholds.elevated_trigger}, High >= {self.thresholds.high_trigger}, "
            f"Critical >= {self.thresholds.critical_trigger}). State: {state.value} (persisted {p_count} frames)."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 4),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=["region_measurement.bbox_coverage_proxy", "region_measurement.pedestrian_count"],
            calculation_method="Sum of pedestrian bbox areas intersecting ROI / total ROI pixel area.",
            evidence={
                "bbox_coverage_proxy": val,
                "pedestrian_count": region_measurement.pedestrian_count,
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )


class CrowdAccumulationIndicator(BaseIndicator):
    """Detects increasing crowd accumulation via linear regression slope dN/dt."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=1.0,
            high_trigger=2.5,
            critical_trigger=4.0,
            elevated_release=0.5,
            high_release=1.8,
            critical_release=3.0,
            persistence_frames=2,
        )
        super().__init__(
            indicator_id="IND_ACCUMULATION",
            name="Increasing Crowd Accumulation",
            description="Measures rate of change of pedestrian count over a temporal sliding window.",
            unit="ped/s",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        if (
            not window_aggregate
            or window_aggregate.status != MeasurementStatus.VALID
            or window_aggregate.duration_s <= 0.0
        ):
            obs = window_aggregate.total_frames_observed if window_aggregate else 0
            exp = window_aggregate.expected_frames if window_aggregate else 0
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["window_aggregate.count_trend_slope"],
                calculation_method="Ordinary least squares linear regression over sliding window.",
                evidence={
                    "status": "Temporal window warming up",
                    "observed_frames": obs,
                    "expected_frames": exp,
                },
                explanation="Insufficient window frames to evaluate accumulation slope.",
            )

        val = window_aggregate.count_trend_slope
        state, p_count = self._apply_hysteresis_state_machine(val)
        exp_f = max(1, int(window_aggregate.expected_frames))
        suff = round(min(1.0, float(window_aggregate.total_frames_observed) / exp_f), 3)
        eq = "COMPLETE" if suff >= 0.99 else "PARTIAL"

        explanation = (
            f"Pedestrian count accumulation rate is {val:+.2f} ped/s over {w_dur:.1f}s window. "
            f"State: {state.value}."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 3),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=["window_aggregate.count_trend_slope"],
            calculation_method="First-order linear regression slope dN/dt across temporal window.",
            evidence={
                "trend_slope_ped_s": val,
                "window_mean_count": window_aggregate.mean_count,
                "observed_frames": window_aggregate.total_frames_observed,
                "expected_frames": window_aggregate.expected_frames,
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )


class MovementReductionIndicator(BaseIndicator):
    """Detects sustained reduction in pedestrian movement (stagnation/queuing)."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=0.40,
            high_trigger=0.65,
            critical_trigger=0.85,
            elevated_release=0.30,
            high_release=0.50,
            critical_release=0.70,
            persistence_frames=3,
        )
        super().__init__(
            indicator_id="IND_MOVEMENT_REDUCTION",
            name="Sustained Movement Reduction",
            description="Evaluates fraction of velocity-initialized pedestrians moving below stagnation threshold.",
            unit="ratio",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        if (
            not region_measurement
            or region_measurement.status != MeasurementStatus.VALID
            or region_measurement.pedestrian_count == 0
            or not getattr(region_measurement, "has_valid_kinematics", True)
        ):
            reason = (
                "No tracked pedestrians in region"
                if (region_measurement and region_measurement.pedestrian_count == 0)
                else "Awaiting >=2 frames per track for valid velocity history"
            )
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.stagnant_ratio"],
                calculation_method="Count of velocity-valid pedestrians with speed < 5 px/s / valid velocity count.",
                evidence={
                    "status": reason,
                    "pedestrian_count": region_measurement.pedestrian_count if region_measurement else 0,
                    "valid_velocity_count": getattr(region_measurement, "valid_velocity_count", 0) if region_measurement else 0,
                },
                explanation=f"Insufficient motion history ({reason}) to evaluate velocity stagnation.",
            )

        val = region_measurement.stagnant_ratio
        state, p_count = self._apply_hysteresis_state_machine(val)
        suff, eq = _velocity_sufficiency(region_measurement)

        explanation = (
            f"Stagnant pedestrian ratio in '{region_id}' is {val:.2f} "
            f"(mean speed: {region_measurement.mean_speed_px_s:.1f} px/s). State: {state.value}."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 4),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=["region_measurement.stagnant_ratio", "region_measurement.mean_speed_px_s"],
            calculation_method="Proportion of velocity-initialized tracks with speed < 5 px/s threshold.",
            evidence={
                "stagnant_ratio": val,
                "mean_speed_px_s": region_measurement.mean_speed_px_s,
                "valid_velocity_count": getattr(region_measurement, "valid_velocity_count", region_measurement.pedestrian_count),
                "velocity_unavailable_count": getattr(region_measurement, "velocity_unavailable_count", 0),
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )


class CounterFlowIndicator(BaseIndicator):
    """Detects opposing pedestrian streams within a directional corridor."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=0.20,
            high_trigger=0.35,
            critical_trigger=0.50,
            elevated_release=0.15,
            high_release=0.25,
            critical_release=0.40,
            persistence_frames=2,
        )
        super().__init__(
            indicator_id="IND_COUNTER_FLOW",
            name="Counter-Flow Intensity",
            description="Identifies opposing pedestrian movement vectors relative to dominant regional direction.",
            unit="ratio",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        if (
            not region_measurement
            or region_measurement.status != MeasurementStatus.VALID
            or not getattr(region_measurement, "has_valid_kinematics", True)
            or not getattr(region_measurement, "has_valid_directional_flow", True)
            or region_measurement.pedestrian_count < 2
        ):
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.counterflow_ratio"],
                calculation_method="Cosine similarity dot product against dominant heading (requires >=2 moving vectors).",
                evidence={
                    "status": "Requires >=2 tracks with valid non-zero velocity vectors",
                    "moving_track_count": getattr(region_measurement, "moving_track_count", 0) if region_measurement else 0,
                },
                explanation="Insufficient moving velocity vectors to evaluate counter-flow intensity.",
            )

        val = region_measurement.counterflow_ratio
        state, p_count = self._apply_hysteresis_state_machine(val)
        suff, eq = _velocity_sufficiency(region_measurement)

        explanation = (
            f"Counter-flow proportion in '{region_id}' is {val:.2f} "
            f"(flow order param: {region_measurement.flow_order_param:.2f}). State: {state.value}."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 4),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=["region_measurement.counterflow_ratio", "region_measurement.flow_order_param"],
            calculation_method="Fraction of moving pedestrians with velocity dot product < -0.2 against mean flow.",
            evidence={
                "counterflow_ratio": val,
                "flow_order_param": region_measurement.flow_order_param,
                "moving_track_count": getattr(region_measurement, "moving_track_count", region_measurement.pedestrian_count),
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )


class MovementDivergenceIndicator(BaseIndicator):
    """Detects disordered flow or spatial divergence / turbulence."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=0.40,
            high_trigger=0.60,
            critical_trigger=0.80,
            elevated_release=0.30,
            high_release=0.45,
            critical_release=0.65,
            persistence_frames=2,
        )
        super().__init__(
            indicator_id="IND_DIVERGENCE",
            name="Movement Flow Divergence",
            description="Evaluates macroscopic movement disorder (1 - Flow Order Parameter).",
            unit="index",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        if (
            not region_measurement
            or region_measurement.status != MeasurementStatus.VALID
            or not getattr(region_measurement, "has_valid_kinematics", True)
            or not getattr(region_measurement, "has_valid_directional_flow", True)
            or region_measurement.pedestrian_count < 2
        ):
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.flow_order_param"],
                calculation_method="1.0 - flow_order_parameter (requires >=2 moving velocity vectors).",
                evidence={
                    "status": "Requires >=2 tracks with valid moving velocity vectors",
                    "moving_track_count": getattr(region_measurement, "moving_track_count", 0) if region_measurement else 0,
                },
                explanation="Insufficient moving velocity vectors to compute flow divergence.",
            )

        order_p = region_measurement.flow_order_param
        val = max(0.0, min(1.0, 1.0 - order_p))
        state, p_count = self._apply_hysteresis_state_machine(val)
        suff, eq = _velocity_sufficiency(region_measurement)

        explanation = (
            f"Flow disorder index in '{region_id}' is {val:.2f} "
            f"(order param: {order_p:.2f}). State: {state.value}."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 4),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=["region_measurement.flow_order_param"],
            calculation_method="Disorder metric 1.0 - ||sum(unit_v)|| / N.",
            evidence={
                "disorder_index": val,
                "flow_order_param": order_p,
                "moving_track_count": getattr(region_measurement, "moving_track_count", region_measurement.pedestrian_count),
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )


class PersistentBottleneckIndicator(BaseIndicator):
    """Detects joint occurrence of high density and velocity stagnation (bottleneck formation)."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=0.20,
            high_trigger=0.35,
            critical_trigger=0.55,
            elevated_release=0.15,
            high_release=0.25,
            critical_release=0.45,
            persistence_frames=3,
        )
        super().__init__(
            indicator_id="IND_BOTTLENECK",
            name="Persistent Bottleneck Formation",
            description="Measures joint co-occurrence of high coverage proxy and movement stagnation.",
            unit="index",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        if (
            not region_measurement
            or region_measurement.status != MeasurementStatus.VALID
            or region_measurement.pedestrian_count == 0
            or not getattr(region_measurement, "has_valid_kinematics", True)
        ):
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.bbox_coverage_proxy", "region_measurement.stagnant_ratio"],
                calculation_method="bbox_coverage_proxy * stagnant_ratio (requires valid kinematics).",
                evidence={"status": "Awaiting valid velocity history for bottleneck co-occurrence"},
                explanation="Insufficient kinematic data to compute bottleneck formation index.",
            )

        cov = region_measurement.bbox_coverage_proxy
        stag = region_measurement.stagnant_ratio
        val = cov * stag
        state, p_count = self._apply_hysteresis_state_machine(val)
        suff, eq = _velocity_sufficiency(region_measurement)

        explanation = (
            f"Bottleneck co-occurrence index in '{region_id}' is {val:.2f} "
            f"(coverage: {cov:.2f}, stagnation: {stag:.2f}). State: {state.value}."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 4),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=["region_measurement.bbox_coverage_proxy", "region_measurement.stagnant_ratio"],
            calculation_method="Multiplicative interaction of spatial occupancy and velocity stagnation.",
            evidence={
                "bottleneck_index": val,
                "bbox_coverage_proxy": cov,
                "stagnant_ratio": stag,
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )


class FlowInstabilityIndicator(BaseIndicator):
    """Detects turbulence and rapid velocity variance in crowd motion."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=0.30,
            high_trigger=0.50,
            critical_trigger=0.70,
            elevated_release=0.20,
            high_release=0.40,
            critical_release=0.60,
            persistence_frames=2,
        )
        super().__init__(
            indicator_id="IND_FLOW_INSTABILITY",
            name="Flow Instability and Turbulence",
            description="Evaluates speed variance and turbulence in crowd movement.",
            unit="index",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        win_meta = getattr(window_aggregate, "metadata", {}) or {}
        has_win_kin = win_meta.get("has_valid_kinematics", True) if window_aggregate else False

        if (
            not window_aggregate
            or window_aggregate.status != MeasurementStatus.VALID
            or not has_win_kin
        ):
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["window_aggregate.speed_variance_px_s"],
                calculation_method="Normalized coefficient of variation of speed.",
                evidence={"status": "Window kinematic history incomplete"},
                explanation="Insufficient kinematic window data to compute flow instability.",
            )

        mean_spd = window_aggregate.mean_speed_px_s
        var_spd = window_aggregate.speed_variance_px_s
        cv = (var_spd ** 0.5) / max(5.0, mean_spd)
        val = min(1.0, float(cv))
        state, p_count = self._apply_hysteresis_state_machine(val)

        exp_f = max(1, int(window_aggregate.expected_frames))
        suff = round(min(1.0, float(window_aggregate.total_frames_observed) / exp_f), 3)
        eq = "COMPLETE" if suff >= 0.99 else "PARTIAL"

        explanation = (
            f"Flow instability coefficient of variation is {val:.2f} "
            f"(mean speed: {mean_spd:.1f} px/s, variance: {var_spd:.1f}). State: {state.value}."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 4),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=["window_aggregate.speed_variance_px_s", "window_aggregate.mean_speed_px_s"],
            calculation_method="Standard deviation of velocity / max(5.0, mean speed).",
            evidence={
                "instability_index": val,
                "mean_speed_px_s": mean_spd,
                "speed_variance_px_s": var_spd,
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )


class CombinedCongestionIndicator(BaseIndicator):
    """Composite risk warning synthesizing available occupancy, accumulation, stagnation, and counter-flow."""

    def __init__(self, thresholds: Optional[IndicatorThresholds] = None) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=0.35,
            high_trigger=0.60,
            critical_trigger=0.80,
            elevated_release=0.25,
            high_release=0.50,
            critical_release=0.70,
            persistence_frames=3,
        )
        super().__init__(
            indicator_id="IND_COMBINED_CONGESTION",
            name="Combined Congestion Risk Warning",
            description="Weighted composite over available spatial, temporal, stagnation, and counter-flow components.",
            unit="risk_index",
            thresholds=th,
            requires_calibration=False,
        )

    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        t_s = frame_count.timestamp_s if frame_count else 0.0
        w_dur = window_aggregate.duration_s if window_aggregate else round(t_s, 3)

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["composite_subsystem_metrics"],
                calculation_method="Renormalized composite over available occupancy, accumulation, stagnation, counterflow.",
                evidence={"status": "Region measurements missing"},
                explanation="Insufficient data to compute composite congestion warning.",
            )

        cov = region_measurement.bbox_coverage_proxy
        cov_norm = min(1.0, cov / 0.70)
        kin_avail = bool(
            region_measurement.pedestrian_count > 0
            and getattr(region_measurement, "has_valid_kinematics", True)
        )
        dir_avail = bool(
            kin_avail
            and region_measurement.pedestrian_count >= 2
            and getattr(region_measurement, "has_valid_directional_flow", True)
        )
        win_avail = bool(
            window_aggregate is not None and window_aggregate.status == MeasurementStatus.VALID
        )

        weighted_sum = 0.30 * cov_norm
        weight_total = 0.30
        avail_names = ["coverage"]
        unavail_names: List[str] = []

        accel: Optional[float] = None
        if win_avail and window_aggregate is not None:
            accel = min(1.0, max(0.0, window_aggregate.count_trend_slope / 3.0))
            weighted_sum += 0.25 * accel
            weight_total += 0.25
            avail_names.append("accumulation")
        else:
            unavail_names.append("accumulation")

        stag: Optional[float] = None
        if kin_avail:
            stag = region_measurement.stagnant_ratio
            weighted_sum += 0.25 * stag
            weight_total += 0.25
            avail_names.append("stagnation")
        else:
            unavail_names.append("stagnation")

        cflow: Optional[float] = None
        if dir_avail:
            cflow = region_measurement.counterflow_ratio
            weighted_sum += 0.20 * min(1.0, cflow / 0.50)
            weight_total += 0.20
            avail_names.append("counterflow")
        else:
            unavail_names.append("counterflow")

        if len(avail_names) < 2:
            return _insufficient_result(
                self,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["composite_subsystem_metrics"],
                calculation_method="Requires >=2 valid component signals (occupancy + kinematics/window).",
                evidence={
                    "status": "Composite requires >=2 valid components (awaiting motion/window history)",
                    "available_components": avail_names,
                    "unavailable_components": unavail_names,
                    "coverage_component": cov,
                },
                explanation=(
                    "Insufficient multi-signal history to compute composite index "
                    f"(only {', '.join(avail_names)} observed)."
                ),
            )

        val = float(min(1.0, max(0.0, weighted_sum / max(1e-6, weight_total))))
        state, p_count = self._apply_hysteresis_state_machine(val)
        suff = round(len(avail_names) / 4.0, 3)
        eq = "COMPLETE" if len(avail_names) == 4 else "PARTIAL"

        explanation = (
            f"Combined congestion index in '{region_id}' is {val:.2f} "
            f"[{len(avail_names)}/4 components active: {', '.join(avail_names)}]. "
            f"State: {state.value} (persisted {p_count} frames)."
        )

        return IndicatorResult(
            indicator_id=self.indicator_id,
            name=self.name,
            description=self.description,
            state=state,
            value=round(val, 4),
            unit=self.unit,
            region_id=region_id,
            timestamp_s=t_s,
            window_duration_s=w_dur,
            input_measurements=[
                "region_measurement.bbox_coverage_proxy",
                "window_aggregate.count_trend_slope",
                "region_measurement.stagnant_ratio",
                "region_measurement.counterflow_ratio",
            ],
            calculation_method="Renormalized weighted sum over available occupancy, accumulation, stagnation, and counterflow signals.",
            evidence={
                "composite_score": val,
                "coverage_component": cov,
                "accumulation_component": accel,
                "stagnation_component": stag,
                "counterflow_component": cflow,
                "window_available": win_avail,
                "available_components": avail_names,
                "unavailable_components": unavail_names,
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=suff,
            evidence_quality=eq,
            confidence_semantics="DATA_SUFFICIENCY_RATIO",
            validation_status=VALIDATION_STATUS_EXPERIMENTAL,
        )
