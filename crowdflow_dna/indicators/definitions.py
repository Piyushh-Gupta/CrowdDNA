"""Concrete implementations of CrowdDNA's 8 interpretable crowd-risk indicators.

Provides deterministic, traceable rule evaluations for occupancy, accumulation,
movement stagnation, counter-flow, divergence, bottlenecks, instability, and composite
congestion warning.
"""

from __future__ import annotations

import logging
from typing import Optional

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


class HighOccupancyIndicator(BaseIndicator):
    """Detects high localized crowd occupancy using image-space bounding-box coverage."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.bbox_coverage_proxy"],
                calculation_method="Image-space bounding box area divided by region pixel area.",
                evidence={"status": "Region measurement missing or corrupt"},
                explanation="Insufficient measurement data to evaluate local occupancy.",
                confidence=0.0,
            )

        val = region_measurement.bbox_coverage_proxy
        state, p_count = self._apply_hysteresis_state_machine(val)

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
            confidence=0.90,
        )


class CrowdAccumulationIndicator(BaseIndicator):
    """Detects increasing crowd accumulation via linear regression slope dN/dt."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
        th = thresholds or IndicatorThresholds(
            elevated_trigger=1.0,   # +1.0 ped/s
            high_trigger=2.5,       # +2.5 ped/s
            critical_trigger=4.0,   # +4.0 ped/s
            elevated_release=0.5,
            high_release=1.8,
            critical_release=3.0,
            persistence_frames=2,
        )
        super().__init__(
            indicator_id="IND_ACCUMULATION",
            name="Increasing Crowd Accumulation",
            description="Measures rate of change of pedestrian count over a 3-5 second temporal window.",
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not window_aggregate or window_aggregate.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["window_aggregate.count_trend_slope"],
                calculation_method="Ordinary least squares linear regression over sliding window.",
                evidence={"status": "Temporal window data incomplete"},
                explanation="Insufficient window frames to evaluate accumulation slope.",
                confidence=0.0,
            )

        val = window_aggregate.count_trend_slope
        state, p_count = self._apply_hysteresis_state_machine(val)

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
            },
            explanation=explanation,
            confidence=0.88,
        )


class MovementReductionIndicator(BaseIndicator):
    """Detects sustained reduction in pedestrian movement (stagnation/queuing)."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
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
            description="Evaluates the fraction of pedestrians in region moving below stagnation velocity.",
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.stagnant_ratio"],
                calculation_method="Count of pedestrians with velocity < 5 px/s / region count.",
                evidence={"status": "Region data unavailable"},
                explanation="Insufficient data to compute velocity stagnation.",
                confidence=0.0,
            )

        val = region_measurement.stagnant_ratio
        state, p_count = self._apply_hysteresis_state_machine(val)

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
            calculation_method="Proportion of pedestrian tracks with displacement below 5 px/s threshold.",
            evidence={
                "stagnant_ratio": val,
                "mean_speed_px_s": region_measurement.mean_speed_px_s,
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=0.85,
        )


class CounterFlowIndicator(BaseIndicator):
    """Detects opposing pedestrian streams within a directional corridor."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.counterflow_ratio"],
                calculation_method="Cosine similarity dot product against dominant heading.",
                evidence={"status": "Region data unavailable"},
                explanation="Insufficient data to compute counter-flow intensity.",
                confidence=0.0,
            )

        val = region_measurement.counterflow_ratio
        state, p_count = self._apply_hysteresis_state_machine(val)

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
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=0.82,
        )


class MovementDivergenceIndicator(BaseIndicator):
    """Detects disordered flow or spatial divergence / turbulence."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.flow_order_param"],
                calculation_method="1.0 - flow_order_parameter.",
                evidence={"status": "Region data unavailable"},
                explanation="Insufficient data to compute flow divergence.",
                confidence=0.0,
            )

        # Disorder index: 1.0 - flow_order_param
        order_p = region_measurement.flow_order_param
        val = max(0.0, min(1.0, 1.0 - order_p)) if region_measurement.pedestrian_count >= 2 else 0.0
        state, p_count = self._apply_hysteresis_state_machine(val)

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
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=0.85,
        )


class PersistentBottleneckIndicator(BaseIndicator):
    """Detects joint occurrence of high density and velocity stagnation (bottleneck formation)."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["region_measurement.bbox_coverage_proxy", "region_measurement.stagnant_ratio"],
                calculation_method="bbox_coverage_proxy * stagnant_ratio.",
                evidence={"status": "Region data unavailable"},
                explanation="Insufficient data to compute bottleneck index.",
                confidence=0.0,
            )

        cov = region_measurement.bbox_coverage_proxy
        stag = region_measurement.stagnant_ratio
        val = cov * stag
        state, p_count = self._apply_hysteresis_state_machine(val)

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
            confidence=0.88,
        )


class FlowInstabilityIndicator(BaseIndicator):
    """Detects turbulence and rapid velocity variance in crowd motion."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not window_aggregate or window_aggregate.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["window_aggregate.speed_variance_px_s"],
                calculation_method="Normalized coefficient of variation of speed.",
                evidence={"status": "Window aggregate unavailable"},
                explanation="Insufficient data to compute flow instability.",
                confidence=0.0,
            )

        mean_spd = window_aggregate.mean_speed_px_s
        var_spd = window_aggregate.speed_variance_px_s
        # Normalized coefficient of variation
        cv = (var_spd ** 0.5) / max(5.0, mean_spd)
        val = min(1.0, float(cv))
        state, p_count = self._apply_hysteresis_state_machine(val)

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
            confidence=0.80,
        )


class CombinedCongestionIndicator(BaseIndicator):
    """Composite risk warning synthesizing occupancy, accumulation, stagnation, and turbulence."""

    def __init__(
        self,
        thresholds: Optional[IndicatorThresholds] = None,
    ) -> None:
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
            description="Transparent linear composite of occupancy, accumulation, stagnation, and turbulence.",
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
        w_dur = window_aggregate.duration_s if window_aggregate else 3.0

        if not region_measurement or region_measurement.status != MeasurementStatus.VALID:
            self._record_missing_data()
            return IndicatorResult(
                indicator_id=self.indicator_id,
                name=self.name,
                description=self.description,
                state=IndicatorState.INSUFFICIENT_DATA,
                value=0.0,
                unit=self.unit,
                region_id=region_id,
                timestamp_s=t_s,
                window_duration_s=w_dur,
                input_measurements=["composite_subsystem_metrics"],
                calculation_method="0.30*coverage + 0.25*accumulation + 0.25*stagnation + 0.20*turbulence.",
                evidence={"status": "Region measurements missing"},
                explanation="Insufficient data to compute composite congestion warning.",
                confidence=0.0,
            )

        cov = region_measurement.bbox_coverage_proxy
        stag = region_measurement.stagnant_ratio
        cflow = region_measurement.counterflow_ratio
        window_available = bool(
            window_aggregate is not None and window_aggregate.status == MeasurementStatus.VALID
        )
        accel = (
            min(1.0, max(0.0, window_aggregate.count_trend_slope / 3.0))
            if window_available
            else 0.0
        )

        # Weighted linear combination
        composite_score = (
            0.30 * min(1.0, cov / 0.70)
            + 0.25 * accel
            + 0.25 * stag
            + 0.20 * min(1.0, cflow / 0.50)
        )
        val = float(min(1.0, max(0.0, composite_score)))
        state, p_count = self._apply_hysteresis_state_machine(val)

        explanation = (
            f"Combined congestion index in '{region_id}' is {val:.2f} "
            f"[Coverage: {cov:.2f} (w=0.30), Trend: {accel:.2f} (w=0.25), "
            f"Stagnation: {stag:.2f} (w=0.25), Counterflow: {cflow:.2f} (w=0.20)]. "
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
            calculation_method="0.30*norm_coverage + 0.25*norm_accumulation + 0.25*stagnation + 0.20*norm_counterflow.",
            evidence={
                "composite_score": val,
                "coverage_component": cov,
                "accumulation_component": accel,
                "stagnation_component": stag,
                "counterflow_component": cflow,
                "window_available": window_available,
                "persistence_frames": p_count,
            },
            explanation=explanation,
            confidence=0.88 if window_available else 0.60,
        )
