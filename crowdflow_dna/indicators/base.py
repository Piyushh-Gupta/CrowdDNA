"""Base class for interpretable crowd-risk indicators.

Implements state machines, threshold hysteresis, temporal persistence gating,
and structured evidence explanations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import Optional, Tuple

from crowdflow_dna.indicators.schemas import (
    IndicatorResult,
    IndicatorState,
    IndicatorThresholds,
)
from crowdflow_dna.measurement.schemas import (
    DensityMeasurement,
    FrameCountMeasurement,
    RegionMeasurement,
    WindowAggregateMeasurement,
)

logger = logging.getLogger(__name__)


class BaseIndicator(ABC):
    """Abstract base class for all deterministic crowd risk indicators."""

    def __init__(
        self,
        indicator_id: str,
        name: str,
        description: str,
        unit: str,
        thresholds: IndicatorThresholds,
        requires_calibration: bool = False,
    ) -> None:
        """Initializes the base indicator.

        Args:
            indicator_id: Unique string identifier (e.g., 'IND_OCCUPANCY').
            name: Human-readable display name.
            description: Concise description of the indicator purpose.
            unit: Unit of measurement (e.g., 'ratio', 'ped/s', 'px/s').
            thresholds: Hysteresis-enabled threshold configuration.
            requires_calibration: If True, indicator strictly requires validated physical calibration.
        """
        self.indicator_id = str(indicator_id)
        self.name = str(name)
        self.description = str(description)
        self.unit = str(unit)
        self.thresholds = thresholds
        self.requires_calibration = bool(requires_calibration)

        # Internal state tracking for hysteresis, persistence, and dropout decay
        self._current_state = IndicatorState.NORMAL
        self._consecutive_elevated_count = 0
        self._consecutive_high_count = 0
        self._consecutive_critical_count = 0
        self._consecutive_missing_count = 0

    def reset(self) -> None:
        """Resets indicator state to NORMAL."""
        self._current_state = IndicatorState.NORMAL
        self._consecutive_elevated_count = 0
        self._consecutive_high_count = 0
        self._consecutive_critical_count = 0
        self._consecutive_missing_count = 0

    def _record_missing_data(self, max_missing_before_reset: int = 3) -> None:
        """Clear pending escalation streaks and reset stale state across prolonged gaps."""
        self._consecutive_missing_count += 1
        self._consecutive_elevated_count = 0
        self._consecutive_high_count = 0
        self._consecutive_critical_count = 0
        if self._consecutive_missing_count >= max_missing_before_reset:
            self._current_state = IndicatorState.NORMAL

    @abstractmethod
    def evaluate(
        self,
        region_id: str,
        frame_count: Optional[FrameCountMeasurement],
        region_measurement: Optional[RegionMeasurement],
        density_measurement: Optional[DensityMeasurement],
        window_aggregate: Optional[WindowAggregateMeasurement],
    ) -> IndicatorResult:
        """Computes the indicator state and evidence from incoming measurements."""
        pass

    def _apply_hysteresis_state_machine(self, raw_value: float) -> Tuple[IndicatorState, int]:
        """Applies hysteresis and persistence rules to transition states.

        Returns:
            Tuple of (new_state, persistence_count).
        """
        self._consecutive_missing_count = 0
        p_required = self.thresholds.persistence_frames
        th = self.thresholds

        # 1. State: CRITICAL
        if self._current_state == IndicatorState.CRITICAL:
            if raw_value >= th.critical_release:
                # Remains CRITICAL
                self._consecutive_critical_count += 1
                return IndicatorState.CRITICAL, self._consecutive_critical_count
            else:
                self._consecutive_critical_count = 0
                if raw_value >= th.high_release:
                    self._current_state = IndicatorState.HIGH
                    return IndicatorState.HIGH, self._consecutive_high_count
                elif raw_value >= th.elevated_release:
                    self._current_state = IndicatorState.ELEVATED
                    return IndicatorState.ELEVATED, self._consecutive_elevated_count
                else:
                    self._current_state = IndicatorState.NORMAL
                    return IndicatorState.NORMAL, 0

        # 2. State: HIGH
        elif self._current_state == IndicatorState.HIGH:
            if raw_value >= th.critical_trigger:
                self._consecutive_critical_count += 1
                if self._consecutive_critical_count >= p_required:
                    self._current_state = IndicatorState.CRITICAL
                    return IndicatorState.CRITICAL, self._consecutive_critical_count
                return IndicatorState.HIGH, self._consecutive_high_count
            elif raw_value >= th.high_release:
                self._consecutive_critical_count = 0
                self._consecutive_high_count += 1
                return IndicatorState.HIGH, self._consecutive_high_count
            else:
                self._consecutive_critical_count = 0
                self._consecutive_high_count = 0
                if raw_value >= th.elevated_release:
                    self._current_state = IndicatorState.ELEVATED
                    return IndicatorState.ELEVATED, self._consecutive_elevated_count
                else:
                    self._current_state = IndicatorState.NORMAL
                    return IndicatorState.NORMAL, 0

        # 3. State: ELEVATED
        elif self._current_state == IndicatorState.ELEVATED:
            if raw_value >= th.critical_trigger:
                self._consecutive_critical_count += 1
                self._consecutive_high_count += 1
                if self._consecutive_critical_count >= p_required:
                    self._current_state = IndicatorState.CRITICAL
                    return IndicatorState.CRITICAL, self._consecutive_critical_count
                elif self._consecutive_high_count >= p_required:
                    self._current_state = IndicatorState.HIGH
                    return IndicatorState.HIGH, self._consecutive_high_count
                return IndicatorState.ELEVATED, self._consecutive_elevated_count
            elif raw_value >= th.high_trigger:
                self._consecutive_critical_count = 0
                self._consecutive_high_count += 1
                if self._consecutive_high_count >= p_required:
                    self._current_state = IndicatorState.HIGH
                    return IndicatorState.HIGH, self._consecutive_high_count
                return IndicatorState.ELEVATED, self._consecutive_elevated_count
            elif raw_value >= th.elevated_release:
                self._consecutive_critical_count = 0
                self._consecutive_high_count = 0
                self._consecutive_elevated_count += 1
                return IndicatorState.ELEVATED, self._consecutive_elevated_count
            else:
                self._consecutive_critical_count = 0
                self._consecutive_high_count = 0
                self._consecutive_elevated_count = 0
                self._current_state = IndicatorState.NORMAL
                return IndicatorState.NORMAL, 0

        # 4. State: NORMAL
        else:
            if raw_value >= th.critical_trigger:
                self._consecutive_critical_count += 1
                self._consecutive_high_count += 1
                self._consecutive_elevated_count += 1
                if self._consecutive_critical_count >= p_required:
                    self._current_state = IndicatorState.CRITICAL
                    return IndicatorState.CRITICAL, self._consecutive_critical_count
                elif self._consecutive_high_count >= p_required:
                    self._current_state = IndicatorState.HIGH
                    return IndicatorState.HIGH, self._consecutive_high_count
                else:
                    self._current_state = IndicatorState.ELEVATED
                    return IndicatorState.ELEVATED, self._consecutive_elevated_count
            elif raw_value >= th.high_trigger:
                self._consecutive_critical_count = 0
                self._consecutive_high_count += 1
                self._consecutive_elevated_count += 1
                if self._consecutive_high_count >= p_required:
                    self._current_state = IndicatorState.HIGH
                    return IndicatorState.HIGH, self._consecutive_high_count
                else:
                    self._current_state = IndicatorState.ELEVATED
                    return IndicatorState.ELEVATED, self._consecutive_elevated_count
            elif raw_value >= th.elevated_trigger:
                self._consecutive_critical_count = 0
                self._consecutive_high_count = 0
                self._consecutive_elevated_count += 1
                self._current_state = IndicatorState.ELEVATED
                return IndicatorState.ELEVATED, self._consecutive_elevated_count
            else:
                self._consecutive_critical_count = 0
                self._consecutive_high_count = 0
                self._consecutive_elevated_count = 0
                self._current_state = IndicatorState.NORMAL
                return IndicatorState.NORMAL, 0
