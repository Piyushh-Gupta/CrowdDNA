"""Schemas and data models for CrowdDNA M3.5 Interpretable Indicators.

Defines indicator states, threshold configurations with hysteresis, evidence structures,
and standardized output contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class IndicatorState(str, Enum):
    """Discrete alert states for an indicator."""

    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class IndicatorThresholds:
    """Configurable thresholds with hysteresis support."""

    elevated_trigger: float
    high_trigger: float
    critical_trigger: float
    # Release thresholds for hysteresis (lower than triggers to prevent oscillation)
    elevated_release: float
    high_release: float
    critical_release: float
    # Minimum consecutive frames the condition must persist before state escalation
    persistence_frames: int = 3


@dataclass
class IndicatorResult:
    """Complete, self-explanatory result for a single indicator evaluation."""

    indicator_id: str
    name: str
    description: str
    state: IndicatorState
    value: float
    unit: str
    region_id: str
    timestamp_s: float
    window_duration_s: float
    input_measurements: List[str]
    calculation_method: str
    evidence: Dict[str, Any]
    explanation: str
    confidence: float  # Data-sufficiency ratio [0.0, 1.0] (NOT calibrated statistical accuracy)
    requires_calibration: bool = False
    evidence_quality: str = "COMPLETE"  # UNAVAILABLE, PARTIAL, COMPLETE
    confidence_semantics: str = "DATA_SUFFICIENCY_RATIO"
    validation_status: str = "UNVALIDATED_EXPERIMENTAL_HEURISTIC"
    metadata: Dict[str, Any] = field(default_factory=dict)
