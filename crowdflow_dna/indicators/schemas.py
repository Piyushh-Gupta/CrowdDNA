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


class EvidenceLevel(str, Enum):
    """Graduated scientific validation levels (never equates math checks with real safety)."""

    UNVALIDATED_EXPERIMENTAL_HEURISTIC = "UNVALIDATED_EXPERIMENTAL_HEURISTIC"
    IMPLEMENTATION_VERIFIED = "IMPLEMENTATION_VERIFIED"
    CONTROLLED_SCENARIO_VERIFIED = "CONTROLLED_SCENARIO_VERIFIED"
    REFERENCE_MEASUREMENT_EVALUATED = "REFERENCE_MEASUREMENT_EVALUATED"
    REAL_WORLD_BEHAVIOUR_EVALUATED = "REAL_WORLD_BEHAVIOUR_EVALUATED"


@dataclass(frozen=True)
class ScientificValidationRecord:
    """Structured per-indicator scientific validation and uncertainty provenance."""

    indicator_id: str
    evidence_level: EvidenceLevel
    achieved_dimensions: List[str]
    formula_version: str
    threshold_version: str
    dataset_coverage: List[str]
    evaluation_methodology: str
    sample_size: Dict[str, Any]
    reported_metrics: Dict[str, Any]
    known_failure_conditions: List[str]
    calibration_requirements: str
    human_validation_status: str = "PENDING_INDEPENDENT_HUMAN_ANNOTATIONS"
    last_evaluation_provenance: str = "Unbenchmarked default"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize record into JSON-safe dictionary."""
        return {
            "indicator_id": self.indicator_id,
            "evidence_level": self.evidence_level.value,
            "achieved_dimensions": list(self.achieved_dimensions),
            "formula_version": self.formula_version,
            "threshold_version": self.threshold_version,
            "dataset_coverage": list(self.dataset_coverage),
            "evaluation_methodology": self.evaluation_methodology,
            "sample_size": dict(self.sample_size),
            "reported_metrics": dict(self.reported_metrics),
            "known_failure_conditions": list(self.known_failure_conditions),
            "calibration_requirements": self.calibration_requirements,
            "human_validation_status": self.human_validation_status,
            "last_evaluation_provenance": self.last_evaluation_provenance,
        }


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
