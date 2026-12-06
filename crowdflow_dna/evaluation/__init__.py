"""Scientific evaluation subsystem for CrowdDNA Milestone M3.

Provides:
- Data leakage prevention and partition audit (LeakageDetector).
- Empirical temporal block bootstrapping (BlockBootstrapper).
- Temporally subsampled hypothesis testing (SubsampledMcNemarTest).
- Probability calibration diagnostics (ExpectedCalibrationError).
"""

from __future__ import annotations

from crowdflow_dna.evaluation.leakage import (
    CameraLeakageError,
    DataLeakageError,
    LeakageAuditReport,
    LeakageDetector,
    LeakageViolation,
    ScalerLeakageError,
    TemporalInterval,
    TemporalLeakageError,
)
from crowdflow_dna.evaluation.statistical_tests import (
    BootstrapResult,
    BlockBootstrapper,
    CalibrationResult,
    ExpectedCalibrationError,
    McNemarResult,
    SubsampledMcNemarTest,
)

__all__ = [
    "DataLeakageError",
    "CameraLeakageError",
    "TemporalLeakageError",
    "ScalerLeakageError",
    "TemporalInterval",
    "LeakageViolation",
    "LeakageAuditReport",
    "LeakageDetector",
    "CalibrationResult",
    "ExpectedCalibrationError",
    "BootstrapResult",
    "BlockBootstrapper",
    "McNemarResult",
    "SubsampledMcNemarTest",
]
