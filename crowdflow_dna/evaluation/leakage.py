"""Scientific data leakage detector for CrowdDNA M3 evaluation.

Provides rigorous, automated checks to prevent benchmark overfitting and
unverifiable generalization claims:
1. Camera-level / Scene-level disjointness verification.
2. Temporal buffer isolation (minimum 30 seconds gap between train and eval).
3. Scaler isolation verification (normalization statistics fitted strictly on train).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Iterable, Sequence

import numpy as np

from crowdflow_dna.errors import CrowdFlowError

logger = logging.getLogger(__name__)


class DataLeakageError(CrowdFlowError):
    """Base exception raised when evaluation data leakage is detected."""

    pass


class CameraLeakageError(DataLeakageError):
    """Raised when cameras or scenes overlap between training and evaluation partitions."""

    pass


class TemporalLeakageError(DataLeakageError):
    """Raised when temporal sequences violate the minimum buffer isolation threshold."""

    pass


class ScalerLeakageError(DataLeakageError):
    """Raised when feature scalers are contaminated with validation or test statistics."""

    pass


@dataclass(frozen=True)
class TemporalInterval:
    """Represents a contiguous time interval for a video sequence or sliding window.

    Attributes:
        sequence_id: Identifier of the video sequence or window.
        start_time: Start timestamp or elapsed seconds.
        end_time: End timestamp or elapsed seconds.
        camera_id: Camera identifier (optional).
        session_id: Physical recording session identifier (optional).
    """

    sequence_id: str
    start_time: float
    end_time: float
    camera_id: str | None = None
    session_id: str | None = None

    def __post_init__(self) -> None:
        if self.end_time < self.start_time:
            raise ValueError(
                f"end_time ({self.end_time}) cannot be less than start_time ({self.start_time})"
            )


@dataclass(frozen=True)
class LeakageViolation:
    """Detailed record of an individual data leakage violation."""

    violation_type: str  # "camera_overlap", "temporal_buffer_violation", "scaler_contamination"
    description: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LeakageAuditReport:
    """Audit report aggregating results of scientific leakage checks."""

    is_leak_free: bool
    camera_disjoint: bool
    temporal_isolated: bool
    scaler_isolated: bool
    violations: list[LeakageViolation]
    summary: str

    def raise_if_leaks(self) -> None:
        """Raises a DataLeakageError subclass if any leakage violation is present."""
        if self.is_leak_free:
            return

        for violation in self.violations:
            if violation.violation_type == "camera_overlap":
                raise CameraLeakageError(violation.description)
            if violation.violation_type == "temporal_buffer_violation":
                raise TemporalLeakageError(violation.description)
            if violation.violation_type == "scaler_contamination":
                raise ScalerLeakageError(violation.description)

        raise DataLeakageError(f"Data leakage detected: {self.summary}")


class LeakageDetector:
    """Audits dataset splits and preprocessing for scientific leakage prevention.

    Enforces three non-negotiable invariants:
    1. Camera/Scene Disjointness: No camera ID appears in both train and evaluation sets.
    2. Temporal Buffer: Contiguous windows from the same camera/session must be separated
       by at least `min_temporal_buffer_seconds` (default: 30.0s).
    3. Scaler Isolation: Normalization statistics (mean, variance, min, max) must match
       the training distribution exclusively.
    """

    def __init__(
        self,
        min_temporal_buffer_seconds: float = 30.0,
        scaler_tolerance: float = 1e-4,
    ) -> None:
        """Initializes the LeakageDetector.

        Args:
            min_temporal_buffer_seconds: Minimum required temporal separation gap.
            scaler_tolerance: Maximum allowable difference when comparing scaler stats.
        """
        self.min_temporal_buffer_seconds = float(min_temporal_buffer_seconds)
        self.scaler_tolerance = float(scaler_tolerance)

    def check_camera_disjointness(
        self,
        train_cameras: Iterable[str],
        eval_cameras: Iterable[str] | dict[str, Iterable[str]],
        raise_on_violation: bool = False,
    ) -> list[LeakageViolation]:
        """Verifies that camera IDs in the training set do not appear in evaluation sets.

        Args:
            train_cameras: Collection of camera/scene IDs assigned to training.
            eval_cameras: Collection of evaluation camera IDs, or dict mapping
                partition names ('val', 'test') to camera collections.
            raise_on_violation: If True, raises CameraLeakageError immediately on overlap.

        Returns:
            List of LeakageViolation objects (empty if leak-free).
        """
        train_set = set(train_cameras)
        violations: list[LeakageViolation] = []

        if isinstance(eval_cameras, dict):
            eval_partitions = eval_cameras
        else:
            eval_partitions = {"evaluation": eval_cameras}

        for part_name, part_cams in eval_partitions.items():
            eval_set = set(part_cams)
            overlap = sorted(list(train_set.intersection(eval_set)))
            if overlap:
                msg = (
                    f"Camera disjointness violated: cameras {overlap} present in both "
                    f"training and '{part_name}' partition."
                )
                logger.warning(msg)
                violation = LeakageViolation(
                    violation_type="camera_overlap",
                    description=msg,
                    details={
                        "partition": part_name,
                        "overlapping_cameras": overlap,
                    },
                )
                violations.append(violation)
                if raise_on_violation:
                    raise CameraLeakageError(msg)

        return violations

    def check_temporal_buffer(
        self,
        train_intervals: Sequence[TemporalInterval | tuple[float, float]],
        eval_intervals: Sequence[TemporalInterval | tuple[float, float]],
        min_buffer_seconds: float | None = None,
        same_camera_only: bool = True,
        raise_on_violation: bool = False,
    ) -> list[LeakageViolation]:
        """Verifies that temporal intervals between train and eval satisfy the buffer gap.

        Args:
            train_intervals: Sequence of TemporalInterval or (start, end) tuples for training.
            eval_intervals: Sequence of TemporalInterval or (start, end) tuples for evaluation.
            min_buffer_seconds: Minimum required buffer in seconds (defaults to instance setting).
            same_camera_only: If True, buffer constraint is enforced only when intervals
                share the same camera_id or session_id. If False, enforced globally.
            raise_on_violation: If True, raises TemporalLeakageError immediately on breach.

        Returns:
            List of LeakageViolation objects (empty if leak-free).
        """
        buffer_req = self.min_temporal_buffer_seconds if min_buffer_seconds is None else min_buffer_seconds
        violations: list[LeakageViolation] = []

        norm_train = [self._normalize_interval(i, default_id=f"train_{idx}") for idx, i in enumerate(train_intervals)]
        norm_eval = [self._normalize_interval(i, default_id=f"eval_{idx}") for idx, i in enumerate(eval_intervals)]

        for t_int in norm_train:
            for e_int in norm_eval:
                # If same_camera_only, skip pairs with distinct cameras/sessions
                if same_camera_only:
                    if t_int.camera_id is not None and e_int.camera_id is not None:
                        if t_int.camera_id != e_int.camera_id:
                            continue
                    elif t_int.session_id is not None and e_int.session_id is not None:
                        if t_int.session_id != e_int.session_id:
                            continue

                # Calculate temporal gap
                overlap = (t_int.start_time <= e_int.end_time) and (e_int.start_time <= t_int.end_time)
                if overlap:
                    gap = 0.0
                    msg = (
                        f"Temporal overlap detected between train sequence '{t_int.sequence_id}' "
                        f"[{t_int.start_time:.1f}s, {t_int.end_time:.1f}s] and eval sequence "
                        f"'{e_int.sequence_id}' [{e_int.start_time:.1f}s, {e_int.end_time:.1f}s]."
                    )
                else:
                    if e_int.start_time >= t_int.end_time:
                        gap = e_int.start_time - t_int.end_time
                    else:
                        gap = t_int.start_time - e_int.end_time

                    if gap < buffer_req:
                        msg = (
                            f"Temporal buffer violation: gap of {gap:.2f}s between train sequence "
                            f"'{t_int.sequence_id}' and eval sequence '{e_int.sequence_id}' "
                            f"is less than required {buffer_req:.1f}s."
                        )
                    else:
                        continue

                violation = LeakageViolation(
                    violation_type="temporal_buffer_violation",
                    description=msg,
                    details={
                        "train_sequence": t_int.sequence_id,
                        "eval_sequence": e_int.sequence_id,
                        "train_interval": (t_int.start_time, t_int.end_time),
                        "eval_interval": (e_int.start_time, e_int.end_time),
                        "actual_gap_seconds": gap,
                        "required_buffer_seconds": buffer_req,
                    },
                )
                violations.append(violation)
                if raise_on_violation:
                    raise TemporalLeakageError(msg)

        return violations

    def check_scaler_isolation(
        self,
        scaler: Any,
        x_train: np.ndarray,
        x_eval: np.ndarray | None = None,
        x_combined: np.ndarray | None = None,
        tolerance: float | None = None,
        raise_on_violation: bool = False,
    ) -> list[LeakageViolation]:
        """Verifies that scaler parameters were fitted strictly on the training set.

        Detects if the scaler was mistakenly fitted on:
        - The combined (train + eval) dataset.
        - The evaluation set alone.
        - Any dataset differing from x_train.

        Args:
            scaler: Fitted scaler (e.g., StandardScaler, MinMaxScaler).
            x_train: 2D numpy array of training feature vectors.
            x_eval: Optional 2D numpy array of evaluation feature vectors.
            x_combined: Optional 2D numpy array of combined feature vectors.
            tolerance: Floating point absolute tolerance for comparisons.
            raise_on_violation: If True, raises ScalerLeakageError immediately on breach.

        Returns:
            List of LeakageViolation objects (empty if leak-free).
        """
        tol = self.scaler_tolerance if tolerance is None else tolerance
        violations: list[LeakageViolation] = []

        if x_combined is None and x_eval is not None:
            x_combined = np.vstack([x_train, x_eval])

        # 1. Check StandardScaler-like statistics (mean_, var_)
        if hasattr(scaler, "mean_"):
            actual_mean = np.asarray(scaler.mean_)
            expected_train_mean = np.mean(x_train, axis=0)

            # Check if scaler matches training mean
            if not np.allclose(actual_mean, expected_train_mean, atol=tol, rtol=1e-3):
                # Investigate if it matches combined or eval mean
                detail_msg = "Scaler mean does not match training data statistics."
                if x_combined is not None:
                    combined_mean = np.mean(x_combined, axis=0)
                    if np.allclose(actual_mean, combined_mean, atol=tol, rtol=1e-3):
                        detail_msg = (
                            "CRITICAL LEAKAGE: Scaler mean matches combined (train + eval) "
                            "dataset! Scaler was fitted across split boundaries."
                        )
                if x_eval is not None:
                    eval_mean = np.mean(x_eval, axis=0)
                    if np.allclose(actual_mean, eval_mean, atol=tol, rtol=1e-3):
                        detail_msg = (
                            "CRITICAL LEAKAGE: Scaler mean matches evaluation dataset alone!"
                        )

                msg = f"Scaler isolation violated: {detail_msg}"
                violation = LeakageViolation(
                    violation_type="scaler_contamination",
                    description=msg,
                    details={
                        "parameter": "mean_",
                        "max_difference": float(np.max(np.abs(actual_mean - expected_train_mean))),
                        "tolerance": tol,
                    },
                )
                violations.append(violation)
                if raise_on_violation:
                    raise ScalerLeakageError(msg)

        if hasattr(scaler, "var_"):
            actual_var = np.asarray(scaler.var_)
            expected_train_var = np.var(x_train, axis=0)
            if not np.allclose(actual_var, expected_train_var, atol=tol, rtol=1e-3):
                msg = (
                    "Scaler isolation violated: Scaler variance does not match training data. "
                    f"Max diff: {float(np.max(np.abs(actual_var - expected_train_var))):.6f}"
                )
                violation = LeakageViolation(
                    violation_type="scaler_contamination",
                    description=msg,
                    details={
                        "parameter": "var_",
                        "max_difference": float(np.max(np.abs(actual_var - expected_train_var))),
                        "tolerance": tol,
                    },
                )
                violations.append(violation)
                if raise_on_violation:
                    raise ScalerLeakageError(msg)

        # 2. Check MinMaxScaler-like statistics (data_min_, data_max_)
        if hasattr(scaler, "data_min_"):
            actual_min = np.asarray(scaler.data_min_)
            expected_train_min = np.min(x_train, axis=0)
            if not np.allclose(actual_min, expected_train_min, atol=tol):
                msg = "Scaler isolation violated: Scaler data_min_ does not match training data."
                violation = LeakageViolation(
                    violation_type="scaler_contamination",
                    description=msg,
                    details={
                        "parameter": "data_min_",
                        "max_difference": float(np.max(np.abs(actual_min - expected_train_min))),
                        "tolerance": tol,
                    },
                )
                violations.append(violation)
                if raise_on_violation:
                    raise ScalerLeakageError(msg)

        if hasattr(scaler, "data_max_"):
            actual_max = np.asarray(scaler.data_max_)
            expected_train_max = np.max(x_train, axis=0)
            if not np.allclose(actual_max, expected_train_max, atol=tol):
                msg = "Scaler isolation violated: Scaler data_max_ does not match training data."
                violation = LeakageViolation(
                    violation_type="scaler_contamination",
                    description=msg,
                    details={
                        "parameter": "data_max_",
                        "max_difference": float(np.max(np.abs(actual_max - expected_train_max))),
                        "tolerance": tol,
                    },
                )
                violations.append(violation)
                if raise_on_violation:
                    raise ScalerLeakageError(msg)

        return violations

    def audit_splits(
        self,
        train_cameras: Iterable[str],
        val_cameras: Iterable[str],
        test_cameras: Iterable[str],
        train_intervals: Sequence[TemporalInterval | tuple[float, float]] | None = None,
        val_intervals: Sequence[TemporalInterval | tuple[float, float]] | None = None,
        test_intervals: Sequence[TemporalInterval | tuple[float, float]] | None = None,
        scaler: Any | None = None,
        x_train: np.ndarray | None = None,
        x_val: np.ndarray | None = None,
        x_test: np.ndarray | None = None,
    ) -> LeakageAuditReport:
        """Runs a complete end-to-end scientific leakage audit across train, val, and test splits.

        Args:
            train_cameras: Camera IDs in training split.
            val_cameras: Camera IDs in validation split.
            test_cameras: Camera IDs in test split.
            train_intervals: Optional temporal intervals for training.
            val_intervals: Optional temporal intervals for validation.
            test_intervals: Optional temporal intervals for testing.
            scaler: Optional fitted scaler object to audit.
            x_train: Optional training features array.
            x_val: Optional validation features array.
            x_test: Optional test features array.

        Returns:
            LeakageAuditReport summarizing all findings.
        """
        all_violations: list[LeakageViolation] = []

        # 1. Camera Disjointness Checks
        cam_violations = self.check_camera_disjointness(
            train_cameras=train_cameras,
            eval_cameras={"validation": val_cameras, "test": test_cameras},
        )
        # Also check val vs test disjointness
        val_test_overlap = sorted(list(set(val_cameras).intersection(set(test_cameras))))
        if val_test_overlap:
            cam_violations.append(
                LeakageViolation(
                    violation_type="camera_overlap",
                    description=f"Val and Test partitions share cameras: {val_test_overlap}",
                    details={"overlapping_cameras": val_test_overlap},
                )
            )
        all_violations.extend(cam_violations)
        camera_ok = len(cam_violations) == 0

        # 2. Temporal Buffer Checks
        temporal_violations: list[LeakageViolation] = []
        if train_intervals is not None:
            if val_intervals is not None:
                temporal_violations.extend(
                    self.check_temporal_buffer(train_intervals, val_intervals)
                )
            if test_intervals is not None:
                temporal_violations.extend(
                    self.check_temporal_buffer(train_intervals, test_intervals)
                )
        all_violations.extend(temporal_violations)
        temporal_ok = len(temporal_violations) == 0

        # 3. Scaler Isolation Checks
        scaler_violations: list[LeakageViolation] = []
        if scaler is not None and x_train is not None:
            eval_arrs = [x for x in (x_val, x_test) if x is not None]
            x_eval_comb = np.vstack(eval_arrs) if eval_arrs else None
            scaler_violations.extend(
                self.check_scaler_isolation(
                    scaler=scaler,
                    x_train=x_train,
                    x_eval=x_eval_comb,
                )
            )
        all_violations.extend(scaler_violations)
        scaler_ok = len(scaler_violations) == 0

        is_leak_free = camera_ok and temporal_ok and scaler_ok
        if is_leak_free:
            summary = "PASSED: All scientific leakage checks verified. Zero cross-camera, temporal, or scaler leakage."
        else:
            summary = f"FAILED: {len(all_violations)} data leakage violation(s) detected."

        return LeakageAuditReport(
            is_leak_free=is_leak_free,
            camera_disjoint=camera_ok,
            temporal_isolated=temporal_ok,
            scaler_isolated=scaler_ok,
            violations=all_violations,
            summary=summary,
        )

    def _normalize_interval(
        self,
        interval: TemporalInterval | tuple[float, float],
        default_id: str,
    ) -> TemporalInterval:
        """Normalizes tuple or TemporalInterval to a TemporalInterval object."""
        if isinstance(interval, TemporalInterval):
            return interval
        if isinstance(interval, (tuple, list)) and len(interval) == 2:
            return TemporalInterval(
                sequence_id=default_id,
                start_time=float(interval[0]),
                end_time=float(interval[1]),
            )
        raise ValueError(f"Unsupported interval format: {interval}")
