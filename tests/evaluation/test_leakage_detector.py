"""Unit tests for the scientific data leakage detector.

Verifies:
1. Detection of cross-camera overlap across train, val, and test partitions.
2. Detection of adjacent-frame temporal leakage and buffer violations (< 30s).
3. Verification of clean, leak-free split configurations.
4. Detection of scaler contamination (fitting on eval or combined data).
5. Comprehensive audit report generation and exception raising.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from crowdflow_dna.evaluation.leakage import (
    CameraLeakageError,
    LeakageDetector,
    ScalerLeakageError,
    TemporalInterval,
    TemporalLeakageError,
)


class TestCameraDisjointness:
    """Tests for camera-level and scene-level partition disjointness."""

    def test_clean_camera_disjoint_splits(self) -> None:
        """Verifies that completely disjoint camera sets produce zero violations."""
        detector = LeakageDetector()
        train_cameras = ["PETS_View001", "PETS_View002", "MOT20_01"]
        eval_cameras = {
            "validation": ["PETS_View003"],
            "test": ["MOT20_02", "NYGC_Concourse01"],
        }

        violations = detector.check_camera_disjointness(train_cameras, eval_cameras)
        assert len(violations) == 0

    def test_detects_cross_camera_overlap_with_val(self) -> None:
        """Verifies detection when a training camera leaks into validation."""
        detector = LeakageDetector()
        train_cameras = ["PETS_View001", "PETS_View002", "MOT20_01"]
        eval_cameras = {
            "validation": ["PETS_View001"],  # Leaked camera
            "test": ["MOT20_02"],
        }

        violations = detector.check_camera_disjointness(train_cameras, eval_cameras)
        assert len(violations) == 1
        assert violations[0].violation_type == "camera_overlap"
        assert "PETS_View001" in violations[0].details["overlapping_cameras"]

    def test_detects_cross_camera_overlap_with_test(self) -> None:
        """Verifies detection when a training camera leaks into test partition."""
        detector = LeakageDetector()
        train_cameras = ["PETS_View001", "MOT20_01"]
        eval_cameras = {
            "test": ["MOT20_01"],  # Leaked camera
        }

        violations = detector.check_camera_disjointness(train_cameras, eval_cameras)
        assert len(violations) == 1
        assert violations[0].details["overlapping_cameras"] == ["MOT20_01"]

    def test_raise_on_camera_violation(self) -> None:
        """Verifies CameraLeakageError is raised when raise_on_violation=True."""
        detector = LeakageDetector()
        train_cameras = ["CamA", "CamB"]
        eval_cameras = ["CamB", "CamC"]

        with pytest.raises(CameraLeakageError) as exc_info:
            detector.check_camera_disjointness(
                train_cameras, eval_cameras, raise_on_violation=True
            )
        assert "CamB" in str(exc_info.value)


class TestTemporalBufferIsolation:
    """Tests for temporal buffer gap and adjacent-frame leakage detection."""

    def test_clean_temporal_buffer_satisfies_threshold(self) -> None:
        """Verifies clean temporal intervals separated by >= 30 seconds pass without violations."""
        detector = LeakageDetector(min_temporal_buffer_seconds=30.0)
        # Train: 0s to 100s, Eval: 140s to 240s -> gap is 40s (>= 30s)
        train_intervals = [
            TemporalInterval(sequence_id="seq_tr_1", start_time=0.0, end_time=100.0, camera_id="Cam1")
        ]
        eval_intervals = [
            TemporalInterval(sequence_id="seq_ev_1", start_time=140.0, end_time=240.0, camera_id="Cam1")
        ]

        violations = detector.check_temporal_buffer(train_intervals, eval_intervals)
        assert len(violations) == 0

    def test_detects_temporal_buffer_breach(self) -> None:
        """Verifies detection when gap between sequences is strictly less than 30s."""
        detector = LeakageDetector(min_temporal_buffer_seconds=30.0)
        # Train: 0s to 100s, Eval: 110s to 200s -> gap is 10s (< 30s)
        train_intervals = [
            TemporalInterval(sequence_id="seq_tr_1", start_time=0.0, end_time=100.0, camera_id="Cam1")
        ]
        eval_intervals = [
            TemporalInterval(sequence_id="seq_ev_1", start_time=110.0, end_time=200.0, camera_id="Cam1")
        ]

        violations = detector.check_temporal_buffer(train_intervals, eval_intervals)
        assert len(violations) == 1
        assert violations[0].violation_type == "temporal_buffer_violation"
        assert violations[0].details["actual_gap_seconds"] == 10.0
        assert violations[0].details["required_buffer_seconds"] == 30.0

    def test_detects_direct_temporal_overlap(self) -> None:
        """Verifies detection when train and eval sequences overlap directly in time."""
        detector = LeakageDetector(min_temporal_buffer_seconds=30.0)
        # Train: 50s to 150s, Eval: 120s to 200s -> direct 30s overlap!
        train_intervals = [
            TemporalInterval(sequence_id="seq_tr_1", start_time=50.0, end_time=150.0, camera_id="Cam1")
        ]
        eval_intervals = [
            TemporalInterval(sequence_id="seq_ev_1", start_time=120.0, end_time=200.0, camera_id="Cam1")
        ]

        violations = detector.check_temporal_buffer(train_intervals, eval_intervals)
        assert len(violations) == 1
        assert violations[0].details["actual_gap_seconds"] == 0.0

    def test_same_camera_filter_ignores_different_cameras(self) -> None:
        """Verifies that intervals with small gap across completely different cameras do not trigger violations."""
        detector = LeakageDetector(min_temporal_buffer_seconds=30.0)
        # Even though timestamps are close (10s gap), cameras are different!
        train_intervals = [
            TemporalInterval(sequence_id="seq_tr_1", start_time=0.0, end_time=100.0, camera_id="CamA")
        ]
        eval_intervals = [
            TemporalInterval(sequence_id="seq_ev_1", start_time=105.0, end_time=200.0, camera_id="CamB")
        ]

        violations = detector.check_temporal_buffer(
            train_intervals, eval_intervals, same_camera_only=True
        )
        assert len(violations) == 0

    def test_raise_on_temporal_violation(self) -> None:
        """Verifies TemporalLeakageError is raised when raise_on_violation=True."""
        detector = LeakageDetector(min_temporal_buffer_seconds=30.0)
        train_intervals = [(0.0, 50.0)]
        eval_intervals = [(55.0, 100.0)]

        with pytest.raises(TemporalLeakageError) as exc_info:
            detector.check_temporal_buffer(
                train_intervals, eval_intervals, raise_on_violation=True
            )
        assert "Temporal buffer violation" in str(exc_info.value)


class TestScalerIsolation:
    """Tests for scaler preprocessing isolation verification."""

    def test_clean_scaler_fitted_strictly_on_train(self) -> None:
        """Verifies that a scaler fitted only on training data passes without violations."""
        detector = LeakageDetector()
        rng = np.random.RandomState(42)
        x_train = rng.normal(loc=10.0, scale=2.0, size=(100, 12))
        x_val = rng.normal(loc=20.0, scale=5.0, size=(50, 12))

        scaler = StandardScaler()
        scaler.fit(x_train)  # Correct: fitted strictly on training data

        violations = detector.check_scaler_isolation(
            scaler=scaler,
            x_train=x_train,
            x_eval=x_val,
        )
        assert len(violations) == 0

    def test_detects_scaler_fitted_on_combined_data(self) -> None:
        """Verifies critical leakage detection when scaler was fitted on (train + eval)."""
        detector = LeakageDetector()
        rng = np.random.RandomState(42)
        x_train = rng.normal(loc=5.0, scale=1.0, size=(100, 12))
        x_val = rng.normal(loc=50.0, scale=10.0, size=(100, 12))  # Drastically different mean

        scaler = StandardScaler()
        x_combined = np.vstack([x_train, x_val])
        scaler.fit(x_combined)  # CRITICAL LEAKAGE: fitted across split boundary!

        violations = detector.check_scaler_isolation(
            scaler=scaler,
            x_train=x_train,
            x_eval=x_val,
        )
        assert len(violations) > 0
        assert violations[0].violation_type == "scaler_contamination"
        assert "CRITICAL LEAKAGE: Scaler mean matches combined" in violations[0].description

    def test_detects_minmax_scaler_contamination(self) -> None:
        """Verifies isolation detection with MinMaxScaler min/max bounds."""
        detector = LeakageDetector()
        x_train = np.array([[1.0, 2.0], [5.0, 6.0]])
        x_test = np.array([[0.0, 1.0], [10.0, 12.0]])  # Extends bounds

        scaler = MinMaxScaler()
        scaler.fit(np.vstack([x_train, x_test]))  # Contaminated

        violations = detector.check_scaler_isolation(
            scaler=scaler,
            x_train=x_train,
            x_eval=x_test,
        )
        assert len(violations) > 0
        assert any(v.details.get("parameter") == "data_min_" for v in violations)

    def test_raise_on_scaler_violation(self) -> None:
        """Verifies ScalerLeakageError is raised when raise_on_violation=True."""
        detector = LeakageDetector()
        x_train = np.array([[1.0, 2.0], [2.0, 3.0]])
        x_test = np.array([[10.0, 20.0]])

        scaler = StandardScaler()
        scaler.fit(x_test)  # Fitted on test!

        with pytest.raises(ScalerLeakageError):
            detector.check_scaler_isolation(
                scaler=scaler,
                x_train=x_train,
                x_eval=x_test,
                raise_on_violation=True,
            )


class TestFullLeakageAudit:
    """Tests for complete multi-partition scientific leakage audit."""

    def test_full_audit_passes_on_compliant_setup(self) -> None:
        """Verifies comprehensive audit report on a fully compliant dataset setup."""
        detector = LeakageDetector()
        rng = np.random.RandomState(42)
        x_train = rng.normal(loc=0.0, scale=1.0, size=(200, 12))
        x_val = rng.normal(loc=0.5, scale=1.2, size=(50, 12))
        x_test = rng.normal(loc=-0.5, scale=0.8, size=(50, 12))

        scaler = StandardScaler()
        scaler.fit(x_train)

        report = detector.audit_splits(
            train_cameras=["PETS_01", "PETS_02"],
            val_cameras=["PETS_03"],
            test_cameras=["MOT20_01"],
            train_intervals=[TemporalInterval("seq_tr", 0.0, 100.0, camera_id="PETS_01")],
            val_intervals=[TemporalInterval("seq_val", 0.0, 50.0, camera_id="PETS_03")],  # Different camera
            test_intervals=[TemporalInterval("seq_test", 0.0, 50.0, camera_id="MOT20_01")],
            scaler=scaler,
            x_train=x_train,
            x_val=x_val,
            x_test=x_test,
        )

        assert report.is_leak_free is True
        assert report.camera_disjoint is True
        assert report.temporal_isolated is True
        assert report.scaler_isolated is True
        assert len(report.violations) == 0
        assert "PASSED" in report.summary
        # Verify raise_if_leaks does not raise
        report.raise_if_leaks()

    def test_full_audit_fails_on_camera_and_temporal_breach(self) -> None:
        """Verifies audit report flags multiple violations when present."""
        detector = LeakageDetector(min_temporal_buffer_seconds=30.0)
        report = detector.audit_splits(
            train_cameras=["Cam1", "Cam2"],
            val_cameras=["Cam2"],  # Overlap!
            test_cameras=["Cam3"],
            train_intervals=[TemporalInterval("t1", 0.0, 100.0, camera_id="Cam1")],
            val_intervals=[TemporalInterval("v1", 105.0, 150.0, camera_id="Cam1")],  # 5s gap on Cam1!
        )

        assert report.is_leak_free is False
        assert report.camera_disjoint is False
        assert report.temporal_isolated is False
        assert len(report.violations) >= 2
        with pytest.raises(CameraLeakageError):
            report.raise_if_leaks()
