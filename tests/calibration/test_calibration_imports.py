"""Regression tests for public import paths of crowdflow_dna.calibration."""

from __future__ import annotations

import crowdflow_dna.calibration as calib_pkg


def test_calibration_resolves_to_package() -> None:
    """Verify crowdflow_dna.calibration resolves to the package directory, not a legacy module."""
    assert calib_pkg.__file__ is not None
    assert calib_pkg.__file__.replace("\\", "/").endswith("calibration/__init__.py")


def test_all_public_calibration_imports() -> None:
    """Verify backward-compatible and modular imports from crowdflow_dna.calibration."""
    from crowdflow_dna.calibration import (
        CalibrationConfig,
        MetricCalibrator,
        PedestrianHeightPrior,
        calculate_calibrated_density,
        calculate_metric_velocity,
        check_area_distortion,
        check_condition_number,
        check_error_bounds,
        check_positive_determinant,
        compute_dlt_homography,
        compute_horizon_line,
        compute_reprojection_error,
        compute_vanishing_point,
        estimate_camera_from_height_prior,
        estimate_focal_length_from_orthogonal_vp,
        estimate_horizon_and_focal_length,
        estimate_pedestrian_distance,
        fit_height_regression,
        project_feet_to_ground,
        validate_homography_matrix,
    )

    assert CalibrationConfig is not None
    assert MetricCalibrator is not None
    assert callable(compute_dlt_homography)
    assert callable(project_feet_to_ground)
    assert callable(compute_reprojection_error)
    assert callable(calculate_metric_velocity)
    assert callable(calculate_calibrated_density)
    assert callable(compute_vanishing_point)
    assert callable(compute_horizon_line)
    assert callable(estimate_focal_length_from_orthogonal_vp)
    assert callable(estimate_horizon_and_focal_length)
    assert PedestrianHeightPrior is not None
    assert callable(fit_height_regression)
    assert callable(estimate_camera_from_height_prior)
    assert callable(estimate_pedestrian_distance)
    assert callable(check_condition_number)
    assert callable(check_positive_determinant)
    assert callable(check_area_distortion)
    assert callable(check_error_bounds)
    assert callable(validate_homography_matrix)
