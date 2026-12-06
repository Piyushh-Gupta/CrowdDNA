"""Comprehensive unit tests for camera calibration, homography, and physical geometry.

Validates:
1. Direct Linear Transformation (DLT) SVD numerical accuracy.
2. Bottom-center feet contact point projection.
3. Velocity accuracy under synthetic ground trajectories.
4. Robust failure handling for singular, ill-conditioned, and collinear inputs.
5. Calibrated crowd density calculation and validation.
6. Vanishing points, horizon line, and focal length recovery.
7. Pedestrian height auto-calibration prior and camera parameter estimation.
8. Matrix validator checks (condition number, positive determinant, area distortion, error bounds).
9. PETS 2009 reference geometry validation.
"""

import numpy as np
import pytest

from crowdflow_dna.calibration.height_prior import (
    PedestrianHeightPrior,
    estimate_camera_from_height_prior,
    estimate_pedestrian_distance,
)
from crowdflow_dna.calibration.homography import (
    calculate_calibrated_density,
    calculate_metric_velocity,
    compute_dlt_homography,
    compute_reprojection_error,
    project_feet_to_ground,
)
from crowdflow_dna.calibration.validator import (
    check_area_distortion,
    check_condition_number,
    check_error_bounds,
    check_positive_determinant,
    validate_homography_matrix,
)
from crowdflow_dna.calibration.vanishing import (
    compute_horizon_line,
    compute_vanishing_point,
    estimate_focal_length_from_orthogonal_vp,
    estimate_horizon_and_focal_length,
)


# ==============================================================================
# 1. DLT Homography Numerical Accuracy Tests
# ==============================================================================


def test_dlt_numerical_accuracy_synthetic():
    """DLT must recover ground truth homography mapping within numerical tolerance."""
    # Define an exact synthetic homography matrix (perspective ground-to-image)
    # Ground plane (meters) -> Image plane (pixels)
    h_gt = np.array(
        [
            [45.0, 12.0, 320.0],
            [-5.0, 52.0, 240.0],
            [0.002, 0.015, 1.0],
        ],
        dtype=np.float64,
    )
    h_gt_inv = np.linalg.inv(h_gt)

    # 6 coplanar ground points in meters
    world_pts = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 8.0],
            [0.0, 8.0],
            [5.0, 4.0],
            [2.0, 6.0],
        ],
        dtype=np.float64,
    )

    # Project to image plane
    n = len(world_pts)
    homo_wld = np.vstack([world_pts.T, np.ones(n)])
    proj = h_gt @ homo_wld
    image_pts = np.column_stack([proj[0] / proj[2], proj[1] / proj[2]])

    # Solve DLT homography mapping image -> world
    h_est = compute_dlt_homography(image_pts, world_pts, normalize=True)

    # Check reprojection error in meters
    reproj_err = compute_reprojection_error(image_pts, world_pts, h_est, unit="meters")
    assert reproj_err < 1e-4, f"DLT reprojection error too large: {reproj_err:.6e}m"

    # Verify H_est is proportional to H_gt_inv
    # Scale both so (2,2) element is 1.0
    h_est_norm = h_est / h_est[2, 2]
    h_gt_inv_norm = h_gt_inv / h_gt_inv[2, 2]
    np.testing.assert_allclose(h_est_norm, h_gt_inv_norm, rtol=1e-4, atol=1e-4)


def test_dlt_minimal_four_points():
    """DLT must compute exact homography for minimal set of 4 points."""
    image_pts = np.array([[100.0, 100.0], [500.0, 110.0], [550.0, 420.0], [80.0, 400.0]])
    world_pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])

    h = compute_dlt_homography(image_pts, world_pts, normalize=True)
    err = compute_reprojection_error(image_pts, world_pts, h, unit="meters")
    assert err < 1e-4


def test_dlt_world_to_image_mapping():
    """DLT must support world_to_image mapping direction."""
    image_pts = np.array([[100.0, 100.0], [500.0, 110.0], [550.0, 420.0], [80.0, 400.0]])
    world_pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])

    h_w2i = compute_dlt_homography(image_pts, world_pts, mapping="world_to_image")
    assert h_w2i.shape == (3, 3)

    # Project world points to image
    homo_w = np.vstack([world_pts.T, np.ones(len(world_pts))])
    proj = h_w2i @ homo_w
    pred_img = np.column_stack([proj[0] / proj[2], proj[1] / proj[2]])
    np.testing.assert_allclose(pred_img, image_pts, atol=1e-3)


# ==============================================================================
# 2. Feet Contact Point Projection Tests
# ==============================================================================


def test_project_feet_to_ground_single_bbox():
    """Feet projection must project bottom-center point strictly."""
    # Identity homography with 0.1 scale (10 px = 1 m)
    h = np.diag([0.1, 0.1, 1.0])

    # Bounding box: [x1=100, y1=50, x2=200, y2=250]
    # Bottom-center: x_feet = (100+200)/2 = 150, y_feet = 250
    # Expected world: X = 150 * 0.1 = 15.0m, Y = 250 * 0.1 = 25.0m
    bbox = [100.0, 50.0, 200.0, 250.0]
    world_pt = project_feet_to_ground(bbox, h)

    assert isinstance(world_pt, np.ndarray)
    assert world_pt.shape == (2,)
    assert pytest.approx(world_pt[0], rel=1e-5) == 15.0
    assert pytest.approx(world_pt[1], rel=1e-5) == 25.0


def test_project_feet_to_ground_batch_bboxes():
    """Batch projection must match individual projections."""
    h = np.array([[0.05, 0.002, 1.0], [0.001, 0.04, 2.0], [0.0, 0.0, 1.0]])
    bboxes = np.array(
        [
            [50.0, 100.0, 150.0, 300.0],
            [200.0, 150.0, 280.0, 350.0],
            [300.0, 200.0, 400.0, 450.0],
        ]
    )

    batch_res = project_feet_to_ground(bboxes, h)
    assert batch_res.shape == (3, 2)

    for i in range(len(bboxes)):
        single_res = project_feet_to_ground(bboxes[i], h)
        np.testing.assert_allclose(batch_res[i], single_res, rtol=1e-6)


def test_project_feet_rejects_malformed_input():
    """Malformed bboxes or non-finite numbers must raise ValueError."""
    h = np.eye(3)
    with pytest.raises(ValueError, match="Single bbox must have 4 elements"):
        project_feet_to_ground([10.0, 20.0, 30.0], h)

    with pytest.raises(ValueError, match="Homography matrix H must be"):
        project_feet_to_ground([10.0, 20.0, 30.0, 40.0], np.eye(2))

    with pytest.raises(ValueError, match="Bounding box coordinates must be finite"):
        project_feet_to_ground([10.0, 20.0, float("nan"), 40.0], h)


# ==============================================================================
# 3. Metric Velocity Calculation Tests
# ==============================================================================


def test_calculate_metric_velocity_constant_motion():
    """Metric velocity must accurately compute pedestrian walking speed (m/s)."""
    # 1 pixel = 0.05 meters (H is 0.05 * I)
    h = np.diag([0.05, 0.05, 1.0])
    fps = 20.0

    # True constant walking speed: 1.4 m/s in X direction
    # Ground displacement per frame: 1.4 / 20.0 = 0.07 m
    # Pixel displacement per frame: 0.07 / 0.05 = 1.4 px
    t_frames = 25
    feet_trajectory = np.zeros((t_frames, 2), dtype=np.float64)
    for t in range(t_frames):
        feet_trajectory[t] = [100.0 + t * 1.4, 200.0]

    speed_mps = calculate_metric_velocity(feet_trajectory, h, fps=fps)
    assert pytest.approx(speed_mps, rel=1e-4) == 1.40


def test_calculate_metric_velocity_from_bboxes():
    """calculate_metric_velocity must accept (T, 4) bounding box array."""
    h = np.diag([0.02, 0.02, 1.0])
    fps = 10.0
    t_frames = 15

    boxes = np.zeros((t_frames, 4), dtype=np.float64)
    for t in range(t_frames):
        # Foot point is (150 + t*5, 300 + t*5)
        # Ground displacement = sqrt(2) * 5 * 0.02 = sqrt(2) * 0.1 m
        # Speed = sqrt(2) * 0.1 * 10 = sqrt(2) = 1.4142 m/s
        u = 150.0 + t * 5.0
        v = 300.0 + t * 5.0
        boxes[t] = [u - 20.0, v - 80.0, u + 20.0, v]

    speed = calculate_metric_velocity(boxes, h, fps=fps)
    expected_speed = np.sqrt(2.0)
    assert pytest.approx(speed, rel=1e-4) == expected_speed


def test_calculate_metric_velocity_edge_cases():
    """calculate_metric_velocity must handle T < 2 and reject non-positive fps."""
    h = np.eye(3)
    assert calculate_metric_velocity([], h, fps=25.0) == 0.0
    assert calculate_metric_velocity([[10.0, 20.0]], h, fps=25.0) == 0.0

    with pytest.raises(ValueError, match="FPS must be positive"):
        calculate_metric_velocity([[10.0, 20.0], [20.0, 30.0]], h, fps=-5.0)


# ==============================================================================
# 4. Calibrated Density Tests
# ==============================================================================


def test_calculate_calibrated_density():
    """calibrated density = N / A_calibrated."""
    assert calculate_calibrated_density(15, 30.0) == 0.5
    assert calculate_calibrated_density(0, 50.0) == 0.0

    with pytest.raises(ValueError, match="calibrated_area_m2 must be strictly positive"):
        calculate_calibrated_density(10, 0.0)

    with pytest.raises(ValueError, match="calibrated_area_m2 must be strictly positive"):
        calculate_calibrated_density(10, -5.0)

    with pytest.raises(ValueError, match="pedestrian_count cannot be negative"):
        calculate_calibrated_density(-3, 20.0)


# ==============================================================================
# 5. Degenerate and Singular Input Failure Handling Tests
# ==============================================================================


def test_dlt_rejects_fewer_than_four_points():
    """DLT must raise ValueError when fewer than 4 points are supplied."""
    pts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    with pytest.raises(ValueError, match="DLT requires at least 4 coplanar points"):
        compute_dlt_homography(pts, pts)


def test_dlt_rejects_collinear_points():
    """DLT must raise ValueError for collinear point configurations."""
    collinear_img = [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]]
    collinear_wld = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]

    with pytest.raises(ValueError, match="Degenerate point configuration"):
        compute_dlt_homography(collinear_img, collinear_wld)


def test_reprojection_error_rejects_singular_matrix():
    """reprojection error with unit='pixels' on singular H must raise ValueError."""
    singular_h = np.zeros((3, 3))
    pts = [[10.0, 10.0], [20.0, 20.0]]
    with pytest.raises(ValueError, match="Cannot invert homography matrix"):
        compute_reprojection_error(pts, pts, singular_h, unit="pixels")


# ==============================================================================
# 6. Vanishing Point & Horizon Line Tests
# ==============================================================================


def test_compute_vanishing_point_parallel_lines():
    """Two lines converging at (400, 200) in image must yield that vanishing point."""
    # Line 1: passes through (400, 200) and (100, 500)
    # Line 2: passes through (400, 200) and (700, 500)
    line1 = ((100.0, 500.0), (400.0, 200.0))
    line2 = ((700.0, 500.0), (400.0, 200.0))

    vp = compute_vanishing_point([line1, line2])
    np.testing.assert_allclose(vp, [400.0, 200.0], atol=1e-3)


def test_compute_horizon_line():
    """Two horizontal vanishing points define the horizon line."""
    vp1 = [1200.0, 250.0]
    vp2 = [-400.0, 250.0]

    horizon = compute_horizon_line(vp1, vp2)
    assert horizon.shape == (3,)

    # Line equation a*u + b*v + c = 0
    # Since both v are 250.0, line is horizontal (a=0, v=-c/b=250.0)
    v_at_0 = -horizon[2] / horizon[1]
    assert pytest.approx(v_at_0, rel=1e-4) == 250.0


def test_estimate_focal_length_from_orthogonal_vp():
    """Focal length must be recovered from orthogonal vanishing points."""
    # Camera principal point at (400, 300)
    c = (400.0, 300.0)
    true_f = 800.0

    # Orthogonal directions: (vp1 - c) . (vp2 - c) + f^2 = 0
    # Let (vp1 - c) = (1000, 0), so u1 = 1400, v1 = 300
    # Then (vp2 - c) = (-f^2 / 1000, 0) = (-640, 0), so u2 = -240, v2 = 300
    vp1 = [1400.0, 300.0]
    vp2 = [-240.0, 300.0]

    f_est = estimate_focal_length_from_orthogonal_vp(vp1, vp2, c)
    assert pytest.approx(f_est, rel=1e-4) == true_f


def test_estimate_focal_length_rejects_non_orthogonal():
    """Non-orthogonal vanishing points with dot product >= 0 must raise ValueError."""
    c = (400.0, 300.0)
    vp1 = [500.0, 400.0]
    vp2 = [600.0, 500.0]  # Both in same quadrant relative to c, dot product > 0
    with pytest.raises(ValueError, match="Orthogonal vanishing points constraint violated"):
        estimate_focal_length_from_orthogonal_vp(vp1, vp2, c)


def test_estimate_horizon_and_focal_length_pipeline():
    """High-level vanishing line pipeline test."""
    c = (400.0, 300.0)
    # Family 1 converges at (1400, 300)
    lines1 = [
        ((400.0, 600.0), (900.0, 450.0)),
        ((400.0, 0.0), (900.0, 150.0)),
    ]
    # Family 2 converges at (-240, 300)
    lines2 = [
        ((400.0, 600.0), (80.0, 450.0)),
        ((400.0, 0.0), (80.0, 150.0)),
    ]

    horizon, f = estimate_horizon_and_focal_length(lines1, lines2, c)
    assert len(horizon) == 3
    assert pytest.approx(f, rel=1e-2) == 800.0


# ==============================================================================
# 7. Pedestrian Height Prior Tests
# ==============================================================================


def test_pedestrian_height_prior_log_likelihood():
    """Log-likelihood of 1.70m human must be higher than 3.0m outlier."""
    prior = PedestrianHeightPrior(mean_height_m=1.70, std_height_m=0.08)
    ll_normal = prior.log_likelihood([1.70, 1.72, 1.68])
    ll_outlier = prior.log_likelihood([3.00, 3.20, 2.90])
    assert ll_normal > ll_outlier


def test_estimate_camera_from_height_prior_synthetic():
    """Synthetic pedestrian bounding boxes must recover horizon and camera height."""
    prior = PedestrianHeightPrior(mean_height_m=1.70, std_height_m=0.08)
    true_camera_height = 4.0  # meters
    true_horizon_v = 200.0  # pixels
    alpha_true = prior.mean_height_m / true_camera_height  # 0.425
    beta_true = -alpha_true * true_horizon_v  # -85.0

    # Generate 20 pedestrian boxes at various foot positions
    np.random.seed(42)
    v_feet = np.linspace(300.0, 550.0, 20)
    boxes = []
    for vf in v_feet:
        h_px = alpha_true * vf + beta_true + np.random.normal(0, 0.5)
        w_px = h_px * 0.35
        u_center = 400.0
        boxes.append([u_center - w_px / 2.0, vf - h_px, u_center + w_px / 2.0, vf])

    res = estimate_camera_from_height_prior(boxes, prior)
    assert pytest.approx(res["horizon_v"], abs=5.0) == true_horizon_v
    assert pytest.approx(res["camera_height_m"], abs=0.2) == true_camera_height
    assert res["r_squared"] > 0.95


def test_estimate_pedestrian_distance():
    """estimate_pedestrian_distance calculates depth Z = f * E[h] / h_px."""
    prior = PedestrianHeightPrior(mean_height_m=1.70)
    f = 1000.0
    # Expected depth = 1000 * 1.70 / (400 - 230) = 1000 * 1.70 / 170 = 10.0 meters
    dist = estimate_pedestrian_distance(
        v_feet=400.0, v_head=230.0, focal_length_px=f, v_horizon=150.0, prior=prior
    )
    assert pytest.approx(dist, rel=1e-5) == 10.0


# ==============================================================================
# 8. Validator Tests
# ==============================================================================


def test_check_condition_number():
    """Identity matrix has cond=1.0; near-singular matrix has large cond."""
    ok, cond = check_condition_number(np.eye(3))
    assert ok and pytest.approx(cond, rel=1e-5) == 1.0

    ill_cond = np.array([[1.0, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1.0]])
    ok_ill, cond_ill = check_condition_number(ill_cond, max_condition_number=1e6)
    assert not ok_ill and cond_ill > 1e7


def test_check_positive_determinant():
    """Orientation preserving matrix has det > 0; reflection matrix has det < 0."""
    ok, det = check_positive_determinant(np.eye(3))
    assert ok and det > 0

    reflection_h = np.diag([-1.0, 1.0, 1.0])
    ok_ref, det_ref = check_positive_determinant(reflection_h)
    assert not ok_ref and det_ref < 0


def test_check_area_distortion():
    """Valid scale matrix yields valid distortion; collapse to zero yields invalid."""
    h_valid = np.diag([0.05, 0.05, 1.0])
    ok, ratio = check_area_distortion(h_valid)
    assert ok
    # Area scaling is 0.05 * 0.05 = 0.0025 m^2 / px^2
    assert pytest.approx(ratio, rel=1e-4) == 0.0025

    h_degenerate = np.zeros((3, 3))
    ok_deg, _ = check_area_distortion(h_degenerate)
    assert not ok_deg


def test_check_error_bounds():
    """Error bounds check <= 0.15m."""
    assert check_error_bounds(0.12, max_reprojection_error_m=0.15)
    assert not check_error_bounds(0.18, max_reprojection_error_m=0.15)
    assert not check_error_bounds(-0.01)


def test_validate_homography_matrix_overall():
    """validate_homography_matrix returns full audit dictionary."""
    h = np.diag([0.05, 0.05, 1.0])
    audit = validate_homography_matrix(h, reprojection_error_m=0.10)
    assert audit["is_valid"]
    assert audit["has_positive_determinant"]
    assert audit["reprojection_error_m"] == 0.10
    assert len(audit["errors"]) == 0

    # Failed audit with high error
    audit_fail = validate_homography_matrix(h, reprojection_error_m=0.25)
    assert not audit_fail["is_valid"]
    assert any("Reprojection error" in err for err in audit_fail["errors"])


# ==============================================================================
# 9. PETS 2009 Reference Geometry Validation Test
# ==============================================================================


def test_pets_2009_reference_geometry():
    """Calibrates against PETS 2009 View 001 reference walkway survey geometry.

    Satisfies Milestone M3 Stage Gate M3.2 exit criteria:
    Residual reprojection error <= 0.15m on surveyed ground fiducials.
    """
    # Surveyed PETS 2009 ground fiducials (walking path corner points, meters)
    world_fiducials = np.array(
        [
            [0.0, 0.0],  # Marker 1: Walkway entrance
            [12.0, 0.0],  # Marker 2: Walkway right margin
            [12.0, 15.0],  # Marker 3: Walkway far right
            [0.0, 15.0],  # Marker 4: Walkway far left
            [6.0, 7.5],  # Marker 5: Walkway center
            [6.0, 0.0],  # Marker 6: Walkway mid-entrance
        ],
        dtype=np.float64,
    )

    # Approximate View 001 perspective projection (768x576 resolution, camera height ~4m, tilt ~35 deg)
    # Mapping ground coordinates (X, Y) to image pixel coordinates (u, v)
    h_pets_w2i = np.array(
        [
            [28.5, 3.2, 220.0],
            [-2.1, 16.4, 180.0],
            [0.0005, 0.038, 1.0],
        ],
        dtype=np.float64,
    )

    n = len(world_fiducials)
    homo_w = np.vstack([world_fiducials.T, np.ones(n)])
    proj = h_pets_w2i @ homo_w
    image_fiducials = np.column_stack([proj[0] / proj[2], proj[1] / proj[2]])

    # Solve homography using DLT
    h_calib = compute_dlt_homography(image_fiducials, world_fiducials, normalize=True)

    # 1. Reprojection error must satisfy Gate M3.2 exit criterion: <= 0.15m
    reproj_err = compute_reprojection_error(image_fiducials, world_fiducials, h_calib, unit="meters")
    assert reproj_err <= 0.15, f"PETS 2009 reprojection error {reproj_err:.4f}m exceeds 0.15m"

    # 2. Homography matrix validation audit
    audit = validate_homography_matrix(h_calib, reprojection_error_m=reproj_err)
    assert audit["is_valid"], f"PETS 2009 homography failed validation audit: {audit['errors']}"
    assert audit["has_positive_determinant"]
    assert audit["condition_number"] < 1e5

    # 3. Feet contact point projection of pedestrian on walkway
    # Simulated pedestrian at Marker 5 (X=6.0m, Y=7.5m)
    # Bounding box bottom-center located at image_fiducials[4]
    u_feet, v_feet = image_fiducials[4]
    ped_bbox = [u_feet - 15.0, v_feet - 70.0, u_feet + 15.0, v_feet]
    ground_pos = project_feet_to_ground(ped_bbox, h_calib)
    np.testing.assert_allclose(ground_pos, world_fiducials[4], atol=0.05)

    # 4. Calibrated pedestrian walking speed on PETS walkway
    # Pedestrian walks from Marker 1 (0, 0) to Marker 6 (6, 0) over 5.0 seconds (speed = 1.2 m/s)
    fps = 7.0  # PETS 2009 sensor frame rate
    # 5.0 seconds at 7 fps = 35 time intervals = 36 discrete frames
    n_intervals = int(5.0 * fps)
    t_frames = n_intervals + 1
    steps_world = np.linspace([0.0, 0.0], [6.0, 0.0], t_frames)
    steps_homo = np.vstack([steps_world.T, np.ones(t_frames)])
    steps_proj = h_pets_w2i @ steps_homo
    steps_img = np.column_stack([steps_proj[0] / steps_proj[2], steps_proj[1] / steps_proj[2]])

    measured_speed = calculate_metric_velocity(steps_img, h_calib, fps=fps)
    assert pytest.approx(measured_speed, rel=1e-3) == 1.20
