# CrowdDNA M6 — Spatial Calibration & Projection Consistency Report

**Audited Code:** [`crowdflow_dna/calibration/__init__.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/calibration/__init__.py), [`crowdflow_dna/calibration/validator.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/calibration/validator.py), [`crowdflow_dna/calibration/homography.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/calibration/homography.py), [`crowdflow_dna/geometry_validation.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/geometry_validation.py)

---

## 1. Root Causes Corrected During Real `PETS2009` Validation

1. **Orientation-Reversing Homography Support (`det(H) < 0`):** Top-down image pixel coordinates (`+v` downward) mapped to surveyed East/North ground coordinates (`+Y_w` upward) produce a negative planar determinant (`-0.46628` on `PETS2009 View_001`). Added `check_non_singular_homography` and `allow_handedness_flip` while preserving `check_positive_determinant` for legacy checks and rejecting singular or horizon-crossing projective configurations.
2. **Sub-Meter `float32` Geometry Preservation:** Replaced `np.round(pts).astype(np.int32)` with `pts.astype(np.float32)` in [`geometry_validation.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/geometry_validation.py).
3. **Calibration Hull Boundary Helpers:** Added `evaluate_checkpoint_accuracy` and `check_point_in_calibration_hull` to flag extrapolations outside fit GCP convex hulls.

---

## 2. Explicit Checkpoint Provenance & Validation Scope (`View_001.xml`)

> **Important Provenance Disclosure (`PROJECTION_CONSISTENCY_VERIFICATION_NOT_INDEPENDENT_SURVEY`):**  
> Cross-checking [`View_001.xml`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/data/raw/pets2009/View_001.xml) (Tsai camera intrinsic/extrinsic XML) against the 10-column [`data/raw/pets2009/gt/gt.txt`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/data/raw/pets2009/gt/gt.txt) 3D `(X_w, Y_w, 0)` annotations shows a `2.166 px` mean (`2.179 px` median) reprojection residual under the calibrated Tsai camera model (`kappa1 = 5.11e-3`).  
> Consequently, while the `4,472` evaluation checkpoints are spatially and frame-wise disjoint from the `4` fit GCPs, both come from the same camera-model back-projection onto `Z = 0`. Therefore, the errors below measure **planar DLT projection consistency against camera-model-derived 3D references**, *not* independent laser or total-station ground survey accuracy.

---

## 3. Verified `PETS2009-S2L1 View_001` Quantitative Metrics

From `spatial_calibration_pets2009` in [`m6_validation_summary.json`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/manifests/m6_validation_summary.json):

- **Observations:** `4,476` 3D foot points (`4` fit GCPs, **`4,472` disjoint checkpoints**; `266.34 m^2` convex hull).
- **Homography Conditioning:** `is_valid = true`, `determinant = -0.46628`, `condition_number = 12,365.38`, `area_distortion_ratio = 0.001158`, fit reprojection residual `0.0 m`.
- **Disjoint Checkpoint Projection Consistency (`4,472` points):**
  - Mean error: **`0.0452 m` (`4.52 cm`)** | Median: `0.0433 m` | RMSE: **`0.0499 m`** | 90th pct: `0.0722 m` | Max: `0.1327 m`.
  - Hull split: `4,161` in-hull (`mean = 0.0461 m`), `311` out-of-hull (`mean = 0.0329 m`).
- **GCP Perturbation Sensitivity:** `sigma = 5 px` -> mean error `0.1975 m` (`RMSE = 0.2336 m`); `sigma = 10 px` -> `0.3612 m` (`RMSE = 0.4310 m`).
- **Projected Speed Consistency (`4,455` consecutive steps):** `gt_mean = 0.9468 m/s`, `projected_mean = 0.9399 m/s`, **Speed MAE `0.1323 m/s`**, RMSE `0.1819 m/s`, Pearson `r = 0.9137`.
- **Fail-Closed Rejections:** Collinear (`true`), bow-tie self-intersecting (`true`), `< 4` points (`true`).
