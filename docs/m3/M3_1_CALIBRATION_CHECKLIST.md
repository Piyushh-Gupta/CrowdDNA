# Milestone M3.1 — One-Camera Field Calibration Protocol & Checklist

**Document ID:** `M3-DOC-024`  
**Classification:** Operational Field Metrology Protocol  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_FIELD_CALIBRATION_PROTOCOL.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FIELD_CALIBRATION_PROTOCOL.md)
- [`M3_CALIBRATION_VALIDATION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_CALIBRATION_VALIDATION_REPORT.md)
- [`M3_1_DATA_MANAGEMENT_SPEC.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_DATA_MANAGEMENT_SPEC.md)

---

## 1. Executive Summary & Scientific Disclaimer

Camera perspective calibration translates pixel coordinates $(u, v)$ into real-world physical metric coordinates $(X, Y)$ in meters. Without physical metric coordinates, speed cannot be measured in $\text{m/s}$ and density cannot be measured in $\text{ped/m}^2$.

> [!CAUTION]
> **Field Accuracy vs. Mathematical Sanity:**  
> Passing unit tests for Direct Linear Transformation (DLT) proves that the linear algebra solver is bug-free; it does **not** prove that the camera is calibrated to real-world ground truth.  
> Real-world physical accuracy requires physical tape/laser measurements of Ground Control Points (GCPs). Zero physical calibration surveys have been performed in CrowdDNA.

---

## 2. Distinction: Public Dataset Homographies vs. Physical Field Measurements

| Calibration Parameter | Available in Public Datasets (e.g. PETS 2009) | Required for Live Field Installation |
| :--- | :--- | :--- |
| **Intrinsic Matrix $K$** | Provided in CVG XML metadata | Obtained via checkerboard calibration or lens datasheet |
| **Lens Distortion $(k_1, k_2)$** | Approximate radial profile provided | Measured via optical calibration pattern |
| **Ground Control Points (GCPs)**| Synthetic pixel/world correspondences | **Must be physically surveyed on site** |
| **Out-of-Sample Ground Error** | Numerical residual ($41.8\ \mu\text{m}$ algebraic check) | **Measured via independent physical ground check points** |
| **Ground Flatness Assumption** | True (paved campus concourse) | Must verify floor slope / grade |
| **Camera Mount Stability** | High (rigid campus pole mount) | Must inspect for wind vibration or mounting flexure |

---

## 3. Practical One-Camera Field Calibration Checklist

This protocol is designed for calibrating a single fixed CCTV camera (indoor hallway, office atrium, or outdoor walkway) using standard surveyor's equipment:

### 3.1 Step 1: Camera Installation & Stability Inspection
- [ ] **Rigid Mounting:** Camera must be bolted to a solid structural wall or rigid pole. Zero motorized pan-tilt-zoom (PTZ) during active inference.
- [ ] **Viewing Angle:** Optimal inclination angle between $30^\circ$ and $60^\circ$ from horizontal. Grazing angles $> 75^\circ$ cause severe occlusion and must be rejected.
- [ ] **Field of View (FOV):** Unobstructed view of the walking surface. Walking plane must be predominantly flat ($\le 3\%$ slope).
- [ ] **Lens Focus:** Fixed optical focus locked to hyperfocal distance; auto-focus disabled to prevent focal length drift.

### 3.2 Step 2: Ground Control Point (GCP) Surveying
- [ ] **Mark 4 Primary GCPs ($P_1, P_2, P_3, P_4$):**
  - Place high-contrast markers (surveyor's tape or checkerboard tiles) on the walking surface.
  - Arrange points in a non-collinear quadrangle spanning the operational monitoring zone.
  - Ensure all 4 markers are clearly visible in the video frame.
- [ ] **Measure Physical Distances:**
  - Using a calibrated laser distance meter ($\pm 2\text{ mm}$ accuracy) or steel surveyor's tape, measure:
    - Side lengths: $d(P_1, P_2)$, $d(P_2, P_3)$, $d(P_3, P_4)$, $d(P_4, P_1)$.
    - Diagonal lengths: $d(P_1, P_3)$, $d(P_2, P_4)$ (to eliminate shearing error).
  - Establish local world coordinate frame with $P_1 = (0.000, 0.000)\text{ m}$.
- [ ] **Mark 2 Independent Check Points ($C_1, C_2$):**
  - Place 2 markers inside the quadrangle.
  - Survey their physical coordinates $(X_{C1}, Y_{C1})$ and $(X_{C2}, Y_{C2})$.
  - **Do NOT include Check Points in DLT homography estimation.**

### 3.3 Step 3: Mathematical Homography Computation
- [ ] Extract pixel coordinates $(u_i, v_i)$ for all 4 primary GCPs at the exact pixel centroid of each marker.
- [ ] Execute SVD DLT with Hartley isotropic normalization via [`crowdflow_dna/calibration/`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/calibration/).
- [ ] Verify **Condition Number Guard:**
  $$\kappa(H) = \frac{\sigma_{\max}}{\sigma_{\min}} \le 1.0 \times 10^6$$
- [ ] Verify **Orientation Guard:** $\det(H) > 0$.
- [ ] Verify **Shoelace Monitored Area:** Calculate physical polygon area $A \in [5.0, 5000.0]\text{ m}^2$.

### 3.4 Step 4: Out-of-Sample Error Validation & Rejection Thresholds
- [ ] Project independent Check Points through estimated inverse homography:
  $$(X'_k, Y'_k, 1)^T \sim H^{-1} (u_{Ck}, v_{Ck}, 1)^T$$
- [ ] Compute Root-Mean-Square Reprojection Error:
  $$\text{RMSE}_{\text{check}} = \sqrt{\frac{1}{2} \sum_{k=1}^2 \|(X_{Ck}, Y_{Ck}) - (X'_k, Y'_k)\|^2}$$
- [ ] **Acceptance Gate:**
  - **Pass:** $\text{RMSE}_{\text{check}} \le 0.15\text{ m}$ ($15\text{ cm}$).
  - **Marginal:** $0.15\text{ m} < \text{RMSE}_{\text{check}} \le 0.25\text{ m}$ (Usable for macroscopic density; unsuitable for micro-velocity).
  - **Reject:** $\text{RMSE}_{\text{check}} > 0.25\text{ m}$ (Calibration fails; fallback to uncalibrated proxy mode).

---

## 4. Calibration Artifact Serialization

Approved calibration parameters must be stored in `data/calibration/` adhering to the standard JSON schema:

```json
{
  "camera_id": "CAM_OFFICE_HALLWAY_01",
  "calibrated_at": "2026-11-15T12:00:00Z",
  "surveyor_id": "RESEARCH_ENGINEER_01",
  "equipment": "Bosch GLM 50-27 CG (Laser Rangefinder, +/- 1.5mm)",
  "resolution": [1920, 1080],
  "gcp_points_pixel": [
    [420, 850],
    [1500, 860],
    [1250, 480],
    [670, 475]
  ],
  "gcp_points_world_m": [
    [0.0, 0.0],
    [6.50, 0.0],
    [6.50, 12.0],
    [0.0, 12.0]
  ],
  "homography_matrix": [
    [0.00341, -0.00112, -1.241],
    [0.00012, 0.00892, -4.512],
    [-0.00001, 0.00085, 1.000]
  ],
  "monitored_area_m2": 78.0,
  "reprojection_error_m": 0.082,
  "status": "APPROVED"
}
```

---

## 5. Summary Verdict

The calibration software and rejection safeguards in CrowdDNA are fully functional. To activate physical metric density on live feeds, the project owner simply follows the 4-step checklist above on a single target camera.
