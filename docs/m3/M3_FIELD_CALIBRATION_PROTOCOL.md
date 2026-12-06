# Milestone M3 — Field Camera Metric Calibration Protocol

**Document Version**: 1.0.0  
**Milestone**: Milestone M3 — Physical Measurement & Camera Calibration Protocol  
**Date**: November 15, 2026  
**Auditor**: Principal AI/ML Systems Architect & Computer Vision Lead  
**Governing Standard**: Hartley-Zisserman Normalized DLT ($Z_w = 0$) & Shoelace Ground Area Formulation  

---

## 1. Purpose and Operational Requirements

In monocular video surveillance, pixel measurements ($px, px/s$) cannot be validly compared against physical safety thresholds (e.g. Fruin Level of Service criteria of $1.2\text{ m/s}$ walking speed or $2.0\text{ ped/m}^2$ density).

This protocol provides the standard operational procedure for surveying physical Ground Control Points (GCPs), establishing metric camera perspective calibration, and validating real-world physical density and velocity measurements.

---

## 2. Field Survey Protocol (Method 1: Planar 4-Point GCP Survey)

### 2.1 Ground Control Point Selection
1. **Quantity**: Exactly $N \ge 4$ non-collinear reference points lying strictly on the physical walking surface ($Z_w = 0$).
2. **Configuration**:
   - Four corner fiducials defining the monitored region of interest (ROI) polygon:
     $$\mathbf{P}_1, \mathbf{P}_2, \mathbf{P}_3, \mathbf{P}_4$$
   - Optional 5th and 6th verification fiducials placed in the interior of the walking area to evaluate independent out-of-sample reprojection error.
3. **Physical Measurement Instruments**:
   - Laser rangefinder (accuracy $\pm 1.5\text{ mm}$) or calibrated surveyor's measuring tape.
   - For outdoor installations: differential GNSS/RTK receiver (accuracy $\pm 1\text{ cm}$).
4. **Coordinate Frame Convention**:
   - Point $\mathbf{P}_1$ serves as the local coordinate origin $(X_w=0.0\text{ m}, Y_w=0.0\text{ m})$.
   - $X_w$-axis aligns with the primary transverse walking margin.
   - $Y_w$-axis aligns with the forward longitudinal walking direction.
   - $Z_w = 0.0\text{ m}$ is the floor surface plane.

---

## 3. Mathematical Formulation: Hartley-Normalized DLT

For $N \ge 4$ coplanar point correspondences $(u_i, v_i) \leftrightarrow (X_i, Y_i)$:

$$\lambda \begin{bmatrix} X_i \\ Y_i \\ 1 \end{bmatrix} = \mathbf{H} \begin{bmatrix} u_i \\ v_i \\ 1 \end{bmatrix}$$

### 3.1 Isotropic Normalization Algorithm
To prevent numerical instability arising from differences in magnitude between pixel coordinates ($\approx 10^3$) and world metric coordinates ($\approx 10^1$):
1. **Centroid Translation**: Translate coordinates so their centroid is at the origin $(0, 0)$.
2. **Isotropic Scaling**: Scale coordinates so the average distance to the origin is $\sqrt{2}$:
   $$s = \frac{\sqrt{2}}{\frac{1}{N}\sum_{i=1}^N \sqrt{(u_i - \bar{u})^2 + (v_i - \bar{v})^2}}$$
3. **Transformation Matrices**: Construct $3\times 3$ normalization transforms $\mathbf{T}_{\text{img}}$ and $\mathbf{T}_{\text{world}}$.
4. **SVD Solution**: Form matrix $\mathbf{A}_{\text{norm}} \in \mathbb{R}^{2N \times 9}$ and solve $\mathbf{A}_{\text{norm}} \mathbf{h}_{\text{norm}} = \mathbf{0}$ via SVD.
5. **Denormalization**:
   $$\mathbf{H} = \mathbf{T}_{\text{world}}^{-1} \mathbf{H}_{\text{norm}} \mathbf{T}_{\text{img}}$$

---

## 4. Geometric Quality Validation & Rejection Criteria

Before a homography matrix $\mathbf{H}$ is accepted for runtime inference, it must pass the four-stage validator suite ([`crowdflow_dna/calibration/validator.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/calibration/validator.py)):

### 4.1 Condition Number Ceiling
$$\kappa(\mathbf{H}) = \frac{\sigma_{\max}(\mathbf{H})}{\sigma_{\min}(\mathbf{H})} \le 1.0 \times 10^6$$
- **Rejection Condition**: If $\kappa(\mathbf{H}) > 10^6$, the configuration is nearly collinear or poorly conditioned. Re-survey fiducials with greater lateral separation.

### 4.2 Orientation Preservation (Determinant Sign)
$$\det(\mathbf{H}) > 0$$
- **Rejection Condition**: If $\det(\mathbf{H}) \le 0$, the homography introduces a reflection or topological inversion. Rejected immediately.

### 4.3 Area Distortion Ratio
The area scaling ratio $r = A_{\text{world}} / A_{\text{px}}$ across test quadrilaterals must fall within physically plausible camera ranges:
$$10^{-8} \le r \le 10.0 \quad (\text{m}^2/\text{px}^2)$$

### 4.4 Out-of-Sample Reprojection Error Target
$$\epsilon_{\text{reproj}} = \frac{1}{M}\sum_{j=1}^M \|\mathbf{X}_j - \mathbf{H} \mathbf{x}_j\|_2 \le 0.15\text{ m}$$
- **Rejection Condition**: If out-of-sample surveyed marker reprojection error exceeds $0.15\text{ m}$ ($15\text{ cm}$), calibration is rejected.

---

## 5. Dynamic Shoelace Ground Area Formulation

The monitored ground observation area ($A_{\text{calibrated}}$) is computed dynamically from the surveyed polygon vertices:

$$A_{\text{calibrated}} = \frac{1}{2} \left| \sum_{i=1}^{N} \left( X_i Y_{i+1} - X_{i+1} Y_i \right) \right| \quad (\text{where } X_{N+1} = X_1, Y_{N+1} = Y_1)$$

- Implemented in [`crowdflow_dna/calibration/__init__.py:_polygon_area_m2`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/calibration/__init__.py#L36-L40).
- Configured directly into [`CrowdFeatureExtractor.measurement_area_m2`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/pipeline.py#L218-L220).
- Eliminates the legacy fixed $100.0\text{ m}^2$ fallback constant.

---

## 6. Strict Feet-Contact-Point Projection Rule

> [!IMPORTANT]
> **Ground Projection Discipline**:
> Monocular perspective homography is valid **only on the ground plane ($Z_w = 0$)**.
> - Bounding box bottom-center: $\mathbf{p}_{\text{feet}} = \left(\frac{x_1 + x_2}{2}, \; y_2\right)$.
> - Projecting head centroids ($Z_w \approx 1.70\text{ m}$) causes perspective parallax displacement of $2.0\text{--}5.0\text{ m}$ toward the camera horizon.
> - Head points or bounding box geometric centers shall never be projected through $\mathbf{H}$.

---

## 7. Operational Safety Rules When Uncalibrated

When a video feed lacks a verified calibration configuration (`CalibrationConfig(enabled=False)`):
1. **Physical Density is Strictly Disabled**: `estimated_density = None` (features return $0.0$).
2. **Metric Velocity is Strictly Disabled**: `mean_speed = None`.
3. **Operational Status**: Pipeline emits `PredictionStatus.CALIBRATION_REQUIRED`.
4. **UI Banner**: Displays yellow warning banner: *"Optical Geometry: Uncalibrated (Pixel Mode)"*.
5. **No Synthetic Fallback**: The pipeline shall never silently invent an uncalibrated area constant to compute fake density.
