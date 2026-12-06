# Milestone M3 — Frozen Shared Camera Calibration Contract

## 1. Document Metadata
- **Status**: **FROZEN CANONICAL CONTRACT**
- **Milestone**: Milestone M3 — Real-World Data Foundation & Validation
- **Scope**: Metric planar projection, homography metadata, and physical measurement disambiguation.

---

## 2. Planar Homography Formulation ($\mathbf{H}$)

Camera perspective projection maps a ground-plane physical point $\mathbf{X}_w = [X_w, Y_w, 1]^T$ (in meters, $Z_w = 0$) to a 2D image pixel coordinate $\mathbf{x} = [u, v, 1]^T$ via:

$$\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{H} \begin{bmatrix} X_w \\ Y_w \\ 1 \end{bmatrix} \quad \text{where } \mathbf{H} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix} \in \mathbb{R}^{3 \times 3}$$

To map an observed image point to the ground plane:
$$\begin{bmatrix} X_w \\ Y_w \\ 1 \end{bmatrix} \sim \mathbf{H}^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

---

## 3. Ground-Plane Contact Point Specification

To eliminate perspective parallax induced by projecting elevated 3D human head points through a 2D floor homography:

- **MANDATORY**: Homography $\mathbf{H}^{-1}$ is applied strictly to the **bottom-center point of the pedestrian bounding box**:
  $$\mathbf{p}_{\text{feet}} = \left( \frac{x_1 + x_2}{2}, \; y_2 \right)$$
- **PROHIBITED**: Bounding box center or head points shall never be projected through the ground homography.

---

## 4. Measurement Quantities Disambiguation

| Quantity | Variable | Unit | Pre-requisite | Architectural Rule |
|---|:---:|:---:|:---:|---|
| **Image Occupancy** | $\Omega$ | $[0, 1]$ | None | Mask pixels / total frame pixels. Coarse visual clutter indicator. |
| **Pedestrian Count** | $N$ | Integer | None | Total active tracks. Valid on any calibrated or uncalibrated camera. |
| **Calibrated Density** | $\rho$ | $\text{ped}/m^2$ | **Verified $\mathbf{H}$** | $N / A_{\text{calibrated}}$. Prohibited if uncalibrated. |
| **Pixel Speed** | $v_{px}$ | $px/\text{frame}$ | None | Tracker bounding box displacement. |
| **Calibrated Speed** | $v_m$ | $m/s$ | **Verified $\mathbf{H}$** | Feet-point ground displacement: $\|\Delta \mathbf{X}_w\|_2 / \Delta t$. |

---

## 5. Calibration Schema DTO (`CalibrationMetadataDTO`)

```python
from pydantic import BaseModel, Field

class CalibrationMetadataDTO(BaseModel):
    is_calibrated: bool = Field(..., description="Whether a valid metric homography is loaded")
    homography_matrix: list[list[float]] | None = Field(None, description="3x3 row-major homography matrix")
    calibrated_area_m2: float | None = Field(None, description="Physical ground area of monitored ROI in square meters")
    reprojection_error_m: float | None = Field(None, description="Residual reprojection error on surveyed markers (meters)")
    calibration_method: str = Field("uncalibrated", description="4_point_survey | vanishing_points | height_prior | uncalibrated")
    camera_id: str | None = Field(None, description="Unique camera identifier")
```
