# Milestone M3 — Camera Calibration & Physical Measurement Protocol

## 1. Executive Summary & Epistemological Foundations

In monocular surveillance computer vision, an image sensor records a 2D perspective projection of a 3D real-world scene. Because the projective transformation discards physical depth, **spatial distances and velocities measured directly in image pixel coordinates ($px, px/s$) bear no constant physical relationship to metric quantities in the real world ($m, m/s$)**.

In Milestone M2, a critical vulnerability was identified: when cameras were uncalibrated, pipelines that divided raw pedestrian counts by an assumed flat "area constant" produced mathematically invalid density estimates ($\text{ped/m}^2$), and pixel displacements were compared against Fruin metric speed thresholds ($1.2\text{ m/s}$).

This protocol establishes the rigorous mathematical foundation for metric calibration, formalizes the distinction between calibration error and density estimation error, and specifies operational calibration procedures for fixed CCTV surveillance cameras.

---

## 2. Mathematical Formulation of Perspective Projection & Homography

### 2.1 The Pinhole Camera Model
A 3D world coordinate $\mathbf{X}_w = [X_w, Y_w, Z_w, 1]^T$ in a Euclidean global coordinate frame is mapped to a homogeneous pixel coordinate $\mathbf{x} = [u, v, 1]^T$ via:

$$\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \begin{bmatrix} \mathbf{R} & \mathbf{t} \end{bmatrix} \begin{bmatrix} X_w \\ Y_w \\ Z_w \\ 1 \end{bmatrix}$$

where:
- $\lambda$ is a projective depth scaling parameter.
- $\mathbf{K} \in \mathbb{R}^{3 \times 3}$ is the camera intrinsic matrix:
  $$\mathbf{K} = \begin{bmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$
  comprising focal lengths $(f_x, f_y)$, principal point $(c_x, c_y)$, and sensor skew $s$.
- $\mathbf{R} \in \mathbb{R}^{3 \times 3}$ is the orthonormal rotation matrix representing camera orientation.
- $\mathbf{t} \in \mathbb{R}^{3 \times 1}$ is the translation vector representing the camera optical center in world space.

### 2.2 Planar Ground-Plane Homography
In pedestrian environments, human locomotion occurs predominantly on a planar walking surface. Defining the world coordinate system such that the walking surface corresponds to the plane $Z_w = 0$, the general 3D-to-2D projection simplifies to a **2D-to-2D Projective Transformation (Planar Homography $\mathbf{H}$)**:

$$\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & \mathbf{t} \end{bmatrix} \begin{bmatrix} X_w \\ Y_w \\ 1 \end{bmatrix} = \mathbf{H} \begin{bmatrix} X_w \\ Y_w \\ 1 \end{bmatrix}$$

where $\mathbf{H} \in \mathbb{R}^{3 \times 3}$ possesses 8 degrees of freedom (up to an arbitrary non-zero scale factor).

To map an observed pixel coordinate $(u, v)$ on the ground plane to its physical world location $(X_w, Y_w)$:

$$\begin{bmatrix} X_w \\ Y_w \\ 1 \end{bmatrix} \sim \mathbf{H}^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

```mermaid
flowchart LR
    subgraph Image_Plane["2D Image Sensor Plane (Pixels)"]
        Head["Head Centroid (u_head, v_head)"]
        BBox["Pedestrian Bounding Box"]
        Feet["Feet Contact Point (u_feet, v_feet)"]
    end
    Feet -- "Inverse Homography H^-1" --> GroundPlane["3D Ground Plane (Z=0, Meters)
    Physical World Position (X_w, Y_w)"]
    GroundPlane --> Metrics["Physical Metrics:
    - Ground Distance (m)
    - Flow Velocity (m/s)
    - Surface Area (m^2)
    - Density (ped/m^2)"]
```

> [!IMPORTANT]
> **Ground-Plane Contact Point Rule**:
> Homography $\mathbf{H}^{-1}$ is mathematically valid **only for points lying exactly on the plane $Z_w = 0$**. 
> - **Permitted**: Projecting the **bottom-center point of the bounding box** $\left(\frac{x_1 + x_2}{2}, y_2\right)$, representing the pedestrian's physical contact point with the floor.
> - **Prohibited**: Projecting the bounding box centroid or head centroid. Projecting an elevated point ($Z_w \approx 1.7\text{ m}$) through a ground-plane homography induces severe perspective parallax, projecting the pedestrian meters away from their true physical position.

---

## 3. Disentangling Error Modalities in Physical Crowd Estimation

A frequent point of confusion is equating a low reprojection error with accurate pedestrian density estimation. CrowdDNA strictly separates five hierarchical error concepts:

```mermaid
flowchart TD
    E1["1. Homography Model Error
    Mathematical plane-to-plane mapping error"] --> E2["2. Reprojection Error (Residual Error on Ground Fiducials)"]
    E2 --> E3["3. Physical Point Measurement Error (Localizing 3D Human Bodies)"]
    E3 --> E4["4. Velocity Estimation Error (Frame-to-Frame Temporal Tracking)"]
    E4 --> E5["5. Aggregate Density Estimation Error (Pedestrians per m^2)"]
```

### 3.1 Reprojection Error vs. Physical Density Error
1. **Reprojection Error**:
   The Euclidean residual distance in pixel coordinates between known surveyed ground fiducial points $\mathbf{x}_i$ and the reprojected coordinates $\hat{\mathbf{x}}_i = \mathbf{H} \mathbf{X}_i$:
   $$\epsilon_{\text{reproj}} = \frac{1}{N} \sum_{i=1}^N \|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_2$$
   Reprojection error measures **only how well the homography model fits the surveyed reference points on the floor**. An engineering acceptance target of $\epsilon_{\text{reproj}} \le 2.0\text{ px}$ (or $\le 0.15\text{ m}$ in world units) is a necessary prerequisite, but **not sufficient proof of accurate crowd density**.
2. **Why Low Reprojection Error Does Not Guarantee Accurate Density**:
   Even with a mathematically perfect homography ($\epsilon_{\text{reproj}} = 0$):
   - **Foot-Point Localisation Error**: Bounding box detectors exhibit bounding box bottom jitter ($\pm 5\text{--}15\text{ px}$). In the background of an oblique camera, a $10\text{ px}$ vertical shift maps non-linearly to several meters of ground displacement ($dZ/dv \propto Z^2 / f$).
   - **Detector Occlusion (Missed Detections)**: In high-density crowds ($\rho \ge 2.0\text{ ped/m}^2$), inter-pedestrian occlusion causes YOLOv8 to miss $20\text{--}40\%$ of pedestrians. Even if the calibrated area is exact, missing $30\%$ of people produces an immediate $30\%$ density underestimation.
   - **Non-Planar Topography**: Subtle slope, curbs, stairs, or pavement camber violate the $Z_w = 0$ assumption, distorting ground-plane projections.

---

## 4. Disambiguation of Measurement Quantities

CrowdDNA establishes unambiguous definitions for image-space and physical quantities:

| Term | Symbol | Dimensional Unit | Calibration Required? | Formulation & Definition | Permitted Operational Use |
|---|:---:|:---:|:---:|---|---|
| **Image-Space Occupancy** | $\Omega$ | Dimensionless $[0, 1]$ | No | Foreground mask pixels divided by total frame pixels: $\Omega = \frac{\sum M_{x,y}}{W \times H}$. | Coarse image clutter heuristic; proxy for visual occlusion. |
| **Pedestrian Count** | $N$ | Count (integer) | No | Number of active detections or tracks: $N = \|\mathcal{T}_t\|$. | Scene headcount and capacity threshold triggers. |
| **Calibrated Physical Density** | $\rho$ | $\text{ped}/m^2$ | **YES** | Pedestrian count divided by verified calibrated ground area: $\rho = \frac{N}{A_{\text{calibrated}}}$. | **Fruin Level of Service (LOS) Evaluation** and physical flow state classification. |
| **Pixel-Space Movement Speed** | $v_{px}$ | $\text{px}/\text{frame}$ or $\text{px}/s$ | No | 2D displacement of bounding box feet point: $v_{px} = \frac{\|\mathbf{p}_t - \mathbf{p}_{t-1}\|_2}{\Delta t}$. | Tracker data association and Kalman state filtering. |
| **Calibrated Physical Speed** | $v_m$ | $\text{m}/s$ | **YES** | Metric ground displacement: $v_m = \frac{\|\mathbf{H}^{-1}\mathbf{p}_t - \mathbf{H}^{-1}\mathbf{p}_{t-1}\|_2}{\Delta t}$. | Physical flow velocity, Fruin impedance check, and kinetic energy estimation. |

---

## 5. The Fallacy of the Fixed Area Constant

A recurring flaw in uncalibrated crowd analysis is calculating density via:
$$\rho_{\text{naive}} = \frac{N}{A_{\text{assumed}}} \quad \text{where } A_{\text{assumed}} = \text{constant (e.g. } 50.0\text{ m}^2\text{)}$$

### Theoretical Analysis of Perspective Distortion Error
In an oblique surveillance camera (mounting height $h$, tilt angle $\theta$):
1. **Geometric Scaling**: The ground area $dA$ imaged by a unit sensor element $du \times dv$ scales quadratically with depth $Z$:
   $$\frac{dA(Z)}{du \, dv} \propto \frac{Z^2}{f^2 \cos(\theta)}$$
2. **Foreground vs. Background Ratio**: For a camera mounted at $h=4\text{ m}$ with $\theta=45^\circ$, an object in the foreground at distance $Z_{\text{fg}}=5\text{ m}$ occupies a vastly larger image footprint than the same object in the background at $Z_{\text{bg}}=25\text{ m}$:
   $$\frac{dA(Z_{\text{bg}})}{dA(Z_{\text{fg}})} \approx \left(\frac{Z_{\text{bg}}}{Z_{\text{fg}}}\right)^2 = \left(\frac{25}{5}\right)^2 = 25$$
3. **Implication**: Ten pedestrians clustered in the foreground occupy $\approx 4\text{ m}^2$ ($\rho = 2.5\text{ ped/m}^2$, severe flow breakdown). Ten pedestrians dispersed across the background occupy $\approx 100\text{ m}^2$ ($\rho = 0.1\text{ ped/m}^2$, unconstrained free flow).
4. **Conclusion**: An uncalibrated constant area assigns the exact same density ($\frac{10}{50} = 0.2\text{ ped/m}^2$) to both scenes, missing severe congestion in the foreground while falsely flagging background dispersals.

---

## 6. CCTV Calibration Procedures & Experimental Targets

CrowdDNA defines three calibration procedures, presenting numerical targets as **experimental hypotheses to be empirically validated in Milestone M3**:

```mermaid
flowchart TD
    Choice{"Calibration Procedure Selected"}
    Choice -- "Physical Architectural Survey Feasible" --> Method1["Method 1: 4-Point Coplanar Survey (DLT)
    Experimental Target: Reprojection Error <= 0.15m"]
    Choice -- "Parallel Architectural Lines Identifiable" --> Method2["Method 2: Vanishing Points & Camera Height
    Experimental Target: Reprojection Error <= 0.35m"]
    Choice -- "No Physical Access / Visual Detection Only" --> Method3["Method 3: Pedestrian Height Auto-Calibration
    Experimental Target: Metric Scaling Error <= 15%"]
```

### 6.1 Method 1: Four-Point Coplanar Survey (Direct Linear Transform)
- **Applicability**: Sites with access to surveyed ground fiducials (e.g., pavement slabs, court lines, architectural floor plans).
- **Algorithm**: Direct Linear Transformation (DLT) using Singular Value Decomposition (SVD) on $\ge 4$ non-collinear point correspondences:
  $$\begin{bmatrix}
  X_i & Y_i & 1 & 0 & 0 & 0 & -u_i X_i & -u_i Y_i & -u_i \\
  0 & 0 & 0 & X_i & Y_i & 1 & -v_i X_i & -v_i Y_i & -v_i
  \end{bmatrix} \mathbf{h} = \mathbf{0}$$
- **M3 Experimental Target**: Mean reprojection error on PETS 2009 surveyed ground markers $\le 0.15\text{ m}$ across the calibrated region of interest.

### 6.2 Method 2: Vanishing Points & Height Estimation
- **Applicability**: Structured indoor corridors or outdoor streets with visible orthogonal parallel lines (facade edges, curb lines, tile seams) and known camera mounting height $H_c$.
- **Algorithm**: Two orthogonal horizontal vanishing points define the camera horizon line $\mathbf{l}_{\infty}$, and a vertical vanishing point defines the camera vertical axis, enabling recovery of focal length and tilt angle.
- **M3 Experimental Target**: Calibration parameter recovery evaluated against PETS 2009 ground truth, with a target re-projection error $\le 0.35\text{ m}$.

### 6.3 Method 3: Statistical Pedestrian Height Auto-Calibration
- **Applicability**: Unsurveyed legacy CCTV cameras without architectural markers.
- **Algorithm**: Assumes human adult height follows a Gaussian prior $h \sim \mathcal{N}(\mu=1.70\text{ m}, \sigma=0.08\text{ m})$. Fits linear regression between vertical image position $v$ and bounding box pixel height $h_{px}(v)$ to recover horizon line $v_h$ and depth scale factor.
- **M3 Experimental Target**: Coarse scaling hypothesis with target velocity error $\le 15\%$ on held-out pedestrian sequences.

---

## 7. Monocular Capabilities & Hard Physical Boundaries

What an uncalibrated versus calibrated camera CAN and CANNOT measure:

| Measurement Target | Uncalibrated Monocular Camera | Calibrated Monocular Camera ($\mathbf{H}$ known) | Multi-Camera / 3D LiDAR |
|---|:---:|:---:|:---:|
| **Pedestrian Head / Body Count** | **YES** | **YES** | **YES** |
| **Track Trajectories (Pixel-space)** | **YES** | **YES** | **YES** |
| **Velocity Heading ($\hat{\mathbf{v}}$)** | **YES** (2D image plane) | **YES** (3D ground plane) | **YES** (Full 3D) |
| **Proximity Topology (Graph connectivity)** | Approximate (Image k-NN) | **YES** (Metric Euclidean $r \le 2.0\text{ m}$) | **YES** |
| **Physical Density ($\text{ped}/m^2$)** | **NO (PROHIBITED)** | **YES** (Subject to occlusion limits) | **YES** (High precision) |
| **Physical Speed ($\text{m}/s$)** | **NO (PROHIBITED)** | **YES** (Feet-point displacement) | **YES** (High precision) |
| **Internal Biomechanical Force ($kN/m$)** | **NO (PHYSICALLY IMPOSSIBLE)** | **NO (PHYSICALLY IMPOSSIBLE)** | **NO (Requires pressure mats)** |
| **Crowd-Crush / Asphyxiation Precursor** | **NO (PHYSICALLY IMPOSSIBLE)** | **NO (PHYSICALLY IMPOSSIBLE)** | **NO** |
