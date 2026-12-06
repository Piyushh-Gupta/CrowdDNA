# CrowdDNA M3.4 — Density Estimation and Flow Intelligence Report

**Document Status:** Complete Engineering & Research Report  
**Author:** Principal AI/ML Engineer, Computer Vision Architect & Crowd Dynamics Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Modules:**
- `crowdflow_dna/measurement/density.py`
- `crowdflow_dna/measurement/region.py`
- `crowdflow_dna/measurement/flow.py`
- `crowdflow_dna/measurement/temporal.py`

---

## 1. Executive Summary

Milestone M3.4 establishes a dual-mode density estimation engine and a trajectory flow analytics suite for CrowdDNA. This system enables localized spatial measurement, directional crowd monitoring, virtual gate counting, and counter-flow detection while strictly enforcing scientific boundaries regarding camera calibration.

### Key Architectural Safeguards:
1. **Mode A vs. Mode B Gating:** Uncalibrated video feeds operate exclusively in **Mode A (Image-Space Proxies)**. Any attempt to query physical density without independently validated calibration returns `CALIBRATION_REQUIRED` and `None` for people/$m^2$.
2. **Pedestrian Ground Contact Assignment:** Region containment is evaluated at the bottom-center of pedestrian bounding boxes $(c_x, y_2)$ rather than box centroids $(c_x, c_y)$ to prevent tall foreground pedestrians from falsely triggering background regions.
3. **Robust Virtual Counting Lines:** 2D segment-segment cross-product intersection detects bidirectional gate crossings and flow rates without duplicate triggering.

---

## 2. Density Estimation: Dual-Mode Architecture

```mermaid
graph TD
    A["Raw Detections & Tracks"] --> B{"Calibrated & Validated?"}
    B -- No / Unverified --> C["Mode A: Image-Space Proxies"]
    C --> C1["Bounding-Box Area Coverage Proxy"]
    C --> C2["Region Occupancy Ratio"]
    C --> C3["Spatial Accumulation Rate"]
    C --> C4["Status: CALIBRATION_REQUIRED for Physical Mode"]
    B -- Yes (Independent Survey) --> D["Mode B: Physical Density"]
    D --> D1["Feet Projection via Homography"]
    D --> D2["True Physical Area (m²)"]
    D --> D3["Metric Density (people/m²) ± Uncertainty Bounds"]
```

### 2.1 Mode A: Image-Space Proxies (Uncalibrated Operation)
When camera calibration is absent or unverified, CrowdDNA outputs dimensionless proxies:
1. **Region Occupancy Ratio ($\omega_r$):**
   $$\omega_r = \frac{N_r}{N_{total}}$$
   Measures the fraction of total scene pedestrians concentrated in region $r$.
2. **Bounding-Box Coverage Proxy ($\sigma_r$):**
   $$\sigma_r = \min\left(1.0, \frac{\sum_{i \in r} (w_i \cdot h_i)}{A_{r, px}}\right)$$
   Represents the fraction of the region's pixel area covered by pedestrian bounding boxes. As crowd density increases, $\sigma_r$ scales smoothly even when individual detections become occluded.
3. **Accumulation Trend ($d\sigma_r / dt$):**
   First-order temporal derivative of region occupancy over a 3.0s sliding window, detecting localized crowd buildup.

### 2.2 Mode B: Physical Density (Calibrated Operation)
- Only invoked if `calibrated_homography` and `calibrated_area_m2` are present, non-zero, and pass mathematical validation checks (condition number $\kappa < 10^5$, positive determinant, area distortion $\le 5.0$).
- Pedestrian feet $(c_x, y_2)$ are mapped to metric ground coordinates $(X_m, Y_m)$.
- Outputs metric density in $\text{people}/m^2$ along with an empirical spatial uncertainty interval ($\pm 15\%$).

---

## 3. Spatial Regions of Interest (ROI)

The `RegionManager` enables operators to define arbitrary convex or concave polygonal zones (e.g., ticket barriers, escalators, platforms, emergency corridors):
- **Point-in-Polygon Testing:** Uses Green's theorem and vectorized ray casting via `cv2.pointPolygonTest`.
- **Stagnation Tracking:** Measures the proportion of pedestrians within each region moving below a velocity threshold ($v < 5\text{ px/s}$).
- **Dominant Regional Flow:** Computes the mean velocity vector across all individuals in the region.

---

## 4. Movement and Trajectory Analytics

### 4.1 Trajectory Consistency
Measures the straightness ratio of individual pedestrian movement over time:
$$C_k = \frac{\|\vec{p}_{end} - \vec{p}_{start}\|}{\sum_{t} \|\vec{p}_{t} - \vec{p}_{t-1}\|}$$
$C_k \approx 1.0$ indicates laminar, purposeful transit. Values below $0.5$ indicate wandering, evasion, or congestion-induced queuing.

### 4.2 Flow Order Parameter ($\Phi$)
Quantifies macroscopic crowd alignment:
$$\Phi = \frac{1}{N} \left\| \sum_{i=1}^N \frac{\vec{v}_i}{\|\vec{v}_i\|} \right\| \in [0, 1]$$
- $\Phi \approx 1.0$: Coherent unidirectional or laminar crowd flow.
- $\Phi \approx 0.0$: Disordered, multi-directional, or turbulently mixing crowd.

### 4.3 Counter-Flow Detection
In corridors or transit tunnels, counter-flow is a major source of turbulence and flow collapse. The system computes the dominant direction $\hat{v}_{dom}$ and identifies individuals moving in opposition:
$$\text{Counterflow Ratio} = \frac{1}{N_{moving}} \sum_{i} \mathbb{I}\left(\frac{\vec{v}_i}{\|\vec{v}_i\|} \cdot \hat{v}_{dom} < -0.2\right)$$

### 4.4 Virtual Counting Lines
Virtual lines $(P_1, P_2)$ placed across corridors detect bidirectional flux:
- Crossing events check segment intersection $(p_{t-1} \to p_t)$ against $(P_1 \to P_2)$ using 2D cross products.
- Forward crossings increment `in_count`; reverse crossings increment `out_count`.
- Duplicate crossings within 5 frames are suppressed.

---

## 5. Temporal Sliding Windows (3–5 Seconds)

### 5.1 Responsiveness vs. Stability
Single-frame measurements exhibit high variance due to detector jitter, bounding box fluttering, and transient occlusions. The `TemporalWindowAggregator` operates over configurable temporal windows:
- **Default Window:** $3.0\text{ seconds}$ ($\approx 75\text{ frames}$ at 25 FPS).
- **Linear Trend Regression:** Computes slope $dN/dt$ via ordinary least squares over the window.
- **Missing Data Handling:** Requires $\ge 50\%$ valid frames; otherwise emits `INSUFFICIENT_DATA`. Missing frames are never imputed as zero.

---

## 6. Implementation Verification

- Unit tests in `tests/measurement/test_measurement_layer.py` verify 100% pass rate.
- Dual-mode gating tested: uncalibrated feed returns `CALIBRATION_REQUIRED` with zero false claims.
- Line crossing tested: forward and reverse crossings cleanly categorized.
- Code conforms strictly to Ruff style guides (0 errors, 0 warnings).
