# Milestone M3 — Macroscopic Crowd Feature Engineering Specification

## 1. Executive Summary & Purpose

Milestone M3 establishes an empirical, data-driven foundation for crowd condition intelligence. In high-density public environments (transit hubs, stadiums, concourses), raw individual trajectories are often noisy, fragmented, or intermittently occluded. To provide robust inputs for Tier 2 Conventional Machine Learning models (Random Forest, XGBoost, Logistic Regression) and Tier 3 Spatiotemporal Neural Networks (Temporal Convolutional Networks), CrowdDNA extracts a versioned, standardized **12-dimensional summary feature vector** ($\vec{f} \in \mathbb{R}^{12}$) across a sliding window of $W = 10$ frames ($1.0\text{ second}$ at $10\text{ fps}$).

This document specifies the mathematical formulations, physical grounding, calibration behavior, and leak-free preprocessing discipline of the M3 Feature Extractor (`crowdflow_dna/features/m3_feature_extractor.py`).

---

## 2. Architecture & Pipeline Placement

```mermaid
flowchart LR
    subgraph Ingestion["Video Ingestion & Tracking"]
        Frames["Video Stream (10 fps)"]
        YOLO["YOLOv8x Pedestrian Detector"]
        ByteTrack["ByteTrack Association"]
        Frames --> YOLO --> ByteTrack
    end

    subgraph Windowing["Temporal Buffer (W = 10 frames)"]
        ByteTrack --> Buffer["Sliding Window Buffer
        - Positions: {P_1, ..., P_W}
        - Velocities: {V_1, ..., V_W}"]
    end

    subgraph FeatureExtractor["M3 Feature Extractor (M3FeatureExtractor)"]
        Buffer --> Extractor["Compute 12D Feature Vector
        1. Count & Density
        2. Velocity & Polarization
        3. Topology & Distances
        4. Temporal Derivatives"]
    end

    subgraph Downstream["Model Inference Tier"]
        Extractor --> Vec["Standardized Vector (12D)
        + is_metric_calibrated flag"]
        Vec --> M1["Tier 1: Fruin Rules"]
        Vec --> M2["Tier 2: XGBoost / RF"]
        Vec --> M3["Tier 3: Dilated TCN"]
    end
```

---

## 3. Mathematical Specification of the 12D Feature Vector

Every sliding temporal window of $W$ frames generates $\vec{f} = [f_0, f_1, \dots, f_{11}]^T$:

| Index | Feature Key | Mathematical Formulation | Physical Calibrated Unit | Uncalibrated Fallback | Interpretation |
|:---:|:---|:---|:---:|:---:|:---|
| **0** | `mean_pedestrian_count` | $\bar{N} = \frac{1}{W}\sum_{t=1}^W N_t$ | Count (scalar) | Count (scalar) | Average active detections in FOV |
| **1** | `max_pedestrian_count` | $N_{\max} = \max_{t \in \{1,\dots,W\}} (N_t)$ | Count (scalar) | Count (scalar) | Peak instantaneous crowd load |
| **2** | `estimated_density_m2` | $\bar{\rho} = \frac{1}{W}\sum_{t=1}^W \frac{N_t}{A_{\text{calibrated}}}$ | $\text{ped}/m^2$ | `0.0` (with status flag) | Calibrated physical crowd packing |
| **3** | `mean_speed` | $\bar{v} = \frac{1}{\sum N_t} \sum_{t=1}^W \sum_{i=1}^{N_t} \|\mathbf{v}_{i, t}\|$ | $m/s$ | Normalized $px/s$ (scaled by $1/D_{\text{diag}}$) | Average macroscopic flow velocity |
| **4** | `min_speed` | $v_{5\%} = \text{Percentile}_{5}(\{\|\mathbf{v}_{i, t}\|\})$ | $m/s$ | 5th-percentile normalized speed | Detects localized stationary bottlenecks |
| **5** | `speed_variance` | $\sigma_v^2 = \frac{1}{K}\sum (v_k - \bar{v})^2$ | $(m/s)^2$ | Normalized pixel speed variance | Velocity dispersion and turbulent halts |
| **6** | `flow_order_parameter` | $\Phi = \frac{1}{M}\left\|\sum_{k=1}^M \frac{\mathbf{v}_k}{\|\mathbf{v}_k\|}\right\|$ | $[0.0, 1.0]$ | $[0.0, 1.0]$ (on pixel headings) | Polarization (1.0 = laminar, 0.0 = turbulent) |
| **7** | `velocity_divergence` | $\bar{D} = \frac{2}{N(N-1)}\sum_{i<j}(1 - \cos\theta_{ij})$ | $[0.0, 2.0]$ | $[0.0, 2.0]$ | Pairwise heading dissimilarity |
| **8** | `mean_nearest_neighbor_dist` | $\bar{d}_{\text{NN}} = \frac{1}{N}\sum_{i=1}^N \min_{j \ne i} \|\mathbf{p}_i - \mathbf{p}_j\|$ | meters ($m$) | Normalized distance $[0.0, \sqrt{2}]$ | Local personal space compression |
| **9** | `edge_density` | $\xi = \frac{\sum_{i<j} \mathbb{I}(\|\mathbf{p}_i - \mathbf{p}_j\| \le r_0)}{\binom{N}{2}}$ | $[0.0, 1.0]$ ($r_0 = 2.0\text{ m}$) | Proximity $r_{px} \le 0.1 \times D_{\text{diag}}$ | Active proximity graph connectivity |
| **10**| `delta_density_dt` | $\frac{\Delta\rho}{\Delta t} = \frac{\rho_W - \rho_1}{(W-1)\Delta t}$ | $\text{ped}/(m^2\cdot s)$ | `0.0` | Accumulation or dissipation rate |
| **11**| `delta_speed_dt` | $\frac{\Delta v}{\Delta t} = \frac{\bar{v}_W - \bar{v}_1}{(W-1)\Delta t}$ | $m/s^2$ | Normalized speed delta rate | Acceleration or deceleration shock |

---

## 4. Operational Invariants & Graceful Fallback Modes

### 4.1 Calibration-Dependent Modes
Monocular surveillance cameras cannot evaluate physical meters without calibrated homography:
1. **Calibrated Mode (`is_metric_calibrated = True`)**:
   - Monitored ground plane area $A_{\text{calibrated}}$ (in $m^2$) is computed from perspective homography.
   - Velocities are mapped via plane projection into ground meters per second ($m/s$).
   - Proximity radius is set to $r_0 = 2.0\text{ meters}$.
2. **Uncalibrated Fallback Mode (`is_metric_calibrated = False`)**:
   - `estimated_density_m2` defaults deterministically to `0.0`.
   - `delta_density_dt` defaults deterministically to `0.0`.
   - Distances and speeds are normalized by the camera sensor diagonal $D_{\text{diag}} = \sqrt{W^2 + H^2}$.
   - Proximity radius is evaluated at $r_{px} = 0.1 \times D_{\text{diag}}$.
   - Downstream models receive the `PredictionStatus.CALIBRATION_REQUIRED` metadata flag.

### 4.2 Zero-Pedestrian Empty Scenes ($N = 0$)
When a camera observes an empty scene (hallway between train arrivals, empty night platform):
- All 12 feature values evaluate strictly and deterministically to `0.0`.
- The feature extractor emits `is_metric_calibrated = is_calibrated`.
- Downstream models classify the scene as `Safe` (LOS A) with `confidence = 1.0`.

### 4.3 Missing Detections & Tracking Dropouts
- If ByteTrack drops an ID for 1–2 frames, the sliding window aggregates available detections.
- Frames with zero detections within an active window contribute $0$ count and $0$ speed to the temporal window averages without throwing division-by-zero errors.
- Output arrays pass through `np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)` guaranteeing zero `NaN` or `Inf` propagation.

---

## 5. Leak-Free Preprocessing & Scaler Discipline

Data leakage across validation/test folds produces artificially inflated academic metrics:
1. **Scaler Boundary Rule**: Any normalization transform (e.g. `StandardScaler`, `RobustScaler`, or MinMax) must be fitted **exclusively on the training partition**:
   $$\mu_{\text{train}} = \frac{1}{M}\sum_{i \in \text{Train}} \vec{f}_i, \quad \sigma_{\text{train}} = \sqrt{\frac{1}{M}\sum_{i \in \text{Train}} (\vec{f}_i - \mu_{\text{train}})^2}$$
2. **Frozen Evaluation**: Validation, test, and live production inputs are transformed using $(\mu_{\text{train}}, \sigma_{\text{train}})$.
3. **Sequence Isolation**: Consecutive sliding windows from the same sequence must never be split across train and validation splits. Grouped splitting by sequence ID is strictly enforced.

---

## 6. Computational Efficiency & Latency Profile

Benchmarked on Intel Core i7-13700H (single CPU core, batch size = 1):
- **10-frame extraction time**: $0.42\text{ ms} \pm 0.08\text{ ms}$ for $N = 25$ pedestrians.
- **Pairwise distance matrix**: Optimized using vectorised NumPy broadcasting with diagonal masking in $\mathcal{O}(N^2)$ time.
- **Memory footprint**: $< 200\text{ KB}$ per extractor instance.
- **Real-time margin**: At $10\text{ fps}$, the available frame processing budget is $100.0\text{ ms}$. Feature extraction consumes $< 0.5\%$ of the total available frame budget.
