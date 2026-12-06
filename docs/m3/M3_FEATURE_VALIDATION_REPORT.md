# Milestone M3 — Feature Engineering & Temporal Behavior Validation Report

**Document Version**: 1.0.0  
**Milestone**: Milestone M3 — Feature Contract & Dynamics Analysis  
**Date**: November 15, 2026  
**Auditor**: Principal AI/ML Systems Architect & Research Scientist  
**Governing Contract**: [`docs/m3/contracts/FEATURE_CONTRACT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/contracts/FEATURE_CONTRACT.md)  
**Implementation**: [`crowdflow_dna/features/m3_feature_extractor.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/features/m3_feature_extractor.py)  

---

## 1. Executive Summary

Milestone M3 standardizes a versioned **12-dimensional macroscopic feature representation** ($\vec{f} \in \mathbb{R}^{12}$) extracted from a temporal sliding window ($W = 10\text{ frames}$, approx. $0.33\text{--}1.4\text{ s}$ depending on camera frame rate). 

All conventional machine learning architectures (Tier 2 Random Forest, HistGradientBoosting, Logistic Regression) and deep sequence models (Tier 3 Causal Dilated TCN) consume this exact representation.

This report documents the mathematical definition, dimensional units, calibration dependence, noise sensitivity, and missing-data behavior for every feature in the canonical vector, evaluates additional temporal candidate features, and details numerical stability safeguards.

---

## 2. Canonical 12D Feature Catalog & Mathematical Formulation

### 2.1 Feature 0: `mean_pedestrian_count`
- **Formula**: $\bar{N} = \frac{1}{W} \sum_{t=1}^W N_t$
- **Units**: Integer count (scalar).
- **Physical vs. Image Interpretation**: Invariant across calibrated and uncalibrated feeds. Represents detected pedestrian heads/bodies within camera FOV.
- **Calibration Dependency**: None.
- **Noise Sensitivity**: Sensitive to detector false positives/negatives in distant background. Mitigated by ByteTrack multi-frame confirmation.
- **Empty / Missing Behavior**: Defaults deterministically to `0.0`.

### 2.2 Feature 1: `max_pedestrian_count`
- **Formula**: $N_{\max} = \max_{t \in [1, W]} N_t$
- **Units**: Integer count (scalar).
- **Physical vs. Image Interpretation**: Peak momentary occupancy in window. Captures surge arrivals.
- **Calibration Dependency**: None.
- **Noise Sensitivity**: Sensitive to single-frame detector spikes; bounded by window length $W=10$.
- **Empty / Missing Behavior**: Defaults to `0.0`.

### 2.3 Feature 2: `estimated_density_m2`
- **Formula**: $\rho = \frac{1}{W} \sum_{t=1}^W \frac{N_t}{A_{\text{calibrated}}}$ where $A_{\text{calibrated}}$ is computed via Shoelace formula.
- **Units**: $\text{ped}/m^2$ (pedestrians per square meter).
- **Physical vs. Image Interpretation**:
  - **Calibrated**: True physical ground surface concentration.
  - **Uncalibrated**: Strictly set to `0.0` with pipeline status emitting `PredictionStatus.CALIBRATION_REQUIRED`.
- **Calibration Dependency**: **MANDATORY**. Strictly requires verified planar homography $\mathbf{H}$.
- **Noise Sensitivity**: Amplified if surveyed ROI area is excessively small ($< 5\text{ m}^2$). Enforces $A_{\min} = 10^{-4}\text{ m}^2$.

### 2.4 Feature 3: `mean_speed`
- **Formula**: $\bar{v} = \frac{1}{K} \sum_{k=1}^K \|\mathbf{v}_k\|_2$ across all active track velocity vectors in window.
- **Units**:
  - **Calibrated**: $m/s$ (ground velocity computed from feet contact points).
  - **Uncalibrated**: Normalized image velocity ($px/s$ scaled by frame dimensions).
- **Calibration Dependency**: Optional (uses normalized pixel displacement when uncalibrated).
- **Noise Sensitivity**: Tracker bounding-box aspect ratio jitter can induce spurious velocity noise. Filtered by ByteTrack Kalman smoothing.

### 2.5 Feature 4: `min_speed`
- **Formula**: $v_{\text{min}} = \text{Percentile}_{5\%}(\{\|\mathbf{v}_k\|\})$
- **Units**: $m/s$ (calibrated) or normalized $px/s$ (uncalibrated).
- **Physical vs. Image Interpretation**: Diagnoses localized stationary queues, halted pedestrians, or shockwave nucleation.
- **Calibration Dependency**: Optional.
- **Noise Sensitivity**: Resilient to single-agent tracking drops due to 5th-percentile aggregation.

### 2.6 Feature 5: `speed_variance`
- **Formula**: $\sigma_v^2 = \frac{1}{K} \sum_{k=1}^K (\|\mathbf{v}_k\| - \bar{v})^2$
- **Units**: $(m/s)^2$ (calibrated).
- **Physical vs. Image Interpretation**: Direct proxy for flow turbulence. Laminar flow exhibits low variance ($\sigma_v^2 \approx 0$); mixed stop-and-go congestion exhibits high variance.
- **Calibration Dependency**: Optional.
- **Noise Sensitivity**: Moderate. High tracking fragmentation inflates variance.

### 2.7 Feature 6: `flow_order_parameter`
- **Formula**: $\Phi = \frac{1}{N} \left\| \sum_{i=1}^N \hat{\mathbf{v}}_i \right\|_2$ where $\hat{\mathbf{v}}_i = \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|_2}$
- **Units**: Dimensionless scalar in $[0.0, 1.0]$.
- **Physical vs. Image Interpretation**:
  - $\Phi \to 1.0$: Perfectly ordered, unidirectional laminar flow.
  - $\Phi \to 0.0$: Disordered, multi-directional turbulence or colliding counter-flows.
- **Calibration Dependency**: None (headings are scale-invariant).
- **Noise Sensitivity**: Zero-velocity vectors are masked to prevent division by zero ($\|\mathbf{v}\| < 10^{-6} \implies \hat{\mathbf{v}} = \mathbf{0}$).

### 2.8 Feature 7: `velocity_divergence`
- **Formula**: $\text{Div} = \frac{2}{N(N-1)} \sum_{i < j} (1 - \cos(\theta_{ij}))$
- **Units**: Dimensionless scalar in $[0.0, 2.0]$.
- **Physical vs. Image Interpretation**: Measures angular dispersion between pedestrian trajectories. $\text{Div} \to 0$ for parallel movement; $\text{Div} \to 2$ for direct head-on collision vectors.
- **Calibration Dependency**: None.

### 2.9 Feature 8: `mean_nearest_neighbor_dist`
- **Formula**: $\bar{d}_{\text{NND}} = \frac{1}{N} \sum_{i=1}^N \min_{j \ne i} \|\mathbf{x}_i - \mathbf{x}_j\|_2$
- **Units**: Meters ($m$) if calibrated; normalized diagonal units $[0, \sqrt{2}]$ if uncalibrated.
- **Physical vs. Image Interpretation**: Measures personal interpersonal space. Fruin LOS breakdown occurs when $d_{\text{NND}} < 0.40\text{ m}$.
- **Calibration Dependency**: Optional.

### 2.10 Feature 9: `edge_density`
- **Formula**: $\eta_{\text{edge}} = \frac{|\mathcal{E}_{\text{prox}}|}{\binom{N}{2}}$ where $(i, j) \in \mathcal{E}_{\text{prox}} \iff \|\mathbf{x}_i - \mathbf{x}_j\|_2 \le r_{\text{prox}}$ ($r = 2.0\text{ m}$).
- **Units**: Ratio in $[0.0, 1.0]$.
- **Physical vs. Image Interpretation**: Spatial interaction graph connectivity. Captures crowd cluster formation.
- **Calibration Dependency**: Optional ($r_{\text{prox}} = 0.1 \times \text{diagonal}$ in pixel mode).

### 2.11 Feature 10: `delta_density_dt`
- **Formula**: $\frac{\Delta \rho}{\Delta t} = \frac{\rho_W - \rho_1}{(W - 1)\Delta t}$
- **Units**: $\text{ped}/(m^2 \cdot s)$ (calibrated).
- **Physical vs. Image Interpretation**: Temporal rate of concentration growth. Rapid positive slope signals impending bottleneck collapse.
- **Calibration Dependency**: Mandatory for physical units; strictly $0.0$ if uncalibrated.

### 2.12 Feature 11: `delta_speed_dt`
- **Formula**: $\frac{\Delta \bar{v}}{\Delta t} = \frac{\bar{v}_W - \bar{v}_1}{(W - 1)\Delta t}$
- **Units**: $m/s^2$ (calibrated).
- **Physical vs. Image Interpretation**: Macroscopic crowd acceleration/deceleration. Sharp negative deceleration indicates shockwave arrival.
- **Calibration Dependency**: Optional.

---

## 3. Investigated Temporal Extensions (Research Exploration)

The research exploration investigated candidate features beyond the 12D baseline:

| Candidate Extension | Mathematical Concept | Research Motivation | Adoption Status | Justification |
|---|---|---|:---:|---|
| **Local Density Gini Index** | Gini coefficient over Delaunay cells | Identifies uneven crowd clustering | **Rejected for M3** | Highly sensitive to small $N < 10$; redundant with `edge_density`. |
| **Track Persistence Ratio** | $\frac{N_{\text{persisted}}}{N_{\text{detected}}}$ | Flags severe occlusion drops | **Adopted as QA Metric** | Retained in tracking diagnostics rather than classifier input. |
| **Spectral Flow Entropy** | Fourier transform of velocity norms | Detects periodic stop-and-go waves | **Deferred to M3.3** | Requires longer temporal windows ($W \ge 90$ frames = 3.0s) than standard $W=10$. |
| **Headway Contraction Rate** | $\frac{d}{dt}(d_{\text{NND}})$ | Early warning of bottleneck collapse | **Deferred to M3.3** | Highly correlated with `delta_density_dt`. |

---

## 4. Numerical Stability & Resilience Validation

[`crowdflow_dna/features/m3_feature_extractor.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/features/m3_feature_extractor.py#L90-L93) enforces strict numerical sanitization:
1. **NaN / Inf Elimination**: All extracted vectors pass through `np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)`.
2. **Zero Division Protections**:
   - Empty scenes ($N = 0$): Deterministically returns zero vector $\vec{0}_{12}$.
   - Single agent ($N = 1$): Pairwise metrics (`velocity_divergence`, `edge_density`, `nearest_neighbor_dist`) evaluate safely to $0.0$ without dividing by $N(N-1) = 0$.
3. **Tracking Interruptions**: If ByteTrack drops an ID mid-window, position and velocity lists process remaining active tracks without throwing indexing errors.
4. **Frame-Rate Invariance**: Parameter `dt` normalizes all time derivatives, ensuring consistent feature scaling across $7.0\text{ fps}$ (PETS), $25.0\text{ fps}$ (MOT20), and $30.0\text{ fps}$ feeds.
