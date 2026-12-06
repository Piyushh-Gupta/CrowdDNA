# Milestone M3 — Frozen Shared Feature Contract

## 1. Document Metadata
- **Status**: **FROZEN CANONICAL CONTRACT**
- **Milestone**: Milestone M3 — Real-World Data Foundation & Validation
- **Scope**: Canonical 12-dimensional summary feature vector extracted per temporal sliding window ($W = 10$ frames).

---

## 2. Feature Vector Specification ($\vec{f} \in \mathbb{R}^{12}$)

Every sliding window of $W = 10$ frames generates a standardized 12-dimensional vector. All conventional machine learning models (Random Forest, XGBoost, Logistic Regression) consume this exact vector layout:

| Index | Feature Name | Description & Mathematical Definition | Calibrated Unit | Uncalibrated Fallback |
|:---:|:---|:---|:---:|:---:|
| `0` | `mean_pedestrian_count` | Average active detections per frame across window: $\frac{1}{W}\sum_{t=1}^W N_t$ | Count (scalar) | Count (scalar) |
| `1` | `max_pedestrian_count` | Peak detected count in any single frame in window: $\max_t(N_t)$ | Count (scalar) | Count (scalar) |
| `2` | `estimated_density_m2` | Mean physical density: $\frac{1}{W}\sum_{t=1}^W \frac{N_t}{A_{\text{calibrated}}}$ | $\text{ped}/m^2$ | `0.0` (with `CALIBRATION_REQUIRED` flag) |
| `3` | `mean_speed` | Mean ground speed of all active pedestrian tracks across window | $m/s$ | Normalized image speed ($px/s$ scaled by $1/W$) |
| `4` | `min_speed` | 5th-percentile speed (captures localized stationary jamming) | $m/s$ | 5th-percentile normalized pixel speed |
| `5` | `speed_variance` | Empirical variance of pedestrian speeds across window: $\text{Var}(v)$ | $(m/s)^2$ | Normalized pixel speed variance |
| `6` | `flow_order_parameter` | Global velocity polarization: $\Phi = \frac{1}{N} \|\sum_{i=1}^N \hat{\mathbf{v}}_i\|$ | $[0, 1]$ (laminar $\to 1$, turbulent $\to 0$) | $[0, 1]$ (computed on pixel velocity headings) |
| `7` | `velocity_divergence` | Mean pairwise cosine dissimilarity: $\frac{2}{N(N-1)}\sum_{i<j}(1 - \cos(\theta_{ij}))$ | $[0, 2]$ | $[0, 2]$ |
| `8` | `mean_nearest_neighbor_dist`| Mean Euclidean distance to closest active pedestrian | meters ($m$) | Normalized distance $[0, \sqrt{2}]$ |
| `9` | `edge_density` | Active proximity graph edges ($r \le 2.0\text{ m}$) divided by $\binom{N}{2}$ | $[0, 1]$ | $[0, 1]$ (proximity $r_{px} \le 0.1 \times \text{diagonal}$) |
| `10`| `delta_density_dt` | Density rate of change over window: $\frac{\rho_W - \rho_1}{(W-1)\Delta t}$ | $\text{ped}/(m^2\cdot s)$ | `0.0` |
| `11`| `delta_speed_dt` | Mean velocity rate of change over window: $\frac{v_W - v_1}{(W-1)\Delta t}$ | $m/s^2$ | Normalized velocity rate of change |

---

## 3. Strict Preprocessing & Normalization Discipline

To prevent fatal data leakage during model training and evaluation:

1. **Scaler Fitting Boundary**: Normalization scalers (e.g., `StandardScaler`, `RobustScaler`) shall be fitted **strictly on the training partition**.
2. **Frozen Transformation**: Validation, test, and live inference features are transformed using frozen training statistics $(\mu_{\text{train}}, \sigma_{\text{train}})$.
3. **Missing Value Policy**:
   - In zero-pedestrian empty scenes ($N = 0$), all velocity, distance, and density fields default deterministically to `0.0`.
   - Feature extractors shall never emit `NaN` or `Inf`.
4. **Calibration Metadata Attachment**: The feature extractor returns both the 12D NumPy array and a boolean metadata flag `is_metric_calibrated: bool`.
