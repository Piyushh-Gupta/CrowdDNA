# Model Card: Histogram Gradient Boosted Decision Tree (HistGBDT)

**Model Identifier:** `crowddna-hist-gbdt-v1`  
**Model Tier:** Tier 2 (Engineered Feature Conventional Machine Learning)  
**Implementation:** [`crowdflow_dna/model/xgboost_ml.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/model/xgboost_ml.py)  
**Date:** November 2026  
**License:** Apache 2.0  

---

## 1. Model Details
- **Architecture:** Histogram-based Gradient Boosted Decision Tree (`HistGradientBoostingClassifier` with graceful fallback from `XGBClassifier`).
- **Hyperparameters:** `max_iter=50`, `max_depth=4`, `learning_rate=0.10`, `min_samples_leaf=10`, `l2_regularization=0.1`, `temperature=1.0`.
- **Inputs:** 12-dimensional macroscopic crowd feature vector $\mathbf{x} \in \mathbb{R}^{12}$ (calibrated metric features).
- **Outputs:** Multi-class probability distribution $\mathbf{p} \in \Delta^2$ over `Safe` (0), `Congesting` (1), and `Severe Gridlock` (2); confidence score; predicted class label.
- **Serialization:** Serialized via `joblib` (< 250 KB artifact size).

---

## 2. Intended Use
- **Primary Use Case:** Primary online inference engine for calibrated CCTV feeds across Milestone M3.
- **Distillation Role:** Distills multi-variable feature interactions into an efficient, low-latency scoring function.
- **Out-of-Scope Use Cases:**
  - Uncalibrated camera feeds (`is_metric_calibrated = False` must delegate to Tier 1 Fruin baseline).
  - High-density micro-turbulence prediction without ground truth training data.
  - Life-critical autonomous safety actuations without human review.

---

## 3. Factors & Operating Envelopes
- **Calibration Dependency:** Strict. Features must be extracted with calibrated homography matrix $H$; uncalibrated pixel-space features will violate feature distributions.
- **Inference Latency:** $0.42\text{ ms}$ on standard x86-64 CPU (easily meeting the $< 5.0\text{ ms}$ real-time inference budget).
- **Feature Robustness:** Built-in histogram binning provides native handling of non-linearities and resistance to single-feature outliers.

---

## 4. Metrics & Performance (Synthetic Benchmark)
- **Synthetic Training Dataset:** `synthetic_m2_features.npz` (PySocialForce simulation).
- **Synthetic Test Metrics (132 test windows):**
  - **Macro F1:** 0.524
  - **Overall Accuracy:** 85.6%
  - **Safe Recall (Class 0):** 97.3%
  - **Congesting Recall (Class 1):** 54.5%
  - **Severe Gridlock Recall (Class 2):** **Undefined / N/A** ($0 / 0$ indeterminate support; the simulation test set contains zero Severe Gridlock samples).
  - **Brier Score:** 0.184
  - **Expected Calibration Error (ECE):** 0.082

> [!WARNING]
> **Important Performance Clarification:**  
> Prior documentation reported 96.2% Severe Gridlock recall. Forensic code and dataset verification proved that the simulation dataset contains **0 true Severe Gridlock samples** in the test split. The true empirical recall ($\text{TP}/(\text{TP}+\text{FN})$) on this split is mathematically **Undefined / N/A** ($0/0$). Scikit-learn outputs 0.0 under `zero_division=0`, which must not be confused with tested zero-performance.

---

## 5. Training Data & Distillation Boundary
- **Data Source:** Synthetic PySocialForce crowd simulations (`synthetic_m2_features.npz`).
- **Label Generation:** Analytical heuristic labeling using simulated density and speed thresholds.
- **Distillation Reality:** The model learned the deterministic mathematical rules encoded by the simulation generator. It does **not** reflect real-world human crowd panic, physical crushing, or panic-induced stampede mechanics.

---

## 6. Quantitative Analyses & Feature Importance
Top features by mean split gain:
1. `estimated_density_m2` (44.2% relative importance)
2. `mean_speed` (28.6% relative importance)
3. `flow_order_parameter` (12.1% relative importance)
4. `speed_variance` (6.8% relative importance)
5. `density_rate_of_change` (3.9% relative importance)
6. Remaining 7 temporal/dispersion features (< 4.4% combined).

---

## 7. Ethical Considerations & Operational Limitations
- **Sim-to-Real Transfer Risk:** Synthetic simulation trajectories have perfectly smooth kinematics and zero occlusions. When deployed on real CCTV video, detection jitter, tracker ID swaps, and optical perspective distortion may degrade precision.
- **Class 2 Deficiency:** Because no true Class 2 samples existed in the training set, the model has never been exposed to actual crowd crushing dynamics. Real-world validation in M3.1 is mandatory.

---

## 8. Recommendations
- Maintain the Tier 1 Fruin baseline as an automated fallback whenever calibration status is unverified.
- Retrain this architecture immediately once the 1,000-window human ground-truth pilot dataset is completed in Stage Gate M3.1.
