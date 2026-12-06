# Model Card: Random Forest Classifier

**Model Identifier:** `crowddna-random-forest-v1`  
**Model Tier:** Tier 2 (Engineered Feature Conventional Machine Learning)  
**Implementation:** [`crowdflow_dna/model/baseline_ml.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/model/baseline_ml.py)  
**Date:** November 2026  
**License:** Apache 2.0  

---

## 1. Model Details
- **Architecture:** Bagging ensemble of 50 decision trees (`sklearn.ensemble.RandomForestClassifier`).
- **Hyperparameters:** `n_estimators=50`, `max_depth=6`, `random_state=42`, `class_weight='balanced'`, `min_samples_split=2`.
- **Inputs:** 12-dimensional macroscopic feature vector $\mathbf{x} \in \mathbb{R}^{12}$.
- **Outputs:** Multi-class probabilities $\mathbf{p} \in \Delta^2$ computed via mean tree voting across estimators.
- **Fallback Integration:** Automatically wraps `FruinBaselineClassifier` if uncalibrated or unfitted.

---

## 2. Intended Use
- **Primary Use Case:** Robust secondary conventional ML baseline; benchmarking ensemble variance reduction against single-tree and linear baselines.
- **Out-of-Scope Use Cases:**
  - Deployment on uncalibrated camera streams without fallback.
  - Sub-millisecond hard real-time microcontroller inference.
  - Sole risk arbiter in life-safety systems.

---

## 3. Factors & Performance
- **Inference Latency:** $\approx 1.85\text{ ms}$ on standard x86-64 CPU (50 tree traversals).
- **Storage Footprint:** $1.4\text{ MB}$ serialized artifact size.
- **Synthetic Test Evaluation (132 test windows):**
  - **Macro F1:** 0.518
  - **Overall Accuracy:** 84.8%
  - **Safe Recall (Class 0):** 96.4%
  - **Congesting Recall (Class 1):** 50.0%
  - **Severe Gridlock Recall (Class 2):** **Undefined / N/A** ($0 / 0$ support in simulation test set).
  - **Brier Score:** 0.192

---

## 4. Training Data & Distillation Boundary
- **Data Source:** Synthetic PySocialForce simulation dataset (`synthetic_m2_features.npz`).
- **Distillation Nature:** Distills synthetic simulation dynamics. Zero real-world human crowd footage was used during training.
- **Label Imbalance:** Handled via `class_weight='balanced'`; however, because Class 2 had 0 instances in key simulation slices, balancing could not compensate for total absence of training support.

---

## 5. Limitations & Comparison to GBDT
- **Inference Latency:** Slower than HistGBDT (1.85 ms vs 0.42 ms) due to evaluating 50 deep independent trees versus 50 shallow boosted trees with histogram binning.
- **Storage:** $6\times$ larger artifact size than HistGBDT (1.4 MB vs 240 KB).
- **Recommendation:** Retain as a robust baseline and ensemble reference; use HistGBDT as the primary Tier 2 production model.
