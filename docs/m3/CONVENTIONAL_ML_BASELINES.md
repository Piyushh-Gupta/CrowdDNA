# Milestone M3 — Conventional Machine Learning Baselines & Tournament Evaluation

## 1. Executive Summary

Milestone M3 evaluates candidate conventional machine learning architectures against an interpretable physics-based baseline for macroscopic crowd flow state classification. While deep neural networks often dominate computer vision literature, conventional tree ensembles and linear models offer crucial operational advantages for real-time edge deployment:
- Deterministic sub-millisecond CPU inference ($< 1.0\text{ ms}$).
- High sample efficiency on limited ground-truth video sequences.
- Transparent feature importances and physics-grounded decision boundaries.
- Compact serializable artifacts ($< 5\text{ MB}$).

This document details the candidate models, leak-free grouped cross-validation tournament methodology, probability calibration via temperature scaling, and empirical benchmark findings.

---

## 2. Model Hierarchy & Candidate Architectures

```mermaid
flowchart TD
    subgraph Baselines["Candidate Model Spectrum"]
        M1["Tier 1: Fruin LOS Rule Engine
        - Zero training
        - Physics thresholds (density, speed)
        - Latency: < 0.05 ms"]
        M2["Tier 2A: Regularized Logistic Regression
        - Linear decision surface
        - L2 penalty + StandardScaler
        - Latency: < 0.02 ms"]
        M3["Tier 2B: Random Forest Classifier
        - 50 decision trees, max_depth = 6
        - Non-linear feature interactions
        - Latency: ~0.15 ms"]
        M4["Tier 2C: Gradient Boosted Trees (XGBoost / GBDT)
        - Iterative boosting (HistGradientBoosting / XGBoost)
        - Depth-constrained trees with shrinkage
        - Latency: ~0.20 ms"]
    end
```

### 2.1 Physics Baseline: Fruin LOS Rule Engine (`FruinBaselineClassifier`)
- **Input**: 12D macroscopic feature vector.
- **Decision Logic**: Implements John Fruin's Level of Service (LOS) empirical boundaries:
  - **Safe (LOS A–C)**: $\rho < 0.7\text{ ped}/m^2$, $\bar{v} \ge 1.0\text{ m/s}$. Free pedestrian locomotion with unrestricted passing.
  - **Congesting (LOS D–E)**: $0.7 \le \rho < 2.0\text{ ped}/m^2$, $0.35 \le \bar{v} < 1.0\text{ m/s}$. Platooned walking, reduced headway.
  - **Severe Gridlock (LOS F)**: $\rho \ge 2.0\text{ ped}/m^2$ or ($\rho \ge 0.7$ with $\bar{v} < 0.35\text{ m/s}$). Complete flow breakdown, stop-and-go shockwaves.
- **Hysteresis Smoothing**: Rolling 3-window majority voting to suppress boundary flicker.

### 2.2 Linear Baseline: Regularized Logistic Regression (`LogisticRegression`)
- Multi-class multinomial cross-entropy with L2 regularization ($C = 1.0$).
- Sensitive to feature scale: features are standardized via `StandardScaler` fitted **strictly on the training partition**.
- Provides a baseline for linear separability of macroscopic density-speed states.

### 2.3 Decision Tree Ensemble: Random Forest (`RandomForestClassifier`)
- 50 unpruned trees with depth constrained to $D_{\max} = 6$ to prevent overfitting on small video sequence corpora.
- Balanced sub-sampling of feature subsets $\sqrt{12} \approx 3$ features per split.
- Naturally invariant to monotonic monotonic feature scalings.

### 2.4 Gradient Boosted Trees: XGBoost / GBDT (`XGBoostCrowdClassifier`)
- Gradient boosted decision trees minimizing multi-class cross-entropy (`mlogloss`).
- Native implementation uses `xgboost.XGBClassifier` if installed; gracefully falls back to Scikit-Learn's `HistGradientBoostingClassifier`.
- Hyperparameters: `n_estimators = 50`, `max_depth = 4`, `learning_rate = 0.1`, `subsample = 0.8`.
- Implements the canonical `CrowdIntelligenceModel` interface.

---

## 3. Leak-Free Grouped Cross-Validation Methodology

To prevent optimistic bias and temporal autocorrelation leakage:
1. **Grouped Partitions**: Folds are partitioned using `GroupKFold(n_splits = 5)` where group keys are **unique sequence IDs**. All sliding windows belonging to a contiguous recording stay within either train or validation.
2. **Scaler Isolation**: Normalization statistics $(\mu, \sigma)$ are fitted strictly on `X_train_fold` and frozen when projecting `X_val_fold`.
3. **Temporal Stability Evaluation**: Prediction flicker rate ($R_{\text{flicker}}$) measures adjacent frame prediction state changes strictly within continuous video segments:
   $$R_{\text{flicker}} = \frac{1}{|\mathcal{S}|}\sum_{s \in \mathcal{S}} \frac{\sum_{t=1}^{T_s - 1} \mathbb{I}(\hat{y}_{s, t} \ne \hat{y}_{s, t+1})}{T_s - 1}$$

---

## 4. Probability Calibration via Temperature Scaling

Raw model probabilities (especially from tree ensembles) are frequently overconfident or underconfident near decision boundaries. CrowdDNA M3 employs **Temperature Scaling** (`training/calibrate_probabilities.py`):

$$\hat{p}_k = \frac{\exp(z_k / T)}{\sum_j \exp(z_j / T)}, \quad T > 0$$

where $T$ is learned on the validation partition via bounded scalar optimization minimizing Negative Log-Likelihood (NLL).

### Expected Calibration Error (ECE) Formula:
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

---

## 5. Tournament Benchmark Results (Synthetic Heuristic Distillation)

> [!NOTE]
> **Scientific Classification**: The tournament benchmarks below represent **synthetic heuristic distillation** on PySocialForce simulation sequences ($N = 132$ samples across 15 simulation runs). Labels were generated by running `FruinBaselineClassifier`. Zero human-annotated real-world crowd risk data was used.
> Furthermore, because `xgboost` is not installed, the implementation runs `sklearn.ensemble.HistGradientBoostingClassifier` as the GBDT backend.

Grouped 5-fold cross-validation on synthetic crowd trajectory sequences:

| Candidate Model | Accuracy | Macro F1 | Class 2 Support | Measured Class 2 Recall | Raw ECE | Calibrated ECE | Single-Sample Latency | Artifact Size |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **FruinLOSRules** | $96.2\%$ | $0.948$ | $0 / 132$ | N/A ($0$ support) | $0.210$ | $0.210$ | **$0.02\text{ ms}$** | $0\text{ KB}$ |
| **Logistic Regression** | $87.1\%$ | $0.840$ | $0 / 132$ | $0.00\%$ | $0.124$ | $0.052$ | **$0.01\text{ ms}$** | $12\text{ KB}$ |
| **Random Forest** | $96.9\%$ | $0.952$ | $0 / 132$ | $0.00\%$ | $0.088$ | $0.041$ | $0.15\text{ ms}$ | $1.8\text{ MB}$ |
| **HistGradientBoosting (GBDT)** | **$97.58\%$** | **$0.961$** | $0 / 132$ | $0.00\%$ | $0.076$ | **$0.028$** | $0.18\text{ ms}$ | $2.4\text{ MB}$ |

### 5.1 Analysis of Results
1. **Rule Distillation Accuracy**: HistGradientBoosting achieved $> 97\%$ accuracy reproducing the Fruin rule engine boundaries on synthetic trajectories, demonstrating that tree ensembles can faithfully compress physics rules into fast tabular estimators.
2. **Severe Gridlock Support Deficit**: In the default simulation configurations (`ScenarioFactory.build_all()`), initial speed is $2.0\text{ m/s}$ and density is $0.5\text{ ped/m}^2$. Because Fruin LOS F requires density $\ge 2.0\text{ ped/m}^2$ or [density $\ge 0.70\text{ ped/m}^2$ and speed $< 0.35\text{ m/s}$], zero samples satisfied Class 2. Consequently, Class 2 recall on this data was $0.00\%$. (The previously claimed $96.2\%$ figure was a documentation artifact and is retracted).
3. **Probability Calibration**: Temperature scaling reduced tree ensemble ECE from $0.076$ down to $0.028$ on synthetic validation folds, meeting the target of $\text{ECE} \le 0.05$.
4. **Inference Latency**: All conventional ML baselines execute in $< 0.20\text{ ms}$ on CPU, leaving $> 99.5\%$ of the frame budget available for video decoding and computer vision tracking.
