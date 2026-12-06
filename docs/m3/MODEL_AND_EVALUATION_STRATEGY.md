# Milestone M3 — Model Architecture & Scientific Evaluation Strategy

## 1. Executive Summary & Experimental Philosophy

Milestone M2 established an operational 3-tier hierarchy:
- **Tier 1**: Fruin Level of Service (LOS) Rule Baseline (`FruinBaselineClassifier`)
- **Tier 2**: Engineered Feature Machine Learning (`ConventionalCrowdClassifier`, Random Forest)
- **Tier 3**: Deep Spatiotemporal Graph Neural Network (`InferenceRuntime`, GATv2 + GRU)

In empirical machine learning, complex deep neural networks frequently overfit on limited video datasets, underperform tree ensembles on tabular features, and introduce heavy GPU runtime latency without delivering operational value.

The core principle of Milestone M3 is **Empirical Parsimony**:
> A more complex deep learning model shall be selected for production deployment **if and only if** it demonstrates statistically verifiable superior performance over simpler baselines on held-out, cross-camera real-world validation splits, while meeting strict CPU/edge latency budgets.
>
> Furthermore, **synthetic benchmark performance demonstrates algorithm implementation and heuristic distillation, NOT real-world reliability**. Real-world generalization can only be established through empirical evaluation on real video datasets.

---

## 2. Model Architecture Exploration Matrix

```mermaid
flowchart TD
    subgraph Candidate_Architectures["M3 Candidate Model Families"]
        B1["1. Physics Baseline:
        Fruin LOS Rule Engine"]
        B2["2. Linear Baseline:
        Regularized Logistic Regression"]
        B3["3. Tree Ensembles:
        Random Forest & XGBoost / LightGBM"]
        B4["4. Temporal Sequence:
        Temporal Convolutional Network (TCN) / GRU"]
        B5["5. Spatiotemporal Graph:
        GATv2 + GRU (CrowdDNAModel)"]
        B6["6. Attention Transformer:
        Spatio-Temporal Graph Transformer (STGT)"]
    end
```

### 2.1 Model Architecture Comparative Analysis

| Architecture Family | Candidate Implementations | Input Representation | Experimental Latency Target | Sample Efficiency | Strengths | Vulnerabilities & Failure Modes |
|---|---|---|:---:|:---:|---|---|
| **Physics Heuristics** | `FruinBaselineClassifier` | Calibrated density ($\rho$) and velocity ($v$) | **$< 0.2\text{ ms}$** (CPU) | Infinite (Zero training required) | $100\%$ interpretable; zero data leakage; deterministic safety fallback. | Fixed thresholds fail on non-standard geometry, visual noise, or culture-specific crowd dynamics. |
| **Linear Models** | Logistic Regression (L2 / ElasticNet) | 12D Engineered Summary Vector $\vec{f} \in \mathbb{R}^{12}$ | **$< 0.1\text{ ms}$** (CPU) | High ($< 500$ samples) | Transparent coefficients; calibrated probabilities via sigmoid. | Incapable of modelling non-linear density-velocity transitions (fundamental diagram curvature). |
| **Tree Ensembles** | Random Forest (`scikit-learn`), XGBoost, LightGBM | 12D Engineered Summary Vector $\vec{f} \in \mathbb{R}^{12}$ | **$0.5\text{--}1.5\text{ ms}$** (CPU) | Very High ($1,000\text{--}5,000$ samples) | Robust to unnormalized features; captures non-linear feature interactions; low memory ($< 5\text{ MB}$). | Tree models cannot extrapolate beyond training feature ranges; discrete step predictions. |
| **Temporal 1D Sequence** | Temporal Convolutional Network (TCN) / Bidirectional GRU | Sequence of 12D vectors across window ($W \times 12$) | **$3.0\text{--}8.0\text{ ms}$** (CPU) | Moderate ($5,000\text{--}20,000$ samples) | Captures temporal wave propagation and velocity decay gradients directly. | Disregards 2D spatial graph topology; requires fixed sequence length. |
| **Spatiotemporal Graph** | GATv2 + GRU (`CrowdDNAModel`) | Sequence of PyG Proximity Graphs ($W$ graphs, $r \le 2.0\text{ m}$) | **$15\text{--}45\text{ ms}$** (CPU/GPU) | Low ($> 20,000$ samples) | Dynamically learns interpersonal agent interactions and local shockwave clustering. | High risk of overfitting; sensitive to tracking dropouts; computationally expensive on CPU. |
| **Spatio-Temporal Transformer** | Graph Transformer with Temporal Self-Attention | Tokenized agent trajectory embeddings | **$30\text{--}80\text{ ms}$** (GPU) | Very Low ($> 50,000$ samples) | Unbounded temporal attention span; global flow context. | Prohibitive training cost; massive data appetite; edge deployment infeasible. |

---

## 3. Separation of Independent Prediction Objectives

Crowd intelligence comprises distinct mathematical and operational tasks that must never be conflated:

```mermaid
flowchart LR
    Task1["1. Crowd Counting
    Target: Count N (Head points)"]
    Task2["2. Density Estimation
    Target: Density Map (ped/m^2)"]
    Task3["3. Flow Velocity Analysis
    Target: Vector Field v (m/s)"]
    Task4["4. Congestion Detection
    Target: Active State (LOS A-F)"]
    Task5["5. Congestion Forecasting
    Target: Lead-time State at t + Delta_t"]
    Task6["6. Dangerous Event Alert
    Target: Structural Collapse / Panic"]
```

1. **Crowd Counting**: Regression task predicting scalar $N \in \mathbb{N}$ (Evaluation: MAE, RMSE).
2. **Crowd Density Estimation**: Spatial regression estimating continuous surface $\rho(x, y) \in \mathbb{R}^+$ (Evaluation: Mean Relative Error, Peak Density Error).
3. **Crowd Flow Analysis**: Vector regression estimating macroscopic velocity field $\mathbf{V}(x, y) \in \mathbb{R}^2$ and flow order parameter $\Phi \in [0, 1]$ (Evaluation: Angular Error, Velocity RMSE).
4. **Congestion Detection (Current State)**: Multi-class classification predicting current regime for active window $t$ (Evaluation: Macro F1, Severe Gridlock Recall).
5. **Congestion Forecasting (Lead-Time Prediction)**: Time-series forecasting predicting crowd regime at future horizon $t + \Delta t$ (where $\Delta t \in \{5\text{ s}, 10\text{ s}, 30\text{ s}\}$).
6. **Dangerous Event Detection**: High-specificity binary classification identifying localized structural crush risk or stampede turbulence (Evaluation: False Positive Rate $< 0.1\%$).

---

## 4. Leak-Free Cross-Camera Partitioning Strategy

Data leakage is the primary cause of inflated academic benchmarks that fail in production. Milestone M3 enforces strict non-overlapping partitions:

```mermaid
flowchart TD
    subgraph Raw_Video_Corpus["Raw Video Dataset Corpus"]
        Cam1["Camera Scene 1 (PETS View 1)"]
        Cam2["Camera Scene 2 (PETS View 2)"]
        Cam3["Camera Scene 3 (MOT20-01)"]
        Cam4["Camera Scene 4 (MOT20-02)"]
        Cam5["Camera Scene 5 (NYGC Concourse)"]
        Cam6["Camera Scene 6 (Mall Dataset)"]
    end
    Cam1 & Cam3 & Cam5 --> SplitTrain["Training Split (60%)
    - Feature Scaler Fitted HERE ONLY
    - Cross-Validation across Cameras"]
    Cam2 --> SplitVal["Validation Split (20%)
    - Hyperparameter Tuning
    - Threshold Optimization"]
    Cam4 & Cam6 --> SplitTest["Held-Out Test Split (20%)
    - UNSEEN CAMERAS & UNSEEN LIGHTING
    - Final Benchmark Reporting"]
```

### Mandatory Partitioning Rules
1. **Camera-Level / Scene-Level Independence**: Frames or sequences from the same physical camera or scene **shall never appear in both training and evaluation splits**.
2. **Adjacent-Frame Leakage Prevention**: No sliding window in the validation or test split may overlap in time with or be adjacent to any training sequence. A temporal buffer gap of $\ge 30\text{ seconds}$ must separate training and test sequences recorded from the same session.
3. **Strict Scaler Discipline**: Normalization parameters (mean $\mu$, variance $\sigma^2$, min/max) are fitted **strictly on the training split**. Validation and test features are transformed using frozen training statistics.
4. **Deterministic Seed Anchoring**: All partitioning, data shuffling, and model initialization shall use standardized fixed seeds (`seed = 42, 1337, 2026`).

---

## 5. Statistical Rigor & Hypothesis Testing

### 5.1 Limitations of McNemar's Test in Video Analysis
While McNemar's test is commonly used to compare paired classifiers:
1. **Violation of Independence**: McNemar's test assumes independent, identically distributed ($i.i.d.$) observation pairs. In continuous video, adjacent frames exhibit strong temporal autocorrelation. Applying McNemar's test directly to adjacent frames yields artificially deflated p-values, producing **false claims of statistical significance**.
2. **Binary Aggregation**: McNemar's test operates on a $2 \times 2$ contingency table of correct/incorrect classifications, losing multi-class confusion structure.
3. **M3 Methodological Requirement**:
   - To mitigate temporal autocorrelation, McNemar's test must be computed on **temporally subsampled keyframes** (e.g. spaced $\ge 5\text{ seconds}$ apart).
   - In addition to McNemar's test, models must be evaluated using **Block Bootstrapping** (sampling continuous blocks of frames) to compute $95\%$ confidence intervals:
     $$\text{CI}_{95\%} = [\hat{\theta}_{0.025}, \hat{\theta}_{0.975}]$$
   - Results must be reported **per camera and per scene**, not solely as an aggregate mean.

---

## 6. Candidate Evaluation Targets

All metrics listed below represent **candidate engineering targets to be experimentally validated**, not guaranteed baseline achievements:

### 6.1 Classification Accuracy & Recall Targets
- **Macro-Averaged F1**: Target $\text{Macro F1} \ge 0.85$ across unseen test cameras.
- **Severe Condition Recall (Safety Priority)**:
  $$\text{Recall}_{\text{severe}} = \frac{TP_{\text{severe}}}{TP_{\text{severe}} + FN_{\text{severe}}}$$
  Candidate target: $\text{Recall}_{\text{severe}} \ge 90.0\%$ on verified flow breakdown scenes.
- **Precision-Recall AUC (PR-AUC)**: Evaluated per class to account for class imbalance.

### 6.2 Temporal Stability & Flicker Rate Target
- **Intra-Sequence Transition Rate ($R_{\text{flicker}}$)**:
  $$R_{\text{flicker}} = \frac{1}{|\mathcal{S}|} \sum_{s \in \mathcal{S}} \frac{\sum_{t=1}^{T_s - 1} \mathbb{I}(\hat{y}_{s, t} \ne \hat{y}_{s, t+1})}{T_s - 1}$$
  Candidate target: $R_{\text{flicker}} \le 3.0\%$ within contiguous video sequences.

### 6.3 Probability Calibration Target
- **Expected Calibration Error (ECE)**:
  $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
  Candidate target: $\text{ECE} \le 0.05$ evaluated after **Temperature Scaling**.

### 6.4 Operational Latency Targets
- **CPU Target (Intel i7 / AMD Ryzen 8-core)**: Inference latency $\le 15.0\text{ ms}$ per 10-frame window.
- **Edge Target (NVIDIA Jetson Orin Nano)**: Inference latency $\le 30.0\text{ ms}$.
