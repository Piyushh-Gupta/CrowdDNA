# Milestone M3 — Scientific Evaluation Methodology

## 1. Executive Summary & Scientific Philosophy

Milestone M3 establishes the rigorous scientific evaluation framework for macroscopic crowd risk intelligence. Academic crowd analysis literature is rife with methodological pitfalls: models trained on frames from a video stream are routinely tested on adjacent frames from the same camera, producing artificially inflated benchmark accuracy that collapses when deployed to unseen municipal CCTV feeds.

The core principle of Milestone M3 is **Empirical Parsimony**:
> A more complex deep learning model shall be selected for production deployment **if and only if** it demonstrates statistically verifiable superior performance over simpler baselines on held-out, cross-camera real-world validation splits, while meeting strict CPU/edge latency budgets.
>
> Furthermore, **synthetic benchmark performance demonstrates algorithm implementation and heuristic distillation, NOT real-world reliability**. Real-world generalization can only be established through empirical evaluation on real video datasets.

---

## 2. Separation of Independent Prediction Objectives

Macroscopic crowd analytics comprises distinct mathematical tasks that must never be conflated into a single ambiguous score:

```mermaid
flowchart LR
    Task1["1. Pedestrian Counting
    Target: Count N (Head centroids)
    Metrics: MAE, RMSE"]
    Task2["2. Density Estimation
    Target: Continuous rho(x, y) (ped/m^2)
    Metrics: Mean Relative Error, Peak Density Error"]
    Task3["3. Flow Velocity Analysis
    Target: Velocity Vector Field v (m/s)
    Metrics: Velocity RMSE, Order Parameter Phi"]
    Task4["4. Congestion Detection
    Target: Active State (LOS A-F, 3-class)
    Metrics: Macro F1, Severe Gridlock Recall"]
    Task5["5. Congestion Forecasting
    Target: Lead-time State at t + Delta_t
    Metrics: Lead-time Macro F1, Early Warning Horizon"]
    Task6["6. Dangerous Event Alert
    Target: Localized Turbulence / Stampede
    Metrics: Specificity >= 99.9%, Alarm Latency"]
```

1. **Pedestrian Counting**: Point-object regression estimating total count $N \in \mathbb{N}$.
2. **Density Estimation**: Spatial regression estimating continuous physical density $\rho(x, y) \in \mathbb{R}^+$ in pedestrians per square meter ($\text{ped/m}^2$).
3. **Flow Velocity Analysis**: Vector field estimation measuring speed $\|\mathbf{v}\| \in \mathbb{R}^+$ ($\text{m/s}$) and macroscopic order parameter $\Phi \in [0, 1]$.
4. **Congestion Detection (Current State)**: Supervised 3-class classification predicting current regime for active sliding window ($W=10$ frames): `Safe` (0), `Congesting` (1), `Severe Gridlock` (2).
5. **Congestion Forecasting (Lead-Time Prediction)**: Time-series forecasting predicting crowd regime at future horizon $t + \Delta t$ ($\Delta t \in \{5\text{ s}, 10\text{ s}, 30\text{ s}\}$).
6. **Dangerous Event Detection**: High-specificity binary classification identifying crush risks, wave turbulence, or structural panic.

---

## 3. Leak-Free Cross-Camera Partitioning Strategy

Data leakage is the primary cause of inflated machine learning benchmarks. Milestone M3 enforces three non-negotiable architectural invariants verified by automated tooling (`LeakageDetector` in `crowdflow_dna/evaluation/leakage.py`):

```mermaid
flowchart TD
    subgraph Raw_Video_Corpus["Raw Video Dataset Corpus"]
        Cam1["Camera Scene 1 (PETS View 001)"]
        Cam2["Camera Scene 2 (PETS View 002)"]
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
    - Final Scientific Reporting"]
```

### 3.1 Camera-Level and Scene-Level Disjointness
- All video frames or sequences originating from a specific physical camera sensor, perspective, or concourse scene **must reside exclusively in one partition** (`train`, `val`, or `test`).
- Testing on the same camera angle used during training (even on different days or hours) is strictly prohibited when reporting generalizable real-world metrics.

### 3.2 Temporal Buffer Isolation ($\ge 30$ Seconds)
- When multiple contiguous sequences from the same recording session or physical facility are partitioned, a temporal gap of at least **30.0 continuous seconds** must separate training sequences from evaluation sequences.
- This prevents adjacent-frame leakage, where pedestrian track identities, visual lighting conditions, or local crowd momentum persist across split boundaries.

### 3.3 Scaler Preprocessing Isolation
- Normalization parameters (mean $\mu$, variance $\sigma^2$, min/max) must be fitted **strictly on the training split**.
- Transforming evaluation or test splits using statistics derived from the combined corpus (`X_train + X_eval`) constitutes data contamination and is flagged as a blocking failure by `check_scaler_isolation`.

### 3.4 Deterministic Seed Anchoring
- All dataset partitioning, random cross-validation fold generation, and model weight initialization use frozen seeds (`seed = 42, 1337, 2026`).

---

## 4. The Autocorrelation Problem in Continuous Video

Standard statistical tests (such as student's t-test, standard bootstrap, and naive McNemar's test) assume that observation pairs $(y_i, \hat{y}_i)$ are **independent and identically distributed ($i.i.d.$)**.

In surveillance video analysis at 30 frames per second, this assumption is catastrophically violated:
1. Frame $t$ and frame $t+1$ are separated by only $33.3\text{ ms}$. Pedestrian positions shift by only a few centimeters, velocity is virtually identical, and crowd density is identical.
2. If a model makes an inference error at frame $t$, it is almost guaranteed to make the identical error at frames $t+1, t+2, \dots, t+30$.
3. Naive frame-level sample counting inflates effective sample size by $30\times$ to $100\times$, yielding artificially deflated standard errors and astronomically small p-values ($p < 10^{-15}$), resulting in **spurious claims of statistical significance (Type I error)**.

Milestone M3 addresses the autocorrelation problem through two tailored statistical methods:
- **Moving Block Bootstrapping** for confidence interval estimation.
- **Temporally Subsampled McNemar's Testing** for paired classifier comparisons.

---

## 5. Block Bootstrapping Methodology

Traditional bootstrapping draws individual sample rows at random with replacement. In time-series and video data, this destroys the serial dependence structure and yields falsely narrow confidence intervals.

```mermaid
flowchart TD
    subgraph Original_Video_Sequence["Original Contiguous Video Sequence (Length N)"]
        F1["Block 1 [t_0 .. t_9]"]
        F2["Block 2 [t_1 .. t_10]"]
        F3["Block 3 [t_2 .. t_11]"]
        Fk["Block k [t_k .. t_k+9]"]
    end
    Original_Video_Sequence --> Resample["Moving Block Resampling
    Draw ceil(N / L) blocks with replacement"]
    Resample --> PseudoSeq["Synthetic Pseudo-Sequence (Length N)
    Preserves Local Autocorrelation Horizon"]
    PseudoSeq --> ComputeMetric["Compute Metric:
    Macro F1, Severe Recall, ECE"]
    ComputeMetric --> RepeatB["Repeat B = 1000 Times"]
    RepeatB --> Percentiles["Empirical 95% Confidence Interval:
    CI = [theta_0.025, theta_0.975]"]
```

### 5.1 Formulation
Let $\mathcal{S} = \{ (y_t, \hat{y}_t) \}_{t=1}^N$ be a sequence of observations.
1. Define a block size $L$ (default $L = 10$ to $15$ frames), chosen to encompass the temporal autocorrelation horizon of typical crowd acceleration and sliding-window features.
2. Define candidate overlapping blocks $\mathcal{B}_j = \{ (y_t, \hat{y}_t) \}_{t=j}^{j+L-1}$ for $j = 1, \dots, N - L + 1$.
3. When multiple distinct sequences exist, blocks are constrained **strictly within individual sequence boundaries** to prevent synthetic boundary artifacts.
4. For each bootstrap iteration $b \in \{1, \dots, B\}$ (where $B \ge 500$):
   - Sample $K = \lceil N / L \rceil$ blocks uniformly with replacement.
   - Concatenate blocks and truncate to length $N$ to form bootstrap pseudo-sample $\mathcal{S}^{*b}$.
   - Evaluate target metric $\hat{\theta}^{*b} = m(\mathcal{S}^{*b})$.
5. The empirical 95% confidence interval is determined directly from the empirical percentiles:
   $$\text{CI}_{95\%} = \left[ \hat{\theta}^*_{(0.025)}, \hat{\theta}^*_{(0.975)} \right]$$
6. The standard error is estimated as the sample standard deviation of the bootstrap replicates:
   $$\widehat{\text{SE}}(\hat{\theta}) = \sqrt{\frac{1}{B-1} \sum_{b=1}^B (\hat{\theta}^{*b} - \bar{\theta}^*)^2}$$

---

## 6. Subsampled McNemar's Hypothesis Testing

McNemar's test is the standard non-parametric test for comparing paired categorical classifiers. Given Model A and Model B evaluated on identical targets, it forms a $2 \times 2$ contingency table of classification correctness:

| | Model B Correct | Model B Incorrect |
|---|:---:|:---:|
| **Model A Correct** | $a$ (Both correct) | $b$ (A correct, B wrong) |
| **Model A Incorrect** | $c$ (A wrong, B correct) | $d$ (Both wrong) |

The null hypothesis $H_0$ states that both models have equal marginal error rates ($P(b) = P(c)$).

### 6.1 Limitations in Continuous Video
In dense continuous video, adjacent frames are highly correlated. If $N = 10,000$ consecutive frames are fed into McNemar's test, discordant pairs $b$ and $c$ will be scaled up by the persistence duration of each error event. The resulting $\chi^2$ statistic will be inflated by orders of magnitude, causing standard hypothesis rejection when models have no meaningful operational difference.

### 6.2 Keyframe Subsampling Protocol
To re-establish observation independence:
1. Observations are temporally subsampled by stride $S \ge 15$ frames (corresponding to $\Delta t \ge 0.5\text{s}$ to $5.0\text{s}$ depending on sequence framerate).
2. The effective sample size becomes $N_{\text{sub}} \approx \lfloor N / S \rfloor$.
3. If discordant pairs $b + c < 25$, the **exact two-sided binomial test** is computed:
   $$p = 2 \sum_{k=0}^{\min(b, c)} \binom{b + c}{k} 0.5^{b + c}$$
4. If discordant pairs $b + c \ge 25$, the **Edwards' continuity-corrected chi-square statistic** is evaluated:
   $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}, \quad \text{df} = 1$$
   $$p = P(\chi^2_1 \ge \chi^2)$$
5. **Phase Shift Sensitivity (Multi-Offset Testing)**:
   To ensure the conclusion does not depend on the arbitrary starting offset $o \in \{0, \dots, S-1\}$, `SubsampledMcNemarTest.multi_offset_test` evaluates tests across multiple initial frame offsets and reports the median p-value and robust significance verdict.

---

## 7. Expected Calibration Error (ECE) & Risk Calibration

In life-safety crowd monitoring, raw classifier output confidence must accurately reflect true predictive probability. A model predicting an 80% likelihood of severe congestion must be correct 80% of the time.

### 7.1 Mathematical Formulation
Predictions are grouped into $M$ confidence bins $B_1, \dots, B_M$ partitioning the interval $[0, 1]$ (default $M = 10$, width $0.1$):

$$\text{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \mathbb{I}(\hat{y}_i = y_i)$$

$$\text{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{p}_i$$

$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

$$\text{MCE} = \max_{m: |B_m| > 0} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

Candidate operational target: $\text{ECE} \le 0.05$ evaluated after temperature scaling.

### 7.2 Post-Hoc Temperature Scaling
For deep learning logits $\mathbf{z}_i \in \mathbb{R}^K$, calibrated probabilities are computed using a learned temperature scalar $T > 0$:
$$\hat{q}_{i, k} = \frac{\exp(z_{i, k} / T)}{\sum_{j=1}^K \exp(z_{i, j} / T)}$$
$T$ is optimized on the validation split by minimizing cross-entropy loss, preserving classification accuracy while mitigating overconfidence.

---

## 8. Reporting Standards: Disaggregated Per-Camera Results

Aggregate mean metrics over mixed datasets frequently conceal catastrophic single-camera failures. Milestone M3 mandates:
1. **Per-Camera Performance Reporting**: Every benchmark report must publish Macro F1, Recall per class, and ECE for each camera viewpoint independently.
2. **Separated Synthetic vs. Real Results**: Heuristic distillation metrics on synthetic datasets and empirical video benchmarks on real CCTV must be published in strictly separate tables.
3. **Reproducibility Manifest**: Every validation run must emit an `EvaluationSplitManifest` with exact camera assignments, sequence hashes, and random seeds.
