# Milestone M3 — Independent Scientific Evaluation Protocol

**Document Version**: 1.0.0  
**Milestone**: Milestone M3 — Scientific Validation Standards  
**Date**: November 15, 2026  
**Auditor**: Principal AI/ML Systems Architect & Research Scientist  
**Governing Subsystem**: `crowdflow_dna/evaluation/`  

---

## 1. Executive Summary & Evaluation Philosophy

A machine learning model achieving high accuracy on a contaminated or circularly labeled test set provides zero evidence of real-world generalization. 

In pedestrian surveillance video, standard random shuffling of frames across train and test partitions causes catastrophic temporal data leakage: sliding windows from frame $t$ and frame $t+1$ share $90\%$ identical pedestrian positions. An overfitted model simply memorizes the static camera background and specific pedestrian shirts, yielding artificially deflated test loss.

This protocol establishes the rigorous, leak-free evaluation methodology for CrowdDNA:
1. **Camera-Disjoint Partitions**: Models are evaluated on unseen camera viewpoints and physical venues.
2. **Temporal Buffer Isolation**: A minimum gap of $\ge 30.0\text{ seconds}$ is enforced between training and validation recordings from the same venue.
3. **Scaler Preprocessing Isolation**: Normalization statistics are fitted strictly on the training partition.
4. **Lockstep Moving Block Bootstrap**: Empirical confidence intervals preserve temporal autocorrelation structure without probability-index desynchronization.
5. **Keyframe-Subsampled Hypothesis Testing**: Subsampled McNemar tests eliminate sample-size inflation.

---

## 2. Partitioning Standards & Leakage Invariants

```mermaid
flowchart TD
    VideoCorpus["Full Video & Sequence Corpus"]
    VideoCorpus --> Train["Training Partition (Cameras A, B, C)
    - 60% of total sequences
    - Scaler fitted strictly here"]
    VideoCorpus --> Val["Validation Partition (Camera D)
    - 20% of total sequences
    - Buffer gap >= 30.0s
    - Hyperparameter tuning & Temperature Scaling"]
    VideoCorpus --> Test["Final Test Partition (Cameras E, F)
    - 20% of total sequences
    - Genuinely untouched
    - Zero parameter tuning"]
```

### 2.1 The Three Leakage Invariants ([`leakage.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/leakage.py))
1. **Invariant 1: Camera Disjointness**:
   $$\mathcal{C}_{\text{train}} \cap \mathcal{C}_{\text{val}} = \emptyset, \quad \mathcal{C}_{\text{train}} \cap \mathcal{C}_{\text{test}} = \emptyset, \quad \mathcal{C}_{\text{val}} \cap \mathcal{C}_{\text{test}} = \emptyset$$
   Evaluating cross-camera generalization requires testing on cameras never seen during gradient updates.
2. **Invariant 2: Temporal Buffer Isolation**:
   For any two sequences $S_i, S_j$ originating from the same physical camera or visual concourse:
   $$\min |t_i - t_j| \ge 30.0\text{ seconds}$$
3. **Invariant 3: Scaler Preprocessing Isolation**:
   $$\mu_{\text{scaler}} = \mathbb{E}[X_{\text{train}}], \quad \sigma_{\text{scaler}} = \text{Std}[X_{\text{train}}]$$
   Validation and test features are normalized using frozen $(\mu_{\text{train}}, \sigma_{\text{train}})$. Fitting scalers across concatenated datasets raises `ScalerLeakageError`.

---

## 3. Core Metrics Suite & Formulation

### 3.1 Primary Classification Metrics
1. **Macro-Averaged F1 Score**:
   $$\text{Macro F1} = \frac{1}{K}\sum_{k=1}^K \frac{2 \cdot \text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$
   Balances performance across class frequencies; prevents majority-class dominance.
2. **Balanced Accuracy**:
   $$\text{Balanced Acc} = \frac{1}{K}\sum_{k=1}^K \frac{\text{TP}_k}{\text{TP}_k + \text{FN}_k}$$
3. **Per-Class Precision, Recall & Support**:
   For each class $k \in \{0, 1, 2\}$, report true positive count, false alarms, and support $N_k$.
   > [!IMPORTANT]
   > **Undefined Recall Rule**: If a test partition contains zero examples of a class ($N_k = 0$), its recall is mathematically **undefined**, NOT $0.00\%$ or $100\%$. The report must state $N_k = 0$ support and compute Macro F1 over defined classes only.

### 3.2 Probability Reliability & Uncertainty Metrics
1. **Expected Calibration Error (ECE)**:
   $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$
   Measures whether a predicted probability of $0.80$ corresponds to an empirical accuracy of $80\%$.
2. **Maximum Calibration Error (MCE)**: Peak calibration deviation across all non-empty bins.
3. **Brier Score**: Multi-class quadratic probability forecast score: $\text{BS} = \frac{1}{N}\sum_{i=1}^N \sum_{k=1}^K (p_{ik} - y_{ik})^2$.

---

## 4. Statistical Testing Methodology

### 4.1 Moving Block Bootstrapping with Lockstep Resampling
In continuous surveillance video, individual frames are temporally correlated. Independent identically distributed (i.i.d.) bootstrapping severely underestimates metric variance. CrowdDNA employs the **Moving Block Bootstrap** ([`statistical_tests.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/statistical_tests.py#L195-L335)):
1. Partitions evaluation sequences into contiguous temporal blocks of length $L$.
2. Resamples blocks with replacement to assemble empirical bootstrap datasets.
3. Slices true targets, model predictions, and predicted probabilities in **exact lockstep**:
   $$b_{\text{true}} = y_{\text{true}}[\text{idxs}], \quad b_{\text{pred}} = y_{\text{pred}}[\text{idxs}], \quad b_{\text{prob}} = y_{\text{prob}}[\text{idxs}]$$
4. Computes empirical $95\%$ confidence intervals via percentile bootstrap: $[\theta_{2.5\%}, \theta_{97.5\%}]$.

> [!NOTE]
> **Autocorrelation Decay Length**:
> Physical crowd congestion exhibits temporal autocorrelation persistence of $15\text{--}60\text{ seconds}$ ($450\text{--}1,800\text{ frames}$ at $30\text{ fps}$). When block size $L$ is configured short ($L = 10\text{ frames} = 0.33\text{ s}$), confidence intervals reflect local short-term persistence. For full CCTV stream validation, block length should span the empirical autocorrelation decay time ($L \ge 100\text{ frames}$).

### 4.2 Subsampled McNemar Hypothesis Testing
To compare two candidate architectures (e.g. Model A vs. Model B) without inflating degrees of freedom:
1. Subsamples video keyframes with stride $S = 15\text{ frames}$ ($0.5\text{--}1.5\text{ s}$) to eliminate adjacent frame dependence.
2. Constructs $2\times 2$ discordant contingency table ($b$: Model A correct, B wrong; $c$: Model B correct, A wrong).
3. If $b + c < 25$, applies exact two-sided binomial test.
4. If $b + c \ge 25$, applies Edwards' continuity-corrected chi-square test:
   $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}, \quad \text{dof} = 1$$

---

## 5. Result Reporting Lineage & Provenance Mandate

Every published benchmark report must supply full execution provenance:
- `dataset_name`: Name and version of evaluated corpus.
- `split_manifest`: Hash of `EvaluationSplitManifest` defining camera assignments.
- `total_sequences`: Number of independent continuous video sequences.
- `total_cameras`: Number of independent camera sensors.
- `total_windows`: Total evaluated sliding windows.
- `class_support`: Detailed support tuple $(N_0, N_1, N_2)$.
- `model_version`: Git commit SHA and serialized model artifact path.
- `feature_contract_version`: Exact version of 12D feature extractor.
- `random_seed`: Seed used for pseudo-random operations (e.g. `seed = 42`).
- `timestamp_utc`: Execution timestamp.
