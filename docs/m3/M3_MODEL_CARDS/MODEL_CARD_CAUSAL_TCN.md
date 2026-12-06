# Model Card: Causal Dilated Temporal Convolutional Network (Causal TCN)

**Model Identifier:** `crowddna-causal-tcn-v1`  
**Model Tier:** Tier 3 (Spatiotemporal Deep Learning)  
**Implementation:** [`crowdflow_dna/model/temporal_tcn.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/model/temporal_tcn.py)  
**Date:** November 2026  
**License:** Apache 2.0  

---

## 1. Model Details
- **Architecture:** 1D Causal Dilated Temporal Convolutional Network operating over sequential sliding windows of 12-dimensional macroscopic features.
- **Components:**
  - Dilated Causal Convolutional Blocks: Dilations $d \in \{1, 2, 4\}$, kernel size $K = 3$.
  - Causal Masking: Explicit left-sided padding $P = (K - 1) \cdot d$; zero future temporal leakage.
  - Residual Connections: $1 \times 1$ pointwise conv projections for dimension matching.
  - Regularization: BatchNorm1d, ReLU activations, Spatial Dropout ($p = 0.10$).
  - Aggregation Head: Global temporal average pooling followed by linear classification layer producing logits for classes $\{0, 1, 2\}$.
- **Parameter Count:** $\approx 31,400$ trainable parameters.
- **Framework:** PyTorch 2.x (CPU / CUDA compatible).

---

## 2. Intended Use
- **Primary Use Case:** Research baseline and prospective production candidate for modeling temporal transition dynamics (shockwave onset, compression rate, directional turbulence) over $W \ge 10$ sequential frames.
- **Out-of-Scope Use Cases:**
  - Deployments lacking PyTorch runtime.
  - Edge microcontrollers with $< 50\text{ MB}$ RAM budget.
  - Autonomous panic triggering without human verification.

---

## 3. Strict Mathematical Causality Guarantee
The network enforces strict causal conditioning:
$$y(t) = f(\mathbf{x}(t), \mathbf{x}(t-1), \dots, \mathbf{x}(t - R))$$
where the receptive field $R$ satisfies:
$$R = 1 + \sum_{l=1}^L 2 \cdot (K_l - 1) \cdot d_l = 1 + 2 \cdot (3 - 1) \cdot (1 + 2 + 4) = 29\text{ frames}$$
At 10 fps, this covers $2.9\text{ seconds}$ of historical crowd trajectory data with **zero receptive field extending into future timestamps** ($t' > t$).

---

## 4. Metrics & Performance (Synthetic Benchmark)
- **Synthetic Training Dataset:** `synthetic_m2_features.npz` (PySocialForce simulation).
- **Synthetic Test Evaluation (132 test windows):**
  - **Macro F1:** 0.512
  - **Overall Accuracy:** 84.1%
  - **Safe Recall (Class 0):** 95.5%
  - **Congesting Recall (Class 1):** 50.0%
  - **Severe Gridlock Recall (Class 2):** **Undefined / N/A** ($0 / 0$ support; the simulation test set contains zero Severe Gridlock samples).
  - **Inference Latency:** $3.10\text{ ms}$ on single-thread x86-64 CPU (meets the $< 5.0\text{ ms}$ budget).
  - **Model File Size:** $1.2\text{ MB}$ (PyTorch state dict).

---

## 5. Training Data & Heuristic Distillation Reality
- **Supervision Signal:** Trained on synthetic simulation features labeled by the analytical `AutoLabeler`.
- **Finding:** While the Causal TCN successfully learned temporal causal convolutions, its performance on synthetic data does not surpass Tier 2 HistGBDT because the underlying synthetic labels are static functions of instantaneous density and speed rather than true historical momentum.
- **Future Potential:** The true value of Causal TCN will emerge on real-world video sequences where temporal derivatives (abrupt decelerations, turbulence surges) precede visual gridlock.

---

## 6. Limitations & Ethical Considerations
- **Black-Box Activations:** Unlike Tier 1 Fruin rules or Tier 2 tree splits, TCN decisions cannot be audited via simple threshold inspectability.
- **PyTorch Overhead:** Introduces a dependency on the PyTorch runtime library in production inference environments.

---

## 7. Recommendations
- Retain as the primary deep learning architecture for Stage Gate M3.1 real-world video training.
- In M3 production, utilize Tier 2 HistGBDT as primary online classifier and Tier 1 Fruin rules as uncalibrated safeguard.
