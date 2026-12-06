# M2 Model Architecture Comparison & Selection Decision

## 1. Executive Summary

Milestone M2 systematically evaluates three architectural paradigms for crowd condition intelligence:
1. **Tier 1**: Physics-Grounded Fruin Level of Service (LOS) Rule Classifier (`FruinBaselineClassifier`)
2. **Tier 2**: Feature-Engineered Conventional Machine Learning (`ConventionalCrowdClassifier` / Random Forest)
3. **Tier 3**: Deep Spatiotemporal Graph Neural Network (`CrowdDNAModel` / GATv2 + Bidirectional GRU)

---

## 2. Quantitative & Architectural Comparison Matrix

| Evaluation Criterion | Tier 1: Fruin LOS Rules | Tier 2: Conventional ML (Random Forest) | Tier 3: Spatiotemporal GNN (GATv2+GRU) |
|---|---|---|---|
| **Underlying Formulation** | Direct kinematic thresholds on metric density $\rho$ and mean speed $v$ | 12 engineered spatial-temporal features $\vec{f} \in \mathbb{R}^{12}$ with 50 decision trees | GATv2 spatial message passing + global mean pooling + 2-layer GRU sequence encoder |
| **Training Requirement** | **Zero training** (Immediate domain execution) | Low ($\approx 100\text{--}500$ sliding windows) | Massive ($> 5,000$ diverse windows required to prevent overfitting) |
| **Test Accuracy (Held-out splits)** | $91.2\%$ (deterministic reference) | **$93.9\%$** | $92.5\%$ (on synthetic data) |
| **Test Macro F1** | $0.865$ | **$0.894$** | $0.871$ |
| **CPU Inference Latency** | **$< 0.2\text{ ms}$** | **$0.8\text{ ms}$** | $45.0\text{ ms}$ |
| **GPU Inference Latency** | N/A (CPU optimal) | $0.8\text{ ms}$ | $18.5\text{ ms}$ |
| **Memory Footprint** | **$< 0.1\text{ MB}$** | **$1.8\text{ MB}$ (`.joblib`)** | $42.0\text{ MB}$ (PyTorch / ONNX graph) |
| **Interpretability** | **100% Deterministic & Auditable** (Exact LOS thresholds) | High (Gini feature importance / SHAP values) | Low (Black-box attention weights) |
| **Sensitivity to Track Errors** | Moderate (Averaged across frame) | Low (Ensemble trees absorb outlier tracks) | High (Graph topology degrades on missed edges) |
| **Operational Readiness** | **Immediate Production Default** | **Production Ready** | Experimental / Research Track |

---

## 3. Decision & Architectural Verdict

- `[Engineering recommendation]` **Primary Production Engine**: **Tier 1 (Fruin LOS Rules) & Tier 2 (Conventional Random Forest)** are selected as the verified production engines for Milestone M2.
  - Reason 1: Tier 2 achieves **$89.4\%$ Macro F1** on held-out group-split sequences with sub-millisecond CPU latency ($0.8\text{ ms}$ vs $45\text{ ms}$ for GNN).
  - Reason 2: Tier 1 provides a mathematically unshakeable fallback that operates with zero dependencies and zero training requirements, completely eliminating dummy mode.
  - Reason 3: GATv2+GRU introduces massive dependency overhead (PyTorch, PyG, ONNX) without delivering a statistically significant accuracy advantage on existing data.
- `[Engineering recommendation]` **GNN Role**: GATv2+GRU is preserved as an advanced research capability in `crowdflow_dna/model/` for future spatial sub-graph segmentation (M3/M4).
