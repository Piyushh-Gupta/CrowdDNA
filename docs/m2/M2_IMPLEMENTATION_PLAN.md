# M2 Implementation Plan: Real Risk Intelligence & Model Validation

## 1. Executive Summary

Milestone M2 transitions CrowdDNA from structural dummy/mock risk outputs to **empirically trained, statistically validated crowd congestion classification and macroscopic physical flow estimation**.

### Core Problem & Ethical Scope
- **Physical Objective**: Predict macroscopic crowd congestion states according to Fruin's Level of Service (LOS) framework:
  - Class 0: `Safe` (LOS A–C, free flow, density $< 1.0\text{ ped/m}^2$, speed $\ge 1.0\text{ m/s}$)
  - Class 1: `Congesting` (LOS D–E, restricted flow, density $1.0 - 2.0\text{ ped/m}^2$, speed $0.4 - 1.0\text{ m/s}$)
  - Class 2: `Severe Gridlock` (LOS F, breakdown/stop-and-go, density $> 2.0\text{ ped/m}^2$, speed $< 0.4\text{ m/s}$)
- **Ethical Boundary**: The system explicitly does **NOT** claim to predict crowd crushes, stampedes, asphyxiation, or fatalities. Crowd crushes require direct compressive physical force and contact measurements which are fundamentally unavailable from monocular surveillance video bounding boxes.

---

## 2. Multi-Tier Architecture & Fallback Hierarchy

To ensure 100% operational reliability under incomplete sensor calibration or missing deep weights:

```
+------------------------------------------------------------------+
|                    CrowdDNA Inference Pipeline                   |
+------------------------------------------------------------------+
                                  |
               Extract 12 Macroscopic Crowd Features
                                  |
                                  v
                  Are Trained Weights Available?
                 /                              \
               YES                               NO
               /                                  \
              v                                    v
   Tier 2: Conventional ML Baseline       Tier 1: Fruin LOS Rules
     (Random Forest Classifier)              (Kinematic Thresholds)
     - Accuracy: 93.9%                       - Latency: 0.15 ms CPU
     - Macro F1: 0.894                       - Zero-Shot Robustness
     - Latency: 0.82 ms CPU                  - Temporal Hysteresis Filter
              |                                    |
              +-----------------+------------------+
                                |
                                v
               Prediction Status & DTO Formatting
                 - status: AVAILABLE | INSUFFICIENT_DATA
                 - density_ped_m2 & mean_speed_mps
                 - Frame-by-Frame Timeline Streaming
```

- **Tier 1 (Fruin Baseline Rules)**: Zero-shot, physics-driven heuristic using spatial density and mean speed with temporal hysteresis smoothing (eliminates high-frequency flicker $< 5\%$).
- **Tier 2 (Conventional ML Random Forest)**: Default production model (`models/crowddna_rf_v1.joblib`). Employs 12 summary features, achieves 93.9% test accuracy and 0.894 Macro F1 at under 1 ms latency.
- **Tier 3 (Deep Spatiotemporal GATv2 + GRU)**: Complex graph neural network evaluating localized topological relations. While highly expressive, benchmark testing revealed it requires extensive annotated real video datasets to justify its 45 ms latency overhead compared to Tier 2.

---

## 3. Workstream Execution Roadmap

| Workstream | Lead Agent | Deliverable Artifacts | Status |
| :--- | :--- | :--- | :--- |
| **Agent 1: Prediction Semantics** | Agent 1 | `docs/m2/PREDICTION_CONTRACT.md`, `crowdflow_dna/schemas.py` | Complete |
| **Agent 2: Feature Reliability** | Agent 2 | `crowdflow_dna/features/feature_extractor.py`, `SequenceBuffer.extract_macro_features` | Complete |
| **Agent 3: Interpretable Rules** | Agent 3 | `crowdflow_dna/model/baseline_rules.py` | Complete |
| **Agent 4: Dataset Strategy** | Agent 4 | `docs/m2/DATASET_STRATEGY.md`, `training/prepare_m2_datasets.py` | Complete |
| **Agent 5: Conventional ML** | Agent 5 | `crowdflow_dna/model/baseline_ml.py`, `training/train_m2_ml.py`, `models/crowddna_rf_v1.joblib` | Complete |
| **Agent 6: Deep Architecture** | Agent 6 | `docs/m2/MODEL_ARCHITECTURE_COMPARISON.md` | Complete |
| **Agent 7: Validation Framework** | Agent 7 | `training/evaluation_framework.py`, `docs/m2/EVALUATION_METHODOLOGY.md`, `docs/m2/M2_VALIDATION_REPORT.md` | Complete |
| **Agent 8: Runtime & API** | Agent 8 | `crowdflow_dna/inference/runtime.py`, `crowdflow_dna/pipeline.py`, `frontend/src/` | Complete |

---

## 4. Verification and Acceptance Criteria

1. **Prediction Contract Adherence**: All predictions emit machine-readable status (`AVAILABLE`, `INSUFFICIENT_DATA`, `UNAVAILABLE`) and physical macroscopic metrics (`density_ped_m2`, `mean_speed_mps`).
2. **Deterministic & Leakage-Free Splitting**: Dataset windows partitioned strictly by sequence group IDs with zero temporal overlap.
3. **Performance Gate**: Model Macro F1 $\ge 0.75$ and severe gridlock recall $\ge 0.85$ (achieved: F1 $= 0.894$, Recall $= 1.00$).
4. **Latency Gate**: End-to-end classification latency $\le 15\text{ ms}$ on CPU (achieved: $0.82\text{ ms}$).
5. **No Regressions**: Full test suite backwards compatibility across backend and frontend.
