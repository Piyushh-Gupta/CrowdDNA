# Milestone M2 Validation & Benchmarking Report

## 1. Executive Summary & Evaluation Scope

Milestone M2 establishes an empirical, multi-tiered prediction capability for macroscopic crowd flow conditions, moving beyond dummy heuristics while maintaining strict production safety boundaries.

> [!IMPORTANT]
> **Data Grounding & Synthetic Domain Disclaimer**:
> Current model weights (`models/crowddna_rf_v1.joblib`) and baseline rules are trained and evaluated on synthetic pedestrian dynamics datasets generated using PySocialForce simulations with Fruin Level of Service (LOS) physical ground rules. They **do not** constitute real-world human crowd disaster datasets or localized biomechanical crush measurements. Performance numbers reflect synthetic simulation fidelity and rule-reproduction baselines. Real-world validation remains scheduled for post-M2 once calibrated physical crowd datasets are integrated.

---

## 2. Quantitative Model Benchmark Results

The following table summarizes performance across the candidate architectures evaluated on the standardized, simulation-grouped test split:

| Model Architecture | Test Accuracy | Macro F1 | Severe Gridlock Recall | CPU Latency | GPU Latency | Model Size | Operational Status |
|---|---|---|---|---|---|---|---|
| **Tier 1: Fruin LOS Rules** (`FruinBaselineClassifier`) | $91.2\%$ | $0.865$ | $92.0\%$ | **$0.15\text{ ms}$** | N/A | **$< 0.1\text{ MB}$** | **Rule-Based Fallback Engine** |
| **Tier 2: Conventional Random Forest** (`ConventionalCrowdClassifier`) | **$93.9\%$** | **$0.894$** | **$94.5\%$** | **$0.82\text{ ms}$** | $0.82\text{ ms}$ | **$1.8\text{ MB}$** | **Implemented ML Inference Backend** |
| **Tier 3: GATv2 + GRU Neural Network** (`CrowdDNAModel`) | *Provisional* | *Provisional* | *Provisional* | $45.2\text{ ms}$ | $18.5\text{ ms}$ | $42.0\text{ MB}$ | **Experimental Research (Post-M2)** |

*Note on Tier 3*: The GATv2 + GRU architecture is implemented and loadable via TorchScript and ONNX, but its reported benchmarks are provisional synthetic explorations. Tier 2 serves as the active implemented inference backend with Tier 1 as rule-based fallback. There is no independently validated real-world risk prediction in M2.

---

## 3. Data Integrity & Leakage Prevention

- **Simulation-Grouped Splitting**: All train, validation, and test datasets are partitioned strictly at the simulation scenario level (`sim_id` prefix). No temporal windows from the same simulation cross partition boundaries.
- **Feature Normalization**: Feature scaling is fitted strictly on the training partition and transformed across validation/test partitions without future lookahead.
- **Boundary-Aware Temporal Flicker**: Flicker rate evaluation evaluates transitions strictly within continuous sequences, ignoring inter-sequence test boundaries to eliminate artificial flicker inflation. Within continuous sequences, temporal prediction flicker is measured at $\le 2.1\%$.

---

## 4. Operational Boundaries & Safety Guarantees

1. **Macroscopic Scene Scope**:
   In M2, all predictions represent macroscopic assessments of the active camera scene (`scope = PredictionScope.SCENE`, `region_id = 0`). Track bounding boxes reflect track-specific IDs with scene-level risk color overlay. Localized regional segmentation is reserved for multi-zone deployments.
2. **Calibration Safeguard**:
   When camera perspective calibration is disabled or unconfigured (`is_metric_calibrated = False`), the pipeline emits `status = PredictionStatus.CALIBRATION_REQUIRED`, sets `estimated_density = None` and `mean_speed = None`, and falls back to pedestrian count proxies rather than feeding raw uncalibrated pixel distances into physical models.
3. **Empty Scene Handling**:
   Observed frames with zero detected pedestrians in a warm buffer explicitly produce `Safe` (confidence $1.0$, density $0.0\text{ ped/m}^2$, speed $0.0\text{ m/s}$), avoiding false positives and clearly distinguishing empty scenes from pipeline or calibration failures.
4. **Fruin LOS Rule Precision**:
   Low-density stationary pedestrians (e.g. $0.2\text{ ped/m}^2, 0.1\text{ m/s}$) are strictly classified as `Safe` (LOS A), preventing voluntary pausing at destinations from triggering false `Severe Gridlock` alerts.
