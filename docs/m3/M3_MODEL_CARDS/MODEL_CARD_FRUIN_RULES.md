# Model Card: Fruin Level of Service (LOS) Rule Baseline

**Model Identifier:** `crowddna-fruin-los-v1`  
**Model Tier:** Tier 1 (Interpretable Physics Rule Baseline)  
**Implementation:** [`crowdflow_dna/model/baseline_rules.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/model/baseline_rules.py)  
**Date:** November 2026  
**License:** Apache 2.0  

---

## 1. Model Details
- **Architecture:** Deterministic piecewise threshold model grounded in John Fruin's *Pedestrian Planning and Design* (1971) Levels of Service (LOS A–F).
- **Inputs:** 12-dimensional macroscopic feature vector $\mathbf{x}$ or direct physical parameters ($\rho$ density in ped/m$^2$, $v$ mean speed in m/s, $\Phi$ polarization order parameter).
- **Outputs:** Discrete regime index $\hat{y} \in \{0, 1, 2\}$, semantic label (`Safe`, `Congesting`, `Severe Gridlock`), pseudo-probabilities $\mathbf{p} \in \Delta^2$, operational status (`PredictionStatus`), and human-readable trigger justifications (`reasons`).
- **Temporal Filtering:** 3-frame rolling majority-vote hysteresis buffer.

---

## 2. Intended Use
- **Primary Use Case:** Operational safety baseline, zero-training fallback classifier, and real-time auditable monitor for calibrated CCTV camera feeds.
- **Out-of-Scope Use Cases:**
  - Automated emergency dispatch without human-in-the-loop verification.
  - Life-critical crowd crush prediction without direct physical ground plane calibration.
  - Tracking individual pedestrian anomalies or micro-behavioral infractions.

---

## 3. Factors & Operating Envelopes
- **Calibration Dependency:** Strict dependency on physical metric calibration ($H \in \mathbb{R}^{3 \times 3}$). When uncalibrated, model automatically switches to proxy count thresholds ($N \ge 30 \implies \text{Gridlock}$; $10 \le N < 30 \implies \text{Congesting}$) and marks `status = CALIBRATION_REQUIRED`.
- **Pedestrian Count Sensitivity:** At very low counts ($N \le 0.05$), the model deterministically outputs `Safe` ($p_0 = 1.0$) with zero density/speed values to prevent division-by-zero or spurious alerts.
- **Lighting and Weather:** Operates strictly on extracted features; invariant to illumination changes provided upstream detector and tracker function adequately.

---

## 4. Metrics & Performance
- **Training Paradigm:** Zero-training (heuristic analytical formulation; 0 trainable parameters).
- **Inference Latency:** $\approx 0.02\text{ ms}$ on standard x86-64 CPU.
- **Synthetic Test Evaluation:**
  - Synthetic Macro F1: 0.482
  - Safe Recall (Class 0): 98.2%
  - Congesting Recall (Class 1): 45.5%
  - Severe Gridlock Recall (Class 2): Undefined / N/A (0/0 support; test set has 0 positive instances)
  - Memory Footprint: 0 bytes (code execution only).

---

## 5. Evaluation Data
- **Synthetic Simulation Dataset:** Evaluated against `data/splits/m2_test_split.npz` (132 windows derived from PySocialForce simulations).
- **Real-World Empirical Validation:** Pending Stage Gate M3.1 human-annotated pilot dataset.

---

## 6. Training Data
- **Not Applicable:** Model parameters are derived analytically from empirical pedestrian transportation literature (Fruin, 1971; Weidmann, 1993; Helbing et al., 2007) rather than statistical regression.

---

## 7. Ethical Considerations & Limitations
- **Threshold Sharpness:** Hard boundaries (e.g., $\rho = 0.70\text{ ped/m}^2$) can cause label switching near transition points; mitigated by the 3-frame temporal hysteresis filter.
- **False Alarms:** Stationary crowds (e.g., people waiting at a transit platform or bus stop) exhibit low speed ($v < 0.35\text{ m/s}$) which may trigger `Severe Gridlock` if local density exceeds $0.70\text{ ped/m}^2$.
- **Camera Occlusions:** Severe perspective occlusions in dense crowds cause under-counting by upstream detectors, leading to density under-estimation and potential under-reporting of risk.

---

## 8. Caveats & Recommendations
- Always verify ground plane calibration before trusting physical metric density values.
- Never use this baseline as a sole indicator for crowd crush interventions.
