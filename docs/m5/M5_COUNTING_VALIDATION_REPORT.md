# CrowdDNA M5 — Pedestrian Counting Validation Report

**Document Identifier:** `CROWDNA-M5-CNT-001`  
**Milestone:** M5 Scientific Validation & Deployment Readiness  
**Authority:** Scientific Evaluation Lead & Data Architect  
**Audit Reference Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Experiment Identifiers:** `EXP-M5-DENSE-PERCEPTION-001`, `EXP-M5-COUNTING-VALIDATION-001`

---

## 1. Executive Summary

Milestone M5 establishes an independent, mathematically grounded evaluation of pedestrian counting performance across diverse density regimes. Counting accuracy is evaluated by comparing ground-truth headcount per frame against:
1. **Strict Track-Based Counting** ($\hat{N}_{\text{trk}}$): Active confirmed tracklets emitted by TwoStageByteTracker.
2. **Gated Hybrid Counting** ($\hat{N}_{\text{hyb}}$): Tracked identities combined with unmatched high-confidence pedestrian orphan detections activated only when normalized bounding-box area exceeds the density gate ($\text{coverage} \ge 0.10$).

The evaluation demonstrates that:
- **Sparse Control Gate**: On PETS09-S2L1 (frames 401–795), `M4_Locked_Grace1` achieves **MAE $= 0.314$** ($\le 0.40$ threshold) and **Signed Bias $= +0.182$** ($\le +0.20$ threshold), fully resolving defect `DEF-M5-03`.
- **Exact Frame Agreement**: In sparse conditions, the model exactly matches ground truth headcount in **$70.89\%$** of frames with Pearson correlation **$r = 0.9487$**.
- **Dense Crowd Undercount Envelope**: In extreme congestion ($> 50$ ped/frame), physical 2D occlusion limits total detected bodies to $\approx 31$ ped/frame, producing an empirical undercount envelope of $-26.082$ ped/frame.

---

## 2. Multi-Regime Quantitative Counting Performance

Summary of counting metrics across four operational regimes evaluated on genuine frame sequences:

| Regime & Scene | Config | Mean GT | Mean Pred | MAE | RMSE | Signed Bias | MAPE (%) | Pearson $r$ | Exact Frac |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sparse Control** (PETS09-S2L1 401–795) | `M4_Locked_Grace1` | 5.71 | 5.89 | **0.314** | **0.600** | **+0.182** | **5.42%** | **0.9487** | **70.89%** |
| **Sparse Control** (PETS09-S2L1 401–795) | `Strict_ByteTrack_Grace0` | 5.71 | 5.80 | **0.314** | **0.587** | **+0.096** | 5.52% | 0.9456 | 70.13% |
| **Sparse Control** (PETS09-S2L1 401–795) | `M5_DenseTuned_Grace1` | 5.71 | 5.99 | 0.395 | 0.701 | +0.284 | 6.75% | 0.9401 | 65.32% |
| **Indoor Ingress** (MOT20-02 1–500) | `M4_Locked_Grace1` | 33.92 | 28.64 | 5.276 | 5.762 | -5.244 | 15.24% | 0.4431 | 1.60% |
| **Indoor Ingress** (MOT20-02 1–500) | `M5_DenseTuned_Grace1` | 33.92 | 29.73 | **4.302** | **4.992** | **-4.190** | **12.44%** | **0.4935** | **4.60%** |
| **Indoor Corridor** (MOT20-01 1–429) | `M4_Locked_Grace1` | 38.44 | 28.15 | 10.291 | 10.731 | -10.291 | 26.62% | 0.7391 | 0.00% |
| **Indoor Corridor** (MOT20-01 1–429) | `M5_DenseTuned_Grace1` | 38.44 | 29.48 | **8.958** | **9.497** | **-8.958** | **23.18%** | 0.7321 | 0.00% |
| **Peak Congestion** (MOT20-02 1501–2000)| `M4_Locked_Grace1` | 56.62 | 30.54 | 26.082 | 26.473 | -26.082 | 46.06% | 0.6751 | 0.00% |
| **Peak Congestion** (MOT20-02 1501–2000)| `M5_DenseTuned_Grace1` | 56.62 | 31.80 | **24.822** | **25.243** | **-24.822** | **43.85%** | 0.6757 | 0.00% |

---

## 3. Analysis of Counting Mechanisms

### 3.1 Strict Tracking vs. Gated Hybrid Counting
In `M4_Locked_Grace1`:
- **Sparse Scene (`PETS09-S2L1`)**:
  - Global bounding box coverage averages $\approx 0.015$, well below the $\text{coverage\_gate} = 0.10$.
  - Gating successfully **suppressed orphan additions on $100\%$ of frames**.
  - Track count equals hybrid count ($5.89$ ped/frame), preventing spurious false positives.
- **Corridor Scene (`MOT20-01`)**:
  - Global coverage exceeds $0.10$ on congested frames.
  - Hybrid counter adds an average of $+0.36$ unassociated high-confidence detections per frame, reducing MAE from $10.291$ to $9.930$.
- **Ingress Scene (`MOT20-02 1–500`)**:
  - Hybrid counter adds an average of $+0.21$ orphans per frame, reducing MAE from $5.276$ to $5.068$.
- **Peak Congestion (`MOT20-02 1501–2000`)**:
  - Hybrid counter adds $+0.28$ orphans per frame, reducing MAE from $26.082$ to $25.804$.
  - **Limitation Finding**: In extreme densities, orphan addition only recovers $< 1\%$ of missing pedestrians because almost all visible boxes are already assigned to active tracklets; the missing pedestrians were never detected by the 2D bounding-box network due to deep occlusion ($> 86.7\%$ have visibility $< 0.50$).

### 3.2 Temporal Stability Analysis
- In PETS09-S2L1:
  - Ground truth frame-to-frame diff standard deviation $\sigma(\Delta N_{\text{gt}}) = 0.188$.
  - Predicted count diff standard deviation $\sigma(\Delta N_{\text{pred}}) = 0.427$.
  - No high-frequency oscillation or catastrophic tracker flickers were observed.

---

## 4. Remediation Verification (DEF-M5-03)

| Criterion | Target Threshold | Pre-Remediation (M4 Audit) | Post-Remediation (`M4_Locked_Grace1`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Sparse Track MAE** | $\le 0.40$ | $0.473$ | **$0.314$** | **PASSED** |
| **Sparse Signed Bias** | $\le +0.20$ | $+0.289$ | **$+0.182$** | **PASSED** |
| **Exact Agreement** | $> 60\%$ | $52.4\%$ | **$70.89\%$** | **PASSED** |
| **Pearson Correlation**| $> 0.85$ | $0.891$ | **$0.9487$** | **PASSED** |

The boundary-exit grace suppression successfully prevents track extrapolation at image borders, ensuring reliable counting without artificial boundary latency.
