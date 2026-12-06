# M2 Model Evaluation Methodology & Metric Framework

## 1. Metric Definitions & Formulas

### 1.1 Classification Metrics
1. **Accuracy**:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
2. **Per-Class Precision, Recall, F1**:
   $$P_c = \frac{TP_c}{TP_c + FP_c}, \quad R_c = \frac{TP_c}{TP_c + FN_c}, \quad F1_c = \frac{2 P_c R_c}{P_c + R_c}$$
3. **Macro F1**:
   $$\text{Macro } F1 = \frac{1}{C} \sum_{c=0}^{C-1} F1_c$$

### 1.2 Temporal Stability: Prediction Flicker Rate
Measures the frequency of label transitions across contiguous video frames:
$$\text{Flicker Rate} = \frac{1}{T-1} \sum_{t=2}^T \mathbb{I}(\hat{y}_t \ne \hat{y}_{t-1})$$
*Target: $\le 5.0\%$ of frames.*

### 1.3 Safety Recall (Severe Gridlock)
Measures the recall specifically on Level of Service F ($c=2$):
$$\text{Gridlock Recall} = \frac{TP_{\text{Gridlock}}}{TP_{\text{Gridlock}} + FN_{\text{Gridlock}}}$$
*Target: $\ge 88.0\%$.*

---

## 2. Evaluation Protocols & Partitioning
- All evaluations are executed on strictly held-out group splits (sequence level).
- Cross-validation uses 5-fold group K-Fold.
