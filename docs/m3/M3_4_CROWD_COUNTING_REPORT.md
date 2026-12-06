# CrowdDNA M3.4 — Crowd Counting Empirical Evaluation Report

**Document Status:** Authentically Evaluated Report (Remediated — Zero Synthetic Simulation)  
**Author:** Principal AI/ML Engineer, Computer Vision Architect & Crowd Analytics Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Evaluation Date:** 2026-11-15  
**Data Artifact:** `data/experiments/crowd_measurement_m3_4.json`  

---

## 1. Executive Summary & Forensic Audit Withdrawal

> [!CAUTION]
> **WITHDRAWAL OF PREVIOUSLY REPORTED METRICS:**  
> Previous revisions of this report presented counting accuracy metrics (e.g., PETS09 MAE = 0.259, MOT20 Peak $r = 0.9459$) generated via synthetic Gaussian noise perturbations (`np.random.normal`) scaled against aggregate detector ratios. Those synthetic metrics have been **formally withdrawn**.  
> The metrics reported below are **100% empirical**, derived from executing `Yolov8Detector`, `TwoStageByteTracker`, and `MeasurementEngine` frame-by-frame across authentic public benchmark images independently of ground truth.

### Key Empirical Findings:
1. **Low-Density Outdoor Surveillance (`PETS09-S2L1`, 795 frames):**  
   - **Track-Based Counting:** **MAE = 0.322 pedestrians/frame**, **RMSE = 0.616**, **Bias = +0.073**, **Pearson $r = 0.9205$**. (Mean Ground Truth: 5.85 vs. Mean Predicted: 5.92).
   - **Raw Detection Counting:** **MAE = 0.887 pedestrians/frame**, **RMSE = 1.297**, **Bias = +0.794**, **Pearson $r = 0.8404$**. (Mean Predicted: 6.64).
   - *Conclusion:* In low-density open scenes, tracking temporal persistence filters out transient false detections, reducing MAE by 63.7% compared to raw detections.
2. **Dense Public Ingress Corridor (`MOT20-02`, 500 frames):**  
   - **Raw Detection Counting:** **MAE = 3.162 pedestrians/frame**, **RMSE = 3.919**, **Bias = -2.610**, **Pearson $r = 0.5115$**. (Mean Ground Truth: 33.92 vs. Mean Predicted: 31.31).
   - **Track-Based Counting:** **MAE = 7.946 pedestrians/frame**, **RMSE = 8.617**, **Bias = -7.946**, **Pearson $r = 0.3045$**. (Mean Ground Truth: 33.92 vs. Mean Predicted: 25.97).
   - *Conclusion:* Under severe inter-pedestrian occlusion in dense crowds, raw object detection provides higher absolute volume fidelity (-2.61 undercount) than tracking (-7.95 undercount), because tracker trajectory continuity is disrupted by long occlusions.

---

## 2. Experimental Methodology and Metrics

### 2.1 Independent Perception Pipeline
Frame evaluation is executed without any reference to ground truth:
```
Video Frame → Yolov8Detector (imgsz=1280, conf=0.20) → Detections (x1, y1, x2, y2, conf, cls)
            → TwoStageByteTracker (high=0.40, low=0.10, buffer=30) → Active Tracks
            → MeasurementEngine.process_frame() → FrameCountMeasurement
```

Four distinct counts are maintained and evaluated separately:
- **Ground Truth Count ($N_{gt}$):** Valid, non-ignored pedestrian annotations in the benchmark ground truth.
- **Raw Detection Count ($N_{det}$):** Persons detected with confidence $\ge 0.20$.
- **Active Track Count ($N_{track}$):** Confirmed active trajectories in the current frame.
- **Unique Identities to Date ($N_{unique}$):** Cumulative unique tracks observed across the sequence.

### 2.2 Mathematical Metrics
- **Mean Absolute Error (MAE):** $\text{MAE} = \frac{1}{F}\sum_{t=1}^F |N_{pred, t} - N_{gt, t}|$
- **Root Mean Squared Error (RMSE):** $\text{RMSE} = \sqrt{\frac{1}{F}\sum_{t=1}^F (N_{pred, t} - N_{gt, t})^2}$
- **Count Bias:** $\text{Bias} = \frac{1}{F}\sum_{t=1}^F (N_{pred, t} - N_{gt, t})$
- **Mean Absolute Percentage Error (MAPE):** $\text{MAPE} = \frac{1}{|T_{>0}|}\sum_{t \in T_{>0}} \frac{|N_{pred, t} - N_{gt, t}|}{N_{gt, t}} \times 100\%$
- **Pearson Correlation ($r$):** Linear correlation between predicted count and ground truth count over time.

---

## 3. Empirical Benchmark Results

### 3.1 Authentic Sequence Evaluation Table

| Sequence | Evaluated Frames | Counting Method | Mean GT | Mean Pred | Bias | MAE | RMSE | MAPE (%) | Pearson $r$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PETS09-S2L1** | 795 | **Active Tracks** | 5.85 | 5.92 | **+0.073** | **0.322** | **0.616** | **5.41%** | **0.9205** |
| **PETS09-S2L1** | 795 | Raw Detections | 5.85 | 6.64 | +0.794 | 0.887 | 1.297 | 14.92% | 0.8404 |
| **MOT20-02 (Ingress)** | 500 | Raw Detections | 33.92 | 31.31 | -2.610 | 3.162 | 3.919 | 9.42% | 0.5115 |
| **MOT20-02 (Ingress)** | 500 | Active Tracks | 33.92 | 25.97 | -7.946 | 7.946 | 8.617 | 23.42% | 0.3045 |

### 3.2 Key Scientific Insights
1. **Low Density:** Active track counting outperforms raw detection counting by filtering transient detector false positives, resulting in an exceptional MAE of **0.322** and Pearson $r = 0.9205$.
2. **Dense Crowds:** Severe body occlusion in crowded indoor corridors causes tracks to drop out or fragment, leading to a substantial undercount bias (-7.95 ped/frame). Raw detection counting retains better volume fidelity (MAE 3.16, Bias -2.61).
3. **Implication for Downstream Indicators:** In dense crowds ($>25\text{ ped/frame}$), indicators should not rely exclusively on persistent tracks; instead, dual-mode indicators must combine bounding-box image coverage proxies with active track counts.

---

## 4. Reproducibility & Artifact Verification

- **Evaluation Script:** `scripts/evaluate_crowd_measurement_m3_4.py`
- **Raw Evaluation Artifact:** `data/experiments/crowd_measurement_m3_4.json`
- **Execution Environment:** Intel Core CPU, PyTorch 2.2.1+cu121, Python 3.11.0.
