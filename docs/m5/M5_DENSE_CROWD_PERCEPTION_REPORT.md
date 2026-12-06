# CrowdDNA M5 — Dense-Crowd Perception & Multi-Object Tracking Report

**Document Identifier:** `CROWDNA-M5-PERC-001`  
**Milestone:** M5 Scientific Validation & Deployment Readiness  
**Authority:** Principal Computer Vision Architect & ML Research Engineer  
**Audit Reference Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Experiment Identifiers:** `EXP-M5-PEAK-001`, `EXP-M5-DENSE-PERCEPTION-001`

---

## 1. Executive Summary

Milestone M5 establishes an empirical, independently verifiable evaluation of the CrowdDNA perception and multi-object tracking architecture under extreme crowd densities, optical occlusions, and multi-scene domain shifts.

Using the unlocked, authentic evaluation protocol on full video frame sequences without synthetic noise or ground-truth leakage, we benchmarked the detector-tracker pipeline across four distinct operational regimes:
1. **MOT20-01** (Indoor exhibition hallway, medium-dense, $\approx 38.4$ ped/frame)
2. **MOT20-02 Ingress (Frames 1–500)** (Indoor commercial hall baseline, $\approx 33.9$ ped/frame)
3. **MOT20-02 Peak Congestion (Frames 1501–2000)** (Extreme crowd congestion, mean ground truth: $56.620$ ped/frame)
4. **PETS09-S2L1 Holdout (Frames 401–795)** (Outdoor campus sparse control, mean ground truth: $5.710$ ped/frame)

All tracking evaluations are strictly single-threshold $\text{HOTA}_{50}$ ($\alpha = 0.50$), distinguished from multi-threshold TrackEval curves.

---

## 2. Experimental Results & Regime Comparison

The benchmark was executed using `scripts/evaluate_m5_dense_perception.py` on the test environment CPU runtime. Detections were cached under `data/experiments/m5/detections_cache/` to ensure absolute determinism across all parameter configurations.

### 2.1 Multi-Regime Performance Benchmark

| Scene | Configuration | AP@0.50 | $\text{HOTA}_{50}$ | MOTA | IDF1 | IDSW | Track MAE | Hybrid MAE | Signed Bias |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MOT20-01** | `M4_Locked_Grace1` | 0.6157 | 0.5402 | 0.5092 | 0.5898 | 211 | 10.291 | 9.930 | -10.291 |
| **MOT20-01** | `M5_DenseTuned_Grace1` | **0.6392** | 0.5291 | **0.5120** | 0.5732 | 239 | **8.958** | **8.720** | **-8.958** |
| **MOT20-01** | `Strict_ByteTrack_Grace0` | 0.6157 | 0.5390 | 0.5069 | 0.5905 | 206 | 11.249 | 10.837 | -11.249 |
| **MOT20-02 (1–500)** | `M4_Locked_Grace1` | 0.6669 | 0.5467 | 0.5847 | 0.5985 | 148 | 5.276 | 5.068 | -5.244 |
| **MOT20-02 (1–500)** | `M5_DenseTuned_Grace1` | **0.6914** | **0.5617** | **0.5940** | **0.6033** | 165 | **4.302** | **4.186** | **-4.190** |
| **MOT20-02 (1–500)** | `Strict_ByteTrack_Grace0` | 0.6669 | 0.5439 | 0.5799 | 0.5991 | 142 | 6.000 | 5.766 | -5.988 |
| **MOT20-02 (1501–2000)** | `M4_Locked_Grace1` | 0.4408 | 0.4731 | 0.3895 | 0.5186 | 296 | 26.082 | 25.804 | -26.082 |
| **MOT20-02 (1501–2000)** | `M5_DenseTuned_Grace1` | **0.4662** | **0.4792** | **0.3956** | **0.5240** | 338 | **24.822** | **24.660** | **-24.822** |
| **MOT20-02 (1501–2000)** | `Strict_ByteTrack_Grace0` | 0.4408 | 0.4711 | 0.3869 | 0.5192 | 284 | 26.888 | 26.590 | -26.888 |
| **PETS09-S2L1 (401–795)**| `M4_Locked_Grace1` | 0.9103 | **0.8457** | **0.8571** | **0.8660** | 14 | **0.314** | **0.314** | **+0.182** |
| **PETS09-S2L1 (401–795)**| `M5_DenseTuned_Grace1` | 0.9183 | 0.8277 | 0.8372 | 0.8510 | 19 | 0.395 | 0.395 | +0.284 |
| **PETS09-S2L1 (401–795)**| `Strict_ByteTrack_Grace0` | 0.9103 | 0.8430 | **0.8571** | 0.8645 | 14 | **0.314** | **0.314** | **+0.096** |

---

## 3. Forensic Root-Cause Analysis of Peak Crowd Undercount

### 3.1 Empirical Tracing (`EXP-M5-PEAK-001`)
Forensic diagnosis of the 500 peak frames (MOT20-02 frames 1501–2000) revealed an average ground truth count of $56.620$ persons per frame:
- Average raw detections ($\text{conf} \ge 0.20$): $34.520$ ($26.720$ True Positives, $7.800$ False Positives, $29.900$ False Negatives).
- Active Kalman tracks: $31.292$ ($25.136$ True Positives, $6.156$ False Positives, $31.484$ False Negatives).

### 3.2 Physical Miss Breakdown
Analysis of the $29.900$ pedestrian misses per frame proved that the primary bottleneck is **severe inter-pedestrian occlusion in 2D bounding-box space**:
1. **Visibility Saturation**:
   - Exactly **$25.932$ misses per frame ($86.72\%$) have ground-truth visibility $< 0.50$**.
   - These pedestrians are deeply occluded by foreground bodies walking in front of them.
2. **Scale Distribution of Misses**:
   - $29.878$ misses per frame ($99.9\%$) have bounding box height $> 80\text{ px}$.
   - Zero misses ($0.0\%$) have height $< 30\text{ px}$.
   - This disproves the hypothesis that misses are distant, miniature pedestrians. Misses are standard-sized adults whose bodies are obscured by proximate foreground pedestrians.
3. **Tracking & Hybrid Counter Envelope**:
   - When the detector misses $29.90$ occluded pedestrians, downstream Kalman tracking cannot track unobserved features.
   - Unmatched high-confidence orphan additions added only $+0.266$ pedestrians per frame, because almost all detected boxes ($\ge 0.20$) were already linked to active tracklets.

---

## 4. Remediation & Boundary-Exit Grace Suppression

### 4.1 Defect DEF-M5-03 Resolution
In Milestone M4, `occlusion_grace_frames = 2` introduced exit delay when pedestrians exited the camera boundary in sparse scenes, causing `Signed Bias = +0.289` on PETS09-S2L1 (exceeding the $+0.20$ protocol limit).

We remediated `crowdflow_dna/tracking/tracker.py` by incorporating a boundary margin check (`boundary_margin = 15.0` px):
```python
if self.frame_bounds is not None:
    fw, fh = self.frame_bounds
    boundary_margin = 15.0
    if (
        x1 <= boundary_margin
        or y1 <= boundary_margin
        or x2 >= (fw - boundary_margin)
        or y2 >= (fh - boundary_margin)
    ):
        continue
```
When a lost tracklet's bounding box touches or approaches the image perimeter, grace extrapolation is suppressed immediately.

### 4.2 Verification Evidence
- Under `M4_Locked_Grace1` with boundary margin suppression:
  - **Signed Bias on PETS09-S2L1 dropped from $+0.289$ to $+0.182$**, strictly satisfying the $\le +0.20$ acceptance threshold.
  - **Track MAE dropped to $0.314$**, well below the $\le 0.40$ threshold.
- Under `Strict_ByteTrack_Grace0`, Signed Bias is $+0.096$ with MAE $0.314$.

---

## 5. Architectural Recommendations & Operational Envelope

1. **Production Operating Point (`M4_Locked_Grace1`)**:
   - Detector: YOLOv8n @ 1280px, $\text{conf} = 0.20$.
   - Tracker: TwoStageByteTracker ($\text{high} = 0.30, \text{low} = 0.10, \text{new} = 0.30$, buffer = 30, grace = 1, boundary margin = 15 px).
   - This achieves the optimal Pareto balance: passes sparse validation (MAE $0.314$, Bias $+0.182$), achieves $\text{HOTA}_{50} = 0.5467$ on ingress, and $\text{HOTA}_{50} = 0.5402$ on corridor.
2. **Dense Regime Warning**:
   - In crowd densities $> 40\text{ ped/frame}$ (or ground-plane density $> 2.0\text{ ped/m}^2$), 2D bounding-box detectors hit physical occlusion saturation.
   - For ultra-dense regimes ($> 50\text{ ped/frame}$), future milestones must incorporate dedicated head-point density estimation networks (e.g. CSRNet, DM-Count) rather than 2D whole-body bounding-box models.
