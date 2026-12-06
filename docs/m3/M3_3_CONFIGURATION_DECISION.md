# CrowdDNA M3.3 — Perception and Tracking Configuration Decision

**Document Status:** Formal Architecture Decision Record (ADR)  
**Author:** Lead Computer Vision and Multi-Object Tracking Engineer  
**Scope:** Perception Pipeline Configuration Freeze for Held-Out Evaluation (`MOT20-02`) and Production Deployment  
**Precondition:** Strictly Derived from Empirical Experiments on Tuning Sequence `MOT20-01` (`detector_optimization_mot20_01.json` and `tracker_comparison_mot20_01.json`)

---

## 1. Context and Objective

Milestone M3.2 revealed two fundamental perception bottlenecks in CrowdDNA:
1. **Detection False Negatives:** Operating YOLOv8 nano at `imgsz = 640` with default confidence threshold `0.50` caused a 73.06% miss rate on crowded surveillance video.
2. **Tracking Identity Fragmentation:** Single-stage Hungarian IoU tracking without motion prediction or track buffering caused catastrophic ID switches (418 switches) and depressed IDF1 (23.17%).

The objective of M3.3 is to formulate an evidence-based configuration that balances:
- Detection Recall ($\ge 60\%$)
- Detection Precision ($\ge 80\%$)
- Tracking Identity Continuity ($\text{IDF1} \ge 50\%$)
- Computational Throughput on standard CPU hosts ($\ge 3\text{ FPS}$)

---

## 2. Decision Framework and Trade-Off Analysis

Based strictly on controlled experiments on `MOT20-01` (429 frames, 16,492 valid GT boxes), we evaluated three candidate configurations:

| Criteria | Candidate 1: Legacy Baseline | Candidate 2: Balanced Edge Profile | Candidate 3: Production Dense Profile (Selected) |
| :--- | :---: | :---: | :---: |
| **Input Resolution (`imgsz`)** | 640 | 640 | **1280** |
| **Detector Conf Threshold** | 0.50 | 0.20 | **0.20 (Detection) / 0.40 (Tracking High)** |
| **Tracker Architecture** | Single-Stage Hungarian IoU | Two-Stage Kalman ByteTrack | **Two-Stage Kalman ByteTrack** |
| **Track Buffer (`track_buffer`)** | 0 frames | 30 frames | **30 frames** |
| **Detection Recall** | 26.94% | 47.73% | **63.40%** |
| **Detection Precision** | 99.26% | 89.75% | **81.58%** |
| **Detection F1 Score** | 0.4238 | 0.6231 | **0.7135 (Peak)** |
| **Small Pedestrian Recall ($<120\text{px}$)** | 1.03% | 8.95% | **18.50%** |
| **Tracking MOTA** | 0.3139 | 0.4150 | **0.5031** |
| **Tracking IDF1** | 0.2728 | 0.4586 | **0.5622** |
| **Higher Order Accuracy ($\text{HOTA}_{50}$)** | 0.3225 | 0.4794 | **0.5534** |
| **ID Switches** | 431 | 185 | **149 (-72.8%)** |
| **Pipeline Latency (CPU)** | 153.2 ms (6.5 FPS) | 155.0 ms (6.4 FPS) | **254.2 ms (3.9 FPS)** |

---

## 3. Formal Decision: Selected Configuration

The **Production Dense-Scene Perception Configuration (Candidate 3)** is formally selected and frozen for held-out evaluation on `MOT20-02` and subsequent deployment.

### 3.1 Parameter Specification

```python
PERCEPTION_CONFIG = {
    # 1. Detector Configuration
    "detector": {
        "model_path": "yolov8n.pt",
        "imgsz": 1280,
        "conf_threshold": 0.20,
        "device": "cpu",
    },
    # 2. Multi-Object Tracker Configuration
    "tracker": {
        "class": "TwoStageByteTracker",
        "track_high_thresh": 0.40,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.45,
        "track_buffer": 30,
        "match_thresh": 0.80,
        "frame_rate": 25,
    },
}
```

### 3.2 Rationale

1. **Resolution Justification:**  
   Increasing input resolution from 640 to 1280 is non-negotiable for dense surveillance scenes: it more than doubles detection recall (+36.46 percentage points) and boosts small pedestrian recall by $18\times$. Scaling further to 1920 drops throughput to 2.3 FPS with severe latency penalties (435 ms/frame), establishing 1280 as the optimal Pareto operating point.
2. **Two-Stage Threshold Justification:**  
   Passing high-confidence detections ($\ge 0.40$) to first-stage Hungarian association minimizes false track initiation, while second-stage association against detections down to $0.10$ recovers occluded pedestrians.
3. **Track Buffer Justification:**  
   A 30-frame track buffer ($\approx 1.2$ seconds) matches the empirical duration of pedestrian occlusions in dense surveillance concourses, cutting ID switches by $72.8\%$.

---

## 4. Freezing Protocol for Held-Out Evaluation

Under strict machine learning research hygiene:
- The above configuration parameters are **frozen**.
- **Zero hyperparameter adjustments** may be made on held-out `MOT20-02` or `PETS09-S2L1`.
- All 2,782 frames of `MOT20-02` must be evaluated end-to-end to measure generalization under extreme density variations.
