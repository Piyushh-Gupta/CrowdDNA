# M2 Dataset Strategy & Ground-Truth Architecture

## 1. Executive Summary

Milestone M2 requires rigorous, leakage-free datasets to train and benchmark crowd flow intelligence. The dataset architecture is divided into three distinct tiers:
1. **Synthetic Simulation Datasets (PySocialForce)**: Used strictly for code verification, pipeline plumbing, and baseline stress testing.
2. **Standard Benchmark Video Datasets (PETS 2009, MOT20, UMN)**: Used for multi-view tracking, metric density estimation, flow divergence, and cross-scene validation.
3. **Sliding-Window Annotation Ground Truth**: Fixed 10-frame sliding window samples labeled via deterministic Fruin Level of Service criteria with verified inter-annotator agreement.

---

## 2. Synthetic Simulation Assessment & Remediation

### 2.1 Defects Identified in Legacy Pipeline
1. **Label Circularity**: Legacy `AutoLabeler` assigned labels using an `if-else` rule on density and speed, matching the exact inputs given to the model.
2. **Sequence Mismatch**: Simulation produced 300-frame files while inference expects 10-frame windows.
3. **Scenario Generalization**: 3 scenarios with fixed seeds resulted in models memorizing scenario geometry rather than crowd motion.

### 2.2 Remediation in M2
- Long simulation runs are decomposed into **overlapping 10-frame sliding windows** with stride $S=5$.
- Ground truth is computed per window using physical density $\rho$ and mean speed $v$.
- Variations in bottleneck widths ($1.5\text{ m}$ to $4.0\text{ m}$), obstacle placements, and initial agent velocities ($0.8\text{--}1.8\text{ m/s}$) are injected.

---

## 3. Real-World Dataset Registry

| Dataset | Modality | Ground Truth Available | Role in M2 Validation |
|---|---|---|---|
| **PETS 2009 (Dataset S1)** | Calibrated multi-camera video (Views 001–008), 768x576 at 7 fps | Bounding boxes, head coordinates, ROI pedestrian counts, ground-plane homography | **Primary Benchmark**: Validates metric ground-plane calibration, people counting, and directional flow. |
| **MOT20 (MOT20-01, MOT20-02)** | High-density urban video; up to 246 ped/frame | Exhaustive bounding box trajectories with track IDs and occlusion flags | **Tracking Stress Test**: Benchmarks YOLOv8 and ByteTrack under severe occlusions. |
| **UMN Crowd Anomaly** | 11 video clips across 3 scenes (lawn, hallway, plaza) | Temporal event boundaries marking transition from normal to panic fleeing | **Flow Anomaly Benchmark**: Evaluates sudden acceleration and velocity divergence detection. |

---

## 4. Leakage-Free Group Splitting

```mermaid
flowchart TD
    Dataset["Raw Trajectory Records / Video Clips"] --> Splitter["Group-Level Splitter (By Video Clip ID / Simulation Run ID)"]
    Splitter --> Train["Train Partition (70%)"]
    Splitter --> Val["Validation Partition (15%)"]
    Splitter --> Test["Test Partition (15% - Unseen Sequences)"]
    Train -. "ZERO SHARED FRAMES" .-> Test
```

### Strict Splitting Rules
1. **Group-Level Partitioning**: All 10-frame windows extracted from sequence $S_i$ belong exclusively to one partition (Train, Val, or Test).
2. **Zero Adjacent Frame Mixing**: Adjacent frames are strictly forbidden from spanning split boundaries.
3. **Cross-Scene Generalization**: The test set contains unseen scenario parameters and video viewpoints.
