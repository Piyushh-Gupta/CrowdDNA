# CrowdDNA M3.1 to M3.3 — Comprehensive Verification Report

**Document Status:** Formal Verification Report (Gate Acceptance)  
**Author:** Principal AI/ML Engineer, Computer Vision Architect & Technical Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD:** `a55794114746f1366b456281db47735815a5368e`

---

## 1. Executive Summary & Objective

Before initiating Milestone M3.4 (Crowd Counting, Density, and Flow Intelligence) and M3.5 (Interpretable Crowd-Risk Indicators), this report performs a formal, independent audit and functional verification of the foundations established in Milestones M3.1, M3.2, and M3.3.

The audit verified:
1. **M3.1 Public Dataset Foundation:** Datasets (`MOT20` and `PETS 2009`), SHA-256 manifests, format adapters, and dataset registries are intact, accessible, and passing all unit and integration tests.
2. **M3.2 Independent Benchmark Audit & Scientific Limitations:** Detection and tracking metrics were audited. Key limitations—including the fact that MOT20 annotations evaluate bounding-box kinematics rather than risk categories, and that the 3.18 cm RMSE reported for PETS09 is a 4-point homography fitting residual rather than an independent survey—are explicitly recognized and integrated into project boundaries.
3. **M3.3 Perception & Tracking Optimization:** The frozen configuration ($imgsz=1280$, $conf=0.20$ detection / $0.40$ tracking initiation, `TwoStageByteTracker` with Kalman filtering and 30-frame track buffer) was verified across all 2,782 frames of `MOT20-02` and all 795 frames of `PETS09-S2L1`, demonstrating substantial identity-preservation improvements without regression.

---

## 2. Milestone M3.1: Dataset Foundation Verification

### 2.1 Storage & Provenance Audit
- **MOT20 Surveillance Sequences:**
  - `data/raw/mot20/MOT20-01`: 429 frames ($1920\times 1080$), 16,492 valid GT boxes. Used exclusively as tuning sequence.
  - `data/raw/mot20/MOT20-02`: 2,782 frames ($1920\times 1080$), 119,877 valid GT boxes. Held-out test sequence.
  - Both sequences contain valid `seqinfo.ini` and standard MOTChallenge `gt/gt.txt` annotations with ignore region classification (classes 2, 7, 8, 12).
- **PETS 2009 Benchmark Sequence:**
  - `data/raw/pets2009/S2_L1_View_001`: 795 frames ($768\times 576$, 7 FPS), 4,449 GT boxes.
  - Valid Tsai camera calibration XML (`data/raw/pets2009/calibration/View_001.xml`) and MOT ground truth (`data/raw/pets2009/gt/gt.txt`).

### 2.2 Adapter & Registry Test Verification
Execution of `pytest tests/datasets/` verified:
- `test_mot20_adapter_parsing`: PASSED
- `test_mot20_adapter_integrity_and_stream`: PASSED
- `test_pets2009_adapter_xml_parsing`: PASSED
- `test_pets2009_adapter_csv_parsing`: PASSED
- `test_pets2009_image_sequence_streaming_and_natural_ordering`: PASSED
- `test_pets2009_calibration_xml_parsing`: PASSED
- `test_dataset_registry_defaults`: PASSED
- `test_sha256_computation_and_verification`: PASSED
- `test_manifest_export_and_import`: PASSED
- **Total Test Result:** 18 passed in 0.24s.

---

## 3. Milestone M3.2: Benchmark Audit and Scientific Limitations

### 3.1 Audited Metrics Correction
- In earlier iterations, tracking false positives in crowded indoor scenes were inflated by predictions occurring within MOTChallenge ignore zones (e.g., reflections in display windows and distant background crowds).
- In `crowdflow_dna/evaluation/perception.py`, the evaluation function `evaluate_tracking` was upgraded to match unassociated predictions against ignore annotations ($\text{IoU} \ge 0.50$), strictly conforming to standard TrackEval / MOTChallenge evaluation rules.

### 3.2 Formal Scientific Guardrails
The following boundaries are documented and enforced across CrowdDNA:
1. **Kinematic vs. Semantic Ground Truth:** MOT20 ground-truth annotations describe 2D bounding boxes and pedestrian identities. They do not contain crowd-psychological, panic, or clinical safety labels.
2. **Homography Fitting Residual vs. Independent Physical Ground Truth:**  
   The reported 3.18 cm RMSE for PETS09 View 001 is a direct re-projection residual of the **4 planar control points** used to solve the DLT homography matrix. It is mathematically minimal and does NOT represent an independent survey of real-world physical ground distance. In the far field and at image peripheries, non-modeled radial distortion and ground non-planarity yield spatial uncertainties of $\pm 25\text{ cm}$ to $\pm 45\text{ cm}$.
3. **No Uncalibrated Fruin LOS or Stampede Claims:**  
   Without site-specific surveyor calibration and physical ground boundaries, Fruin Level of Service (LOS) cannot be scientifically claimed. Outputs must be characterized as **image-space density proxies** and **kinematic congestion indicators**, never "stampede predictions" or "crush force measurements."

---

## 4. Milestone M3.3: Perception and Tracking Optimization Verification

### 4.1 Production Configuration Freeze
The architecture decision recorded in `docs/m3/M3_3_CONFIGURATION_DECISION.md` was verified:

```python
PERCEPTION_CONFIG = {
    "detector": {
        "model_path": "yolov8n.pt",
        "imgsz": 1280,
        "conf_threshold": 0.20,
        "device": "cpu",
    },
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

### 4.2 Two-Stage Tracking Implementation
The production tracker `TwoStageByteTracker` in `crowdflow_dna/tracking/tracker.py`:
- Integrates an 8-state Kalman filter ($x, y, a, h, \dot{x}, \dot{y}, \dot{a}, \dot{h}$).
- Associates high-confidence detections ($c \ge 0.40$) in Stage 1 via Hungarian IoU matching against predicted track states.
- Recovers lost tracks and low-confidence detections ($0.10 \le c < 0.40$) in Stage 2.
- Maintains lost tracks in a 30-frame buffer ($\approx 1.2\text{ s}$ to $4.2\text{ s}$ depending on FPS) before terminating them.

### 4.3 Empirical Verification Across Sequences

| Sequence | Metric | Baseline Single-Stage | Production Two-Stage | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **MOT20-01** (Tuning, 429 fr) | MOTA | 0.4659 | **0.5031** | +0.0372 |
| | IDF1 | 0.3872 | **0.5622** | **+0.1750 (+45.2%)** |
| | HOTA@50 | 0.4250 | **0.5534** | **+0.1284 (+30.2%)** |
| | AssA | 0.3494 | **0.5623** | **+0.2129 (+60.9%)** |
| | ID Switches | 547 | **149** | **-398 (-72.8%)** |
| **MOT20-02** (Held-Out, 2,782 fr) | MOTA | 0.4525 | **0.4953** | +0.0428 |
| | IDF1 | 0.3464 | **0.4854** | **+0.1390 (+40.1%)** |
| | HOTA@50 | 0.3609 | **0.4727** | **+0.1118 (+31.0%)** |
| | AssA | 0.2618 | **0.4225** | **+0.1607 (+61.4%)** |
| | ID Switches | 3,082 | **695** | **-2,387 (-77.5%)** |
| **PETS09-S2L1** (Regression, 795 fr)| MOTA | 0.8028 | **0.8477** | +0.0449 |
| | IDF1 | 0.3568 | **0.7792** | **+0.4224 (+118.4%)**|
| | HOTA@50 | 0.4504 | **0.7929** | **+0.3425 (+76.0%)** |
| | AssA | 0.2347 | **0.7279** | **+0.4932 (+210.1%)**|
| | ID Switches | 231 | **23** | **-208 (-90.0%)** |

### 4.4 Perception Unit Tests
- `pytest tests/test_two_stage_tracker.py tests/test_tracking.py tests/test_detection.py tests/evaluation/test_perception_metrics.py`: **52 passed**.
- `ruff check`: **0 errors**.

---

## 5. Verification Gate Outcome

| Criterion | Requirement | Verification Finding | Gate Status |
| :--- | :--- | :--- | :---: |
| **1. Dataset Integrity** | Raw MOT20 and PETS09 accessible; SHA-256 validated | Validated across 18 dataset tests | **PASS** |
| **2. Metric Standards** | MOTChallenge ignore regions honored in evaluation | Validated in perception tests | **PASS** |
| **3. Scientific Boundary** | No unsubstantiated physical density or crush claims | Explicitly documented in ADRs | **PASS** |
| **4. Calibration Honesty** | 3.18 cm RMSE recognized as 4-point fit residual | Explicitly documented in audit | **PASS** |
| **5. Perception Gains** | Tracker ID switches reduced $\ge 70\%$ without regression | 77.5% reduction on MOT20-02; 90.0% on PETS09 | **PASS** |
| **6. Code Stability** | All unit tests pass, ruff clean | 52/52 perception tests pass, 0 ruff errors | **PASS** |

**Conclusion:** Milestones M3.1 through M3.3 are formally verified, functionally stable, and scientifically sound. Proceeding to Milestone M3.4 implementation.
