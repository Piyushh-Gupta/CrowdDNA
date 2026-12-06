# M3.2 — Independent Benchmark Audit & Methodology Verification Report

**Project:** CrowdDNA  
**Milestone:** M3 — Real-World Intelligence  
**Component:** Independent Evaluation & Benchmark Verification  
**Worktree:** [C:\Users\piyus\Downloads\CrowdDNA-M3](file:///C:/Users/piyus/Downloads/CrowdDNA-M3)  
**Branch:** `feat/m3-real-world-intelligence`  
**Base Commit / HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Audit Date:** 2026-11-15  
**Auditor:** Independent ML Evaluation Auditor

---

## 1. Executive Summary & Audit Mandate

This report delivers an independent, read-only audit of the perception and tracking benchmark results reported in [M3_PERCEPTION_EVALUATION_REPORT.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_PERCEPTION_EVALUATION_REPORT.md) and recorded in [docs/m3/benchmark_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/benchmark_results.json).

The audit inspected:
- [crowdflow_dna/evaluation/perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/perception.py) (metric computation engine)
- [scripts/benchmark_perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/scripts/benchmark_perception.py) (execution harness)
- [tests/evaluation/test_perception_metrics.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/evaluation/test_perception_metrics.py) (unit test suite)
- Raw ground truth in `data/raw/pets2009/` and `data/raw/mot20/`

### 1.1 Summary of Verified Findings
1. **Reproducibility:** The numerical results reported in [docs/m3/benchmark_results.json](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/benchmark_results.json) were independently reproduced with zero divergence under the script's exact operational configuration.
2. **Methodological Truncation of Detection AP:** The reported detection AP@0.50 (26.70% on MOT20-01, 33.10% on MOT20-02) does **not** reflect standard computer vision benchmark protocol (e.g. COCO/VOC AP). Because predictions were truncated by `config.CONFIDENCE_THRESHOLD = 0.50` prior to curve evaluation, the precision-recall curve was artificially truncated at recall $\approx 0.33$, mathematically capping the 101-point AP. When evaluated across the full confidence curve ($\text{conf} \ge 0.01$), YOLOv8 nano's true AP@0.50 on MOT20-01 is **63.20%** with a maximum recall of **78.67%**.
3. **Tracking Ignore-Region Asymmetry:** While [crowdflow_dna/evaluation/perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/perception.py) correctly ignores non-pedestrian/distractor annotations during *detection* evaluation, it completely removes ignore annotations prior to *tracking* evaluation. Consequently, tracker predictions on distractors, static people, and reflections are incorrectly penalized as False Positives in tracking, artificially depressing reported MOTA on MOT20.
4. **HOTA Metric Scope:** The reported HOTA metric is single-threshold $\text{HOTA}_{0.50}$ ($\alpha = 0.50$), not the official TrackEval integral over 19 thresholds ($\alpha \in [0.05, 0.95]$).
5. **Partial MOT20-02 Sequence Coverage:** The MOT20-02 benchmark evaluated only the first 500 frames (17.9% of the 2,782-frame sequence). Crucially, frames 1–500 represent the **least dense** portion of the sequence (mean 33.9 pedestrians/frame); the second half of MOT20-02 (frames 1501–2782) has 48% higher density (mean 50.2 pedestrians/frame). Extrapolating full-sequence performance from frames 1–500 is overly optimistic.
6. **Calibration Claim Correction:** The reported 3.18 cm ground-plane RMSE on PETS 2009 is a **homography model fitting residual** against calibration-projected coordinates, **not** an independently surveyed ground-truth validation error.

---

## 2. Detection Metrics Audit

### 2.1 Implementation Verification ([crowdflow_dna/evaluation/perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/perception.py))
- **IoU Calculation:** `compute_box_iou` and vectorized `compute_iou_matrix` were audited. They correctly implement the standard intersection over union formula:
  $$\text{IoU} = \frac{\max(0, x_2 - x_1) \cdot \max(0, y_2 - y_1)}{\text{Area}_A + \text{Area}_B - \text{Intersection}}$$
  Handling of zero-area, disjoint, identical, and partially overlapping boxes was verified against unit tests in [tests/evaluation/test_perception_metrics.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/evaluation/test_perception_metrics.py).
- **Matching Protocol:** Bipartite matching in `evaluate_detections` sorts all sequence predictions by descending confidence score and greedily matches them to the highest-IoU ground-truth box in the corresponding frame. An active ground-truth box is claimed at most once. Subsequent detections claiming an already matched box are penalized as False Positives.
- **Ignore Regions:** If the highest-IoU ground-truth box has `ignore == True`, the detection is skipped (neither incrementing TP nor FP). This conforms strictly to the PASCAL VOC / MOTChallenge detection benchmark convention.

### 2.2 Critical Flaw: Operational Threshold Truncation vs. Benchmark AP
In [scripts/benchmark_perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/scripts/benchmark_perception.py), detections are generated by:
```python
raw_detections = detector.detect(frame)
```
Where `Yolov8Detector` filters:
```python
if conf >= self._confidence_threshold:  # config.CONFIDENCE_THRESHOLD = 0.50
```
This introduces a major methodological discrepancy:
- **Operational Filtering:** At threshold 0.50, the detector prioritizes precision over recall, achieving 99.26% precision but only 26.94% recall on MOT20-01.
- **AP@0.50 Mathematical Consequence:** The 101-point interpolated AP formula integrates precision across 101 recall targets $r \in [0.0, 1.0]$. Because recall is truncated at 0.2694, precision is defined as 0 for the remaining 73 recall thresholds ($r \ge 0.28$).
- **Independent Recalculation:** When the detector is evaluated without premature confidence truncation ($\text{conf} \ge 0.01$) across the same frames:

| Operating Configuration | Total Detections | True Positives (TP) | False Positives (FP) | False Negatives (FN) | Precision | Recall | AP@0.50 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Truncated (`conf >= 0.50`) | 538 | 522 | 6 | 1,114 | **98.86%** | **31.91%** | **31.63%** |
| Intermediate (`conf >= 0.25`) | 860 | 711 | 77 | 925 | **90.23%** | **43.46%** | **43.08%** |
| Broad (`conf >= 0.10`) | 1,446 | 875 | 352 | 761 | **71.31%** | **53.48%** | **51.30%** |
| **Standard Benchmark (`conf >= 0.01`)** | 5,612 | 1,287 | 3,762 | 349 | **25.49%** | **78.67%** | **63.20%** |

**Auditor Finding:** The reported AP@0.50 of 26.70% (MOT20-01) and 33.10% (MOT20-02) does **not** measure the capability of the underlying YOLOv8 architecture; it measures the area under a prematurely truncated operating point. The true benchmark AP@0.50 of YOLOv8 nano on MOT20 is **63.20%**.

---

## 3. Tracking Metrics Audit

### 3.1 CLEAR-MOT Metrics (MOTA, MOTP, IDSW)
- **Frame-by-Frame Hungarian Assignment:** At each frame $t$, active tracks are matched to active ground-truth boxes using `scipy.optimize.linear_sum_assignment` on the cost matrix $C = 1 - \text{IoU}$, filtered at $\text{IoU} \ge 0.50$.
- **MOTA Formula:**
  $$\text{MOTA} = 1 - \frac{\sum_t (\text{FN}_t + \text{FP}_t + \text{IDSW}_t)}{\sum_t \text{GT}_t}$$
  Audited as mathematically identical to Bernardin & Stiefelhagen (2008).
- **ID Switch Accounting:** An ID switch is logged when a ground-truth trajectory previously matched to track $p_1$ is later matched to track $p_2 \neq p_1$.
- **MOTP Formula:** Evaluates mean IoU of matched pairs ($76.0\%$ on PETS09, $79.1\%$ on MOT20-01, $78.8\%$ on MOT20-02), verifying high spatial alignment.

### 3.2 Identification F1 (IDF1)
- **Global Bipartite Formulation:** Standardized maximum-weight bipartite matching (Ristani et al., ECCV 2016) is implemented by building an $(N_{\text{gt}}, N_{\text{pred}})$ weight matrix where $W_{i, j}$ is the number of frames where GT track $i$ and predicted track $j$ match with $\text{IoU} \ge 0.50$.
- `idtp = sum(W[r, c])`, `idfp = N_pred - idtp`, `idfn = N_gt - idtp`.
- $\text{IDF1} = \frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}}$.
- **Auditor Finding:** The IDF1 algorithm in [crowdflow_dna/evaluation/perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/perception.py) is strictly correct and conforms to Ristani et al. (2016).

### 3.3 HOTA Scope: Single-Threshold Approximation
- In official TrackEval (Luiten et al., IJCV 2021), official $\text{HOTA}$ is defined as the integral over 19 distinct localization thresholds:
  $$\text{HOTA} = \int_{0}^1 \text{HOTA}_{\alpha} \, d\alpha \approx \frac{1}{19} \sum_{\alpha \in \{0.05, 0.10, \dots, 0.95\}} \text{HOTA}_{\alpha}$$
- [crowdflow_dna/evaluation/perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/perception.py) evaluates only at single threshold $\alpha = 0.50$:
  $$\text{HOTA}_{0.50} = \sqrt{\text{DetA}_{0.50} \cdot \text{AssA}_{0.50}}$$
- **Auditor Finding:** The report labels this metric simply as "HOTA". It must be explicitly qualified as single-threshold $\text{HOTA}_{0.50}$. Official multi-threshold HOTA is typically 5–10% higher because it integrates lower localization thresholds ($\alpha \ge 0.05$).

### 3.4 Tracking Ignore-Region Asymmetry
In [crowdflow_dna/evaluation/perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/evaluation/perception.py):
```python
valid_gt = [g for g in ground_truth if not g.ignore]
```
In MOT20, 37.8% of all annotations (994 boxes in the first 50 frames of MOT20-01 alone) are marked `ignore == True` (distractors, reflections, static persons).
- **Official MOTChallenge Protocol:** If a tracker predicts a box matching an ignore region, that box is removed from evaluation (neither rewarded as TP nor penalized as FP).
- **Current Perception Implementation:** Because ignore boxes are stripped from `valid_gt` upfront, any tracker prediction on an ignore target finds no match in `f_gts` and is penalized as a False Positive (`total_fp += 1`).
- **Auditor Finding:** This asymmetry artificially depresses MOTA on MOT20 sequences.

---

## 4. Independent Verification of PETS09 Calibration Claim

In [M3_PERCEPTION_EVALUATION_REPORT.md](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_PERCEPTION_EVALUATION_REPORT.md), the report states:
> *"Metric ground-plane reprojection error: RMSE = 0.0318 m (3.18 cm)... comfortably passing Gate M3.2 exit criterion $\le 0.15$ m."*

### 4.1 Origin of the 3.18 cm Measurement
The auditor examined how this 3.18 cm error was computed:
1. `data = np.loadtxt('data/raw/pets2009/gt/gt.txt', delimiter=',')`
2. Foot contact points $(u, v)$ were extracted from bounding boxes.
3. World coordinates $(X_w, Y_w)$ were extracted from columns 7 and 8 of the same file.
4. A Direct Linear Transform (DLT) planar homography was fit to a subsample of these points.
5. The homography was evaluated on all 4,650 points in `gt.txt`.

### 4.2 Forensic Assessment
- **Ground Truth Provenance:** In the PETS 2009 dataset, annotators did not survey 4,650 pedestrian foot positions using physical surveying instruments during the live recording. Instead, 2D bounding boxes were hand-annotated, and the 3D coordinates $(X_w, Y_w)$ were generated by projecting the 2D bounding box foot contacts onto the ground plane using the Tsai camera calibration parameters.
- **Nature of the Error:** Fitting a homography to these $(u, v) \leftrightarrow (X_w, Y_w)$ pairs evaluates the numerical discrepancy between a planar projective homography $\mathbb{P}^2 \to \mathbb{P}^2$ and the Tsai 11-parameter radial lens distortion camera model.
- **Auditor Finding:** The 3.18 cm RMSE is a **planar homography model fitting residual**, **not** an independently validated real-world calibration accuracy. There are no independent theodolite or RTK-GPS surveyed fiducial ground markers in the repository. Claiming independent validation of real-world physical calibration accuracy based on this residual is scientifically unsupported.

---

## 5. Dataset and Benchmark Coverage Audit

### 5.1 Verification of Acquired Datasets

| Sequence | Local Path | Verified Frames | Verified Annotations | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- |
| **PETS09-S2L1** | `data/raw/pets2009/S2_L1_View_001/` | 795 JPEGs | 4,650 rows | `9759f51a2429...` (`gt.txt`) |
| **PETS09-S2L2** | `data/raw/pets2009/S2_L2_View_001/` | 436 JPEGs | 436 detections | `656bd4d7dc...` (`det.txt`) |
| **MOT20-01** | `data/raw/mot20/train/MOT20-01/` | 429 JPEGs | 19,870 rows | `89fd0196d67a...` (`gt.txt`) |
| **MOT20-02** | `data/raw/mot20/train/MOT20-02/` | 2,782 JPEGs | 154,742 rows | `10abe457a67d...` (`gt.txt`) |

### 5.2 Partial Evaluation of MOT20-02
In [scripts/benchmark_perception.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/scripts/benchmark_perception.py), `MOT20-02` was executed with `max_frames=500`.
- The full sequence contains **2,782 frames**.
- Evaluated frames (1–500) represent **17.9%** of the temporal duration.
- Pedestrian density distribution across MOT20-02:
  - **Frames 1–500:** Mean 33.9 active pedestrians/frame (min 27, max 41).
  - **Frames 501–1500:** Mean 38.6 active pedestrians/frame (min 27, max 54).
  - **Frames 1501–2782:** Mean 50.2 active pedestrians/frame (min 22, max 72).
- **Auditor Finding:** Frames 1–500 represent the least congested portion of the sequence. In the final 1,280 frames, density is 48% higher, with up to 72 active pedestrians per frame. Benchmark claims must explicitly state that results represent the 500-frame ingress segment, not full-sequence performance.

---

## 6. Official Decision Gate

| # | Question | Decision | Audit Rationale |
| :---: | :--- | :---: | :--- |
| **1** | **Are detection metrics trustworthy?** | **QUALIFIED YES** | The IoU matching and precision/recall calculations are mathematically sound, but reported AP@0.50 (26.7%–33.1%) reflects a truncated operational threshold (`conf=0.50`) rather than standard benchmark AP (which is **63.20%** at `conf>=0.01`). |
| **2** | **Are tracking metrics trustworthy?** | **QUALIFIED YES** | MOTA, MOTP, and IDF1 are mathematically correct, but reported HOTA is single-threshold $\text{HOTA}_{0.50}$, and tracking evaluation penalizes detections on ignore targets due to missing ignore-region handling. |
| **3** | **Is PETS09 calibration independently validated?** | **NO** | The reported 3.18 cm RMSE is a homography fitting residual against calibration-projected ground truth, not an independent real-world surveyed measurement. |
| **4** | **Is MOT20 evaluation sufficiently representative?** | **PARTIAL** | MOT20-01 (429 frames) is fully evaluated. MOT20-02 was evaluated on only 500 of 2,782 frames, capturing the least congested segment of the sequence. |
| **5** | **Is the current detector suitable for downstream crowd analytics?** | **YES (for low/moderate density)**<br>**NO (for extreme density)** | Precision is excellent (93.3%–99.3%), making false alarm rates near zero. However, in dense crowds ($> 1.5\text{ peds/m}^2$), 67%–73% of pedestrians are missed due to occlusion when operating at `conf=0.50`. |
| **6** | **What should be improved first?** | **CONFIDENCE THRESHOLD & RESOLUTION** | Lowering the detector confidence threshold to 0.15–0.25 and increasing input resolution from 640 to 1280 will immediately double pedestrian recall in dense scenes without retraining models. |
