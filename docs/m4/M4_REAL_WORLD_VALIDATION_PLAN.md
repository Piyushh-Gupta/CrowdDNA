# CrowdDNA Milestone M4 — Real-World Crowd Intelligence Validation Plan

**Document ID:** `M4-PLAN-VALIDATION-001`  
**Date:** November 15, 2026  
**Status:** DRAFT / PROPOSED ROADMAP (Not Started)  
**Author:** Principal Software Architect & ML Engineering Lead  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Target Branch:** `feat/m4-real-world-validation` (to be branched from frozen M3)  
**Baseline HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  

---

## 1. Executive Mission & Strategic Direction

Milestone M3 established a working, reproducible real-world perception, tracking, camera calibration, and deterministic crowd measurement pipeline. However, M3 operates as an **engineering baseline**, with its validation restricted to two public video sequences (PETS09-S2L1 and MOT20-02) and synthetic heuristic rules.

The mission of **Milestone M4** is **empirical validation, robustness enhancement, and domain generalization** of the existing CrowdDNA architecture.

### Non-Negotiable Strategic Guardrails
1. **No Scope Creep:** M4 focuses strictly on improving, evaluating, and scientifically validating the existing system. Unrelated features (e.g., drone tracking, facial recognition, audio analysis, multi-camera re-ID across disconnected facilities) are strictly out of scope.
2. **Preserve M3 Architectural Foundations:** Core pipeline interfaces, Pydantic schemas, homography math, and REST DTOs must remain stable. Improvements must be modular, controlled, and directly benchmarked against the M3 baseline.
3. **Zero Unsubstantiated Claims:** M4 must never claim "crowd-crush prediction", "stampede forecasting", or "compressive force measurement". Monocular video surveillance lacks biomechanical force telemetry. All indicators must be characterized as observable traffic flow anomalies, spatial concentrations, and kinematic transitions.
4. **Evidence-Driven Progression:** Every performance claim must be accompanied by reproducible test scripts, raw JSON outputs, and statistical confidence bounds. No target is considered met without empirical evidence.

---

## 2. Architecture & Scope Review (M3 Audit Takeaways)

A comprehensive architectural inspection of the frozen M3 codebase identified the following component disposition:

### 2.1 Components to Retain Unchanged
- **Planar Homography Geometry (`crowdflow_dna/calibration/`):** The refactored modular calibration package (`homography.py`, `validator.py`, `vanishing.py`, `height_prior.py`) is mathematically sound, numerically stable via DLT isotropic normalization, and completely unit-tested. Retain intact.
- **Evaluation Engine Core (`crowdflow_dna/evaluation/perception.py`):** Hungarian bipartite matching for PASCAL VOC AP@0.50, CLEAR-MOT, IDF1, and HOTA_50 is benchmark-grade and reproducible. Retain intact.
- **REST API Schemas & DTO Contracts (`crowdflow_dna/api/schemas/inference.py`):** The `InferenceResultDTO`, `CalibrationStatusDTO`, and `IndicatorResultDTO` contracts provide clean interfaces for external clients.
- **Dashboard Alert Hierarchy (`frontend/src/features/dashboard/`):** The React dashboard and `CrowdIntelligenceCard.tsx` cleanly visualize authentic backend payloads and handle `INSUFFICIENT_DATA` / `CALIBRATION_REQUIRED` states without mocks.

### 2.2 Components Requiring Targeted Improvement
- **Detector Small-Object Recall under Dense Crowds (`crowdflow_dna/detection/detector.py`):** YOLOv8n achieves only 33.0% recall on MOT20-02 because distant pedestrians ($< 30\text{ px}$ height) fall below the receptive field resolution. Requires sliced inference (SAHI) or fine-tuned crowd heads.
- **Tracker Association under Prolonged Occlusion (`crowdflow_dna/tracking/tracker.py`):** In dense regimes, ByteTrack suffers high track fragmentation (455 fragmentations across 500 frames) and severe under-counting (Bias = -7.946). Requires adaptive observation noise scaling, trajectory extrapolation, and recovery windows.
- **Crowd Counting Strategy (`crowdflow_dna/measurement/`):** Currently, counting uses either raw detections or active tracks. A hybrid density-aware counting strategy is required that dynamically weights detector counts and confirmed tracks based on local occlusion density.
- **Indicator Ground-Truth Validation (`crowdflow_dna/indicators/`):** The 8 indicators are mathematically implemented, but lack an empirical benchmark against labeled ground-truth congestion events.

### 2.3 Technical Debt & Performance Bottlenecks
- **PyTorch GPU Kernel Incompatibility:** PyTorch 2.2.1 defaults to CPU execution on Compute Capability 12.0 (`sm_120`, Blackwell architecture). M4 should evaluate an environment update (PyTorch with native CUDA 12.4/12.6 or ONNX Runtime with DirectML) to unlock real-time GPU acceleration on modern laptop architectures.
- **Lack of Multi-Sequence Automated Test Harness:** Running benchmarks currently requires standalone scripts (`evaluate_crowd_measurement_m3_4.py`). M4 requires a unified benchmark CLI that runs full validation suites across multiple datasets and outputs structured comparative JSON summaries.
- **Dataset Registry Point Annotation Gap:** Existing adapters handle bounding box MOT datasets (PETS, MOT20), but lack support for standard density map point-annotated datasets (ShanghaiTech, UCF-QNRF).

---

## 3. Workstream Specifications

```mermaid
flowchart TD
    M4_1["M4.1: Dataset Expansion & Provenance"] --> M4_2["M4.2: Dense Crowd Perception"]
    M4_1 --> M4_3["M4.3: Counting & Measurement Validation"]
    M4_2 --> M4_3
    M4_3 --> M4_4["M4.4: Indicator Scientific Grounding"]
    M4_4 --> M4_5["M4.5: Temporal Robustness"]
    M4_5 --> M4_6["M4.6: Multi-Scene Generalization"]
```

---

### Workstream M4.1 — Dataset Expansion & Data Provenance

#### 1. Objective
Expand CrowdDNA's public benchmark evaluation corpus from 2 sequences (PETS09-S2L1 and MOT20-02) to a multi-environment suite representing diverse crowd densities, camera perspectives, indoor/outdoor lighting, and ground-truth types.

#### 2. Required Data
- **Tracking & Bounding Box Sequences:**
  - *MOT20 Held-Out:* MOT20-03, MOT20-05 (extreme high density, complex occlusion, indoor exhibition / outdoor night).
  - *MOT17 Selected:* MOT17-02 (static corridor), MOT17-04 (elevated outdoor square), MOT17-09 (low-angle crosswalk).
  - *Town Centre (Oxford):* High-resolution pedestrian corridor with 3D camera calibration and 2,200 pedestrian trajectories.
- **Point-Annotated & Counting Sequences:**
  - *Mall Dataset (CityU HK):* 2,000 frames, 640x480, calibrated camera perspective, indoor shopping mall with continuous head count ground truth.
  - *ShanghaiTech Part B:* Large-scale outdoor surveillance perspective with point-annotated pedestrian heads.

#### 3. Implementation Tasks
1. Implement modular dataset adapters in `crowdflow_dna/dataset/adapters/`:
   - `TownCentreAdapter`: Ingests Oxford Town Centre video, camera calibration, and ground-truth bounding boxes.
   - `MallDatasetAdapter`: Ingests Mall dataset frames, perspective weights, and point coordinates.
   - `MOT17Adapter`: Ingests standard MOT17 annotations.
2. Implement strict partition manifests in `data/manifests/`:
   - Enforce distinct sequence-level separation: `train_tuning`, `validation`, and `held_out_test`.
   - Prevent temporal or camera overlap between tuning and evaluation sequences.
3. Extend SHA-256 cryptographic registry verification to all new raw datasets.

#### 4. Evaluation Methodology
- Scripted checksum audit verifying all video frames and annotation files against recorded cryptographic hashes.
- Data integrity verification ensuring no missing frames, bounding box coordinates outside image bounds, or corrupted timestamps.

#### 5. Quantitative Acceptance Criteria *(Provisional)*
- Registry verification: 100% of newly ingested sequences pass SHA-256 validation.
- Zero-Media-in-Git: Repository size increases by 0 bytes of raw media.
- Corpus Diversity: Benchmark suite spans minimum 5 distinct camera angles, 3 density regimes ($< 0.5$, $0.5\text{--}1.5$, $> 2.0\text{ ped/m}^2$), and $> 5,000$ total evaluated frames.

#### 6. Required Artifacts
- `crowdflow_dna/dataset/adapters/town_centre.py`
- `crowdflow_dna/dataset/adapters/mall.py`
- `crowdflow_dna/dataset/adapters/mot17.py`
- `docs/m4/M4_DATASET_CORPUS_SPECIFICATION.md`
- `data/manifests/m4_validation_manifest.json`

#### 7. Dependencies & Risks
- *Dependency:* Public dataset availability and stable download mirrors.
- *Risk:* Differing annotation protocols (head-center points vs full-body bounding boxes). Must maintain strict schema distinction.

#### 8. Exit Conditions
- All new dataset adapters implemented, unit tested, and successfully registered with automated download/ingest verification.

---

### Workstream M4.2 — Dense Crowd Perception & Occlusion Handling

#### 1. Objective
Overcome the severe detection recall collapse (33.0% on MOT20-02) and tracking fragmentation (455 ID switches) under dense crowd conditions without sacrificing real-time inference efficiency.

#### 2. Required Data
- MOT20-02 (development/tuning split, frames 1–250).
- MOT20-01 (evaluation split).
- MOT17-04 (elevated dense camera perspective).

#### 3. Implementation Tasks
1. **Multi-Scale / Sliced Inference (SAHI):**
   - Implement localized patch-based inference (`crowdflow_dna/detection/sahi.py`) for high-resolution cameras ($1920\times 1080$), slicing frames into overlapping $640\times 640$ tiles with Non-Maximum Suppression (NMS) merging.
   - Compare performance vs standard full-frame resize.
2. **Pedestrian-Specific Detector Weights:**
   - Benchmark YOLOv8s / YOLOv8m trained specifically on CrowdHuman vs generic COCO weights.
   - Evaluate whether pedestrian head and body detection reduces false negatives in dense packs.
3. **Occlusion-Resistant Tracker Association:**
   - Enhance `TwoStageByteTracker` with dynamic Kalman observation covariance ($R_k$) scaling based on bounding-box overlap ratio.
   - Introduce linear motion extrapolation during unconfirmed occlusion phases ($N_{lost} \le 15$ frames).
   - Evaluate appearance embedding re-identification (FastReID / OSNet light) for long-term recovery ($> 30$ frames).

#### 4. Evaluation Methodology
- Evaluate against M3 baseline on MOT20-02 using `PerceptionEvaluator`:
  - Primary metrics: AP@0.50, Recall, MOTA, IDF1, HOTA_50, ID Switches.
  - Compute McNemar's test for detection significance and bootstrap confidence intervals for HOTA_50.

#### 5. Quantitative Acceptance Criteria *(Provisional Targets)*
- **Detection Recall on MOT20-02:** Increase from $33.04\%$ (M3 baseline) to $\ge 50.00\%$ ($\ge +17\%$ absolute gain).
- **Detection AP@0.50 on MOT20-02:** Increase from $0.3310$ to $\ge 0.4500$.
- **Tracking HOTA_50 on MOT20-02:** Increase from $0.2893$ to $\ge 0.3800$.
- **ID Switches on MOT20-02:** Reduce from $455$ to $\le 250$ ($\ge 45\%$ reduction).
- **Inference Latency:** Total per-frame perception pipeline latency must remain $< 100\text{ ms}$ on CPU or $< 33\text{ ms}$ on GPU/DirectML.

#### 6. Required Artifacts
- `crowdflow_dna/detection/sahi.py`
- `crowdflow_dna/tracking/adaptive_tracker.py`
- `docs/m4/M4_PERCEPTION_OPTIMIZATION_REPORT.md`
- `data/experiments/m4_perception_comparison.json`

#### 7. Dependencies & Risks
- *Dependency:* Availability of lightweight CrowdHuman model checkpoints.
- *Risk:* Patch-based slicing increases CPU compute linearly with tile count. Must employ adaptive slicing (only tile high-density regions).

#### 8. Exit Conditions
- Statistically significant improvements in AP@0.50 and HOTA_50 achieved on MOT20-02 development split, verified without regression on PETS09-S2L1.

---

### Workstream M4.3 — Real-World Counting & Physical Measurement Validation

#### 1. Objective
Validate pedestrian counting accuracy and physical density estimation across diverse crowd regimes, eliminating the severe undercounting bias observed in M3.

#### 2. Required Data
- PETS09-S2L1 (low-density calibrated benchmark).
- MOT20-02 (high-density uncalibrated benchmark).
- Mall Dataset (indoor calibrated continuous counting benchmark).
- Town Centre (outdoor calibrated continuous counting benchmark).

#### 3. Implementation Tasks
1. **Hybrid Count Estimator:**
   - Implement `HybridCrowdCounter` in `crowdflow_dna/measurement/counter.py`.
   - In sparse regimes (coverage $< 0.20$), rely on confirmed active tracks to eliminate false positives.
   - In dense regimes (coverage $\ge 0.20$ or high occlusion overlap), dynamically blend raw detection counts and track counts using a Kalman count filter to cancel negative tracking bias.
2. **Calibrated Physical Density vs Image-Space Proxy Validation:**
   - Formalize metric comparison between planar metric density ($\rho_{metric}$ in $\text{ped/m}^2$, via ground homography) and image-space proxy ($\sigma_r$, bounding-box coverage ratio).
   - Characterize error bounds when camera tilt angle or elevation priors have $\pm 10\%$ measurement errors.
3. **Temporal Count Stability:**
   - Evaluate rolling count variance, high-frequency frame-to-frame jitter, and response lag during sudden crowd influx or egress.

#### 4. Evaluation Methodology
- Frame-level evaluation using `CrowdCountingEvaluator` across all frames:
  - Metrics: MAE, RMSE, Signed Bias, Pearson $r$, MAPE.
  - Count Stability: First-order temporal difference variance $\text{Var}(\Delta N) = \text{Var}(N_t - N_{t-1})$.

#### 5. Quantitative Acceptance Criteria *(Provisional Targets)*
- **PETS09-S2L1 Counting:** Maintain Track MAE $\le 0.40$ and Pearson $r \ge 0.90$ (M3 baseline: MAE 0.322, $r=0.9205$).
- **MOT20-02 Counting:** Reduce hybrid counting MAE from $7.946$ (M3 track baseline) to $\le 3.000$ ($\ge 60\%$ error reduction).
- **MOT20-02 Counting Bias:** Reduce signed bias from $-7.946$ to within $[-2.0, +1.0]$.
- **MOT20-02 Correlation:** Improve Pearson $r$ from $0.3045$ to $\ge 0.6500$.
- **Mall Dataset Counting:** Achieve MAE $\le 2.50$ across the 2,000-frame sequence.

#### 6. Required Artifacts
- `crowdflow_dna/measurement/counter.py`
- `scripts/evaluate_m4_counting.py`
- `docs/m4/M4_COUNTING_AND_MEASUREMENT_REPORT.md`
- `data/experiments/m4_counting_benchmark.json`

#### 7. Dependencies & Risks
- *Dependency:* M4.2 detector recall improvements.
- *Risk:* Counting models tuned on bounding boxes might over-count when pedestrians carry backpacks or bicycles.

#### 8. Exit Conditions
- Hybrid count estimator reproduces sparse accuracy and eliminates one-sided undercounting in dense scenes across at least 3 distinct benchmark datasets.

---

### Workstream M4.4 — Interpretable Risk Indicator Scientific Grounding

#### 1. Objective
Establish an independent, reproducible ground-truth annotation protocol for crowd flow anomalies (congestion, stagnation, counter-flow, bottlenecking) and scientifically calibrate the threshold provenance of all 8 indicators.

#### 2. Required Data
- 60 temporal windows (each 5.0 seconds / 125 frames) sampled from PETS09, MOT17, and MOT20.
- Independent multi-rater operational consensus protocol.

#### 3. Implementation Tasks
1. **Operational Indicator Ground-Truth Taxonomy:**
   - Define formal, objective criteria for the 4 alert levels (`NORMAL`, `ELEVATED`, `HIGH`, `CRITICAL`):
     - *Stagnation Ground Truth:* $\ge 50\%$ of pedestrians stationary for $\ge 3.0\text{ s}$.
     - *Counter-Flow Ground Truth:* $\ge 2$ distinct opposing streams with $\ge 20\%$ pedestrian volume opposing dominant vector.
     - *Bottleneck Ground Truth:* Geometric narrowing accompanied by $>50\%$ velocity drop.
2. **Semi-Automated Consensus Annotation Protocol:**
   - Develop annotation tool `scripts/annotate_indicator_ground_truth.py` allowing human reviewers to tag window-level anomaly intervals.
   - Compute inter-rater agreement (Cohen's kappa $\ge 0.75$) before accepting ground-truth labels.
3. **Empirical Threshold Calibration:**
   - Evaluate indicator trigger and release thresholds via Receiver Operating Characteristic (ROC) and Precision-Recall (PR) curves.
   - Optimize hysteresis bounds to maximize F1 while bounding False Positive Rate ($\text{FPR} \le 5.0\%$).
4. **Identify Non-Validatable Indicators:**
   - Explicitly classify which indicators cannot be fully validated without certified multi-sensor field surveys (e.g., true physical turbulence vs visual camera shake).

#### 4. Evaluation Methodology
- Window-level classification evaluation:
  - Metrics: Precision, Recall, Macro F1, Specificity, Area Under ROC (AUROC).
  - Detection latency: Delay in seconds between visual ground-truth onset and indicator alert firing.

#### 5. Quantitative Acceptance Criteria *(Provisional Targets)*
- **Inter-Rater Consensus:** Cohen's kappa $\kappa \ge 0.70$ across 2 independent annotators on 60 validation windows.
- **`IND_OCCUPANCY` / `IND_ACCUMULATION`:** F1 score $\ge 0.80$ against consensus congestion labels.
- **`IND_MOVEMENT_REDUCTION` / `IND_BOTTLENECK`:** F1 score $\ge 0.75$ against consensus stagnation labels.
- **False Positive Rate:** $\text{FPR} \le 5.0\%$ during uninhibited, laminar flow sequences (e.g., early PETS09 frames).
- **Alert Latency:** Median trigger delay $\le 1.5\text{ seconds}$ from anomaly onset.

#### 6. Required Artifacts
- `docs/m4/M4_INDICATOR_GROUND_TRUTH_PROTOCOL.md`
- `scripts/annotate_indicator_ground_truth.py`
- `data/annotations/m4_indicator_ground_truth.json`
- `docs/m4/M4_INDICATOR_VALIDATION_REPORT.md`

#### 7. Dependencies & Risks
- *Dependency:* Human annotator availability for 60 windows.
- *Risk:* Subjective disagreement between annotators on subtle congestion boundaries. Mitigated by explicit velocity and percentage definitions.

#### 8. Exit Conditions
- Every indicator has either: (a) an empirical PR/ROC curve demonstrating F1 $\ge 0.75$ against consensus ground truth, or (b) an explicit documentation gate designating it as an unvalidated experimental heuristic.

---

### Workstream M4.5 — Temporal Robustness & Alert Stability

#### 1. Objective
Verify the temporal stability of crowd measurements and alert transitions under real-world surveillance degradations, including dropped frames, detector flicker, and variable video frame rates.

#### 2. Required Data
- PETS09-S2L1 and MOT20-02 test sequences.
- Synthetic degradation injection harness.

#### 3. Implementation Tasks
1. **Degradation Harness (`tests/robustness/`):**
   - Implement temporal stress tests:
     - *Frame Drop Injection:* Randomly drop 5%, 10%, 20%, and 30% of frames to simulate network packet loss.
     - *Burst Packet Loss:* Drop 1.0–2.0 second contiguous video chunks.
     - *Detection Dropout:* Randomly omit 10% of bounding boxes to simulate detector flicker.
     - *Gaussian Noise / Blur Injection:* Simulate adverse weather and optical focus drift.
2. **Alert Volatility Analysis:**
   - Define Alert Switch Rate (ASR): Frequency of state transitions (`NORMAL` $\leftrightarrow$ `ELEVATED` $\leftrightarrow$ `HIGH` $\leftrightarrow$ `CRITICAL`) per 100 frames.
   - Measure effectiveness of hysteresis persistence windows ($N_{persist} = 3$ frames) in preventing high-frequency alert chatter.

#### 4. Evaluation Methodology
- Compare clean sequence outputs with degraded sequence outputs:
  - Metric Degradation: Relative error increase in MAE and HOTA_50 as a function of frame drop rate.
  - Alert Stability: Maximum allowable ASR increase $\le 10\%$ under 10% frame drop.

#### 5. Quantitative Acceptance Criteria *(Provisional Targets)*
- **Frame Drop Resilience:** With up to $10\%$ random frame drops, counting MAE increases by $\le 15\%$ relative to clean baseline.
- **Burst Resilience:** When a 1.0-second burst drop occurs, the pipeline transitions to `INSUFFICIENT_DATA` cleanly without throwing unhandled exceptions, and recovers to valid states within 3 frames of feed resumption.
- **Alert Chatter Prevention:** Mean Alert Switch Rate $\le 2$ transitions per 100 frames under steady-state flow.

#### 6. Required Artifacts
- `tests/robustness/test_temporal_degradation.py`
- `crowdflow_dna/indicators/stability.py`
- `docs/m4/M4_TEMPORAL_ROBUSTNESS_REPORT.md`

#### 7. Dependencies & Risks
- *Dependency:* Stable indicator state machine from M3.5.
- *Risk:* Over-aggressive hysteresis smoothing creates unacceptable alarm latency during sudden crowd stampedes or emergency evacuations.

#### 8. Exit Conditions
- All temporal degradation smoke and stress tests pass in pytest, demonstrating clean recovery without system crash or state machine corruption.

---

### Workstream M4.6 — Multi-Scene Generalization & Domain Shift

#### 1. Objective
Evaluate the generalization capacity of CrowdDNA across completely unseen cameras, environments, and focal lengths, formalizing domain-shift performance drops.

#### 2. Required Data
- **Held-Out Test Corpus (Strictly Unseen during M3 and M4.1–M4.5 Tuning):**
  - Town Centre (Oxford) held-out split.
  - MOT20-05 (outdoor night sequence, heavy artificial lighting and reflections).
  - ShanghaiTech Part B held-out camera angle.

#### 3. Implementation Tasks
1. **Blind Evaluation Protocol:**
   - Lock all hyperparameters, detector thresholds, tracker weights, and indicator persistence constants.
   - Execute automated evaluation across the held-out test corpus without sequence-specific tuning.
2. **Domain-Shift Error Characterization:**
   - Decompose performance drops into:
     - Scale shift (abnormal pedestrian pixel heights).
     - Illumination shift (low-light, shadows, night glare).
     - Perspective distortion (extreme low-angle or bird's-eye viewpoints).
3. **Operational Applicability Matrix:**
   - Formulate explicit operational guidelines defining supported vs unsupported camera geometry:
     - Camera pitch angle range: $15^\circ \le \theta \le 60^\circ$.
     - Minimum pedestrian resolution: $\ge 40\text{ px}$ height.
     - Maximum crowd density: $\le 4.0\text{ ped/m}^2$.

#### 4. Evaluation Methodology
- Execute `PerceptionEvaluator` and `CrowdCountingEvaluator` across all held-out sequences.
- Report per-sequence and aggregate metrics alongside variance across domains.

#### 5. Quantitative Acceptance Criteria *(Provisional Targets)*
- **Held-Out Counting Generalization:** Achieve Pearson correlation $r \ge 0.70$ on at least 3 unseen test sequences.
- **Held-Out Detection Precision:** Maintain Precision $\ge 0.85$ across all unseen sequences (low false positive rate).
- **Failure Taxonomy:** 100% of catastrophic tracking failures ($HOTA < 0.20$) mapped to identified domain-shift root causes.

#### 6. Required Artifacts
- `docs/m4/M4_GENERALIZATION_AUDIT.md`
- `docs/m4/OPERATIONAL_DEPLOYMENT_GUIDELINES.md`
- `data/experiments/m4_heldout_generalization.json`

#### 7. Dependencies & Risks
- *Dependency:* Completion of M4.1–M4.3.
- *Risk:* Heavy domain shift on low-light night cameras (MOT20-05) causing severe detector failure. Mitigated by defining clear operational envelopes.

#### 8. Exit Conditions
- Formal publication of the Generalization Audit and Operational Guidelines, establishing certified operating conditions for external deployment.

---

## 4. Recommended Execution Order & Milestone Roadmap

To ensure logical dependencies are respected and no work is wasted, M4 workstreams must be executed in the following sequential order:

```
[Phase 1: Foundation]
       │
       ▼
  Workstream M4.1 (Dataset Expansion & Manifests)
       │
       ▼
[Phase 2: Core Perception & Counting]
       │
       ├───────────────────────────────────────────────┐
       ▼                                               ▼
  Workstream M4.2 (Dense Perception & SAHI)       Workstream M4.3 (Hybrid Counting & Validation)
       │                                               │
       └───────────────────────┬───────────────────────┘
                               │
                               ▼
[Phase 3: Semantic Indicators & Dynamics]
                               │
                               ▼
                          Workstream M4.4 (Indicator Ground Truth & Calibration)
                               │
                               ▼
                          Workstream M4.5 (Temporal Robustness & Stress Testing)
                               │
                               ▼
[Phase 4: Generalization & Closeout]
                               │
                               ▼
                          Workstream M4.6 (Multi-Scene Held-Out Generalization)
                               │
                               ▼
                          M4 Acceptance Review & Milestone Closure
```

---

## 5. Milestone M4 Acceptance Gate Standard

Milestone M4 shall achieve final sign-off only when the following criteria are met:

1. **Empirical Superiority:** The hybrid counting engine demonstrates statistically significant error reductions over the frozen M3 baseline (MOT20-02 MAE $\le 3.000$ vs M3 baseline $7.946$).
2. **Corpus Coverage:** All 6 validation workstreams are executed over a minimum corpus of 5 diverse public sequences ($>5,000$ frames).
3. **Zero Test Regressions:** All 798 existing M3 unit/integration tests continue to pass without modification.
4. **Independent Audit Approval:** A formal independent ML auditor verifies that predictions match raw JSON run artifacts, with zero artificial synthetic metrics.
5. **No Unsupported Safety Claims:** All documentation, model cards, and UI components explicitly respect scientific boundaries, with zero claims of crowd-crush or stampede forecasting.

---

**Approved by:** Principal Software Architect & ML Engineering Lead  
**Document Status:** Complete Planning Specification  
**Next Action:** Await user authorization to create branch `feat/m4-real-world-validation`.
