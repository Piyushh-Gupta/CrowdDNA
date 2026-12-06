# Milestone M3 — Master Scientific Validation & Implementation Plan

## 1. Executive Summary & Governance

Milestone M2 established an operational macroscopic scene-level prediction pipeline using a synthetic heuristic-distillation baseline (Random Forest) with a guaranteed physics rule fallback (Fruin LOS). Milestone M3 is the **Scientific Grounding & Empirical Real-World Validation Milestone**.

Its objective is to establish an independently verified, leak-free, and calibrated evaluation pipeline using real-world surveillance video datasets, validating physical metric measurements, executing an empirical baseline-vs-deep-learning tournament, and establishing cross-camera generalizability.

> [!IMPORTANT]
> **Stage-Gated Execution Framework**:
> To prevent premature implementation on inadequate data, Milestone M3 is structured into **six explicit sequential stage gates (M3.0 through M3.5)**. No stage may proceed until its predecessor satisfies all mandatory acceptance criteria.

---

## 2. Milestone Stage Gates & Exit Criteria

```mermaid
flowchart TD
    M30["Stage Gate M3.0:
    Dataset Access & Feasibility
    (PETS 2009, MOT20, NYGC)"] --> Check0{"Gate 0 Approved?"}
    Check0 -- "Yes" --> M31["Stage Gate M3.1:
    Annotation Pilot & Ground-Truth Protocol"]
    Check0 -- "No: Data Access Blocked" --> Halt0["HALT / Pivot Datasets"]

    M31 --> Check1{"Gate 1 Approved (κ >= 0.75)?"}
    Check1 -- "Yes" --> M32["Stage Gate M3.2:
    Camera Calibration & Metric Validation"]
    Check1 -- "No: Unreliable Labels" --> Revise1["Refine Guidelines & Re-annotate"]

    M32 --> Check2{"Gate 2 Approved (Reproj <= 0.15m)?"}
    Check2 -- "Yes" --> M33["Stage Gate M3.3:
    Conventional ML Baselines (RF, XGB)"]
    Check2 -- "No: Metric Scaling Inaccurate" --> CalibHalt["Restrict Pipeline to Pixel Proxies"]

    M33 --> Check3{"Gate 3 Approved?"}
    Check3 -- "Yes: Data Supports Deep Models" --> M34["Stage Gate M3.4 (CONDITIONAL):
    Spatiotemporal Deep Learning (GATv2 / TCN)"]
    Check3 -- "Yes: Deep Learning Infeasible" --> Skip34["Bypass M3.4: Certify Tree Ensemble"]
    
    M34 --> M35["Stage Gate M3.5:
    Independent Evaluation & Integration"]
    Skip34 --> M35
```

---

### Stage Gate M3.0: Dataset Access & Feasibility
- **Inputs**: Official dataset archives and academic agreements (PETS 2009, MOT20, Grand Central Terminal NYGC).
- **Deliverables**:
  - `scripts/download_pets2009.py` and `scripts/download_mot20.py` with SHA-256 archive verification.
  - Standardized dataset loaders (`crowdflow_dna/dataset/loaders/`).
  - Dataset compliance audit confirming licensing terms (CC BY-NC-SA 3.0 for MOT20, University of Reading research terms for PETS 2009).
- **Dependencies**: Academic access approval from CUHK MMLab for Grand Central trajectories.
- **Acceptance Criteria**:
  - All dataset archives downloaded and verified via automated checksums into local user cache (`~/.crowddna/datasets/`). Zero raw media files committed to Git.
  - Loaders successfully parse at least 1,000 frames of each dataset into standardized `FrameAnnotation` objects.
- **Failure Conditions**: Rejection or indefinite delay of academic agreements; corrupted or inaccessible archives.
- **Gate Decision**: If primary dataset access fails, Workstream 1 must pivot to pre-approved secondary fallbacks (Town Centre, Mall Dataset) before Gate M3.1 begins.

---

### Stage Gate M3.1: Annotation Pilot & Ground-Truth Protocol
- **Inputs**: Standardized video frames from Gate M3.0; `docs/m3/ANNOTATION_AND_GROUND_TRUTH_PROTOCOL.md`.
- **Deliverables**:
  - Gold-standard annotated ground-truth test split ($N \ge 1,000$ temporal windows, $W=10$).
  - Annotation ledger recording start/end change-points for flow breakdown episodes.
  - Inter-annotator reliability audit report.
- **Dependencies**: Gate M3.0 approval.
- **Acceptance Criteria**:
  - Multi-annotator independent agreement achieves Cohen's $\kappa \ge 0.75$ and Fleiss' $\kappa_{\text{multi}} \ge 0.70$ on 3-class flow regimes.
  - All ambiguous scenes resolved by the Expert Adjudication Board with documented rationale.
  - Class 6 (Dangerous Compression) strictly verified by external incident records (or omitted if uncorroborated).
- **Failure Conditions**: $\kappa < 0.70$ indicating annotators cannot reliably distinguish voluntary pausing from flow breakdown.
- **Gate Decision**: If agreement criteria fail, annotation guidelines must be revised and re-piloted. Gate M3.2 cannot proceed with ambiguous ground truth.

---

### Stage Gate M3.2: Measurement & Calibration Validation
- **Inputs**: PETS 2009 surveyed ground markers and camera parameters; `docs/m3/CAMERA_CALIBRATION_AND_MEASUREMENT_PROTOCOL.md`.
- **Deliverables**:
  - `crowdflow_dna/calibration/homography.py` (DLT solver using bottom-center feet points).
  - Calibration test suite (`tests/test_calibration_geometry.py`).
  - Empirical calibration error report across multiple camera viewpoints.
- **Dependencies**: Gate M3.0 approval.
- **Acceptance Criteria**:
  - Reprojection residual on PETS 2009 ground fiducials meets experimental design target $\epsilon_{\text{reproj}} \le 0.15\text{ m}$.
  - Ground-plane velocity estimation on calibrated trajectories achieves mean error $\le 0.10\text{ m/s}$ relative to 3D world coordinates.
- **Failure Conditions**: Feet-point localization jitter produces catastrophic velocity variance ($> 0.50\text{ m/s}$).
- **Gate Decision**: If metric calibration fails to stabilize, physical metrics ($\text{ped/m}^2$, $\text{m/s}$) shall be flagged as uncalibrated, and the pipeline restricted to pedestrian count proxies.

---

### Stage Gate M3.3: Conventional ML Baselines
- **Inputs**: Annotated ground-truth splits from M3.1; 12D engineered features from M3.2.
- **Deliverables**:
  - `crowdflow_dna/model/baseline_ml.py` (Random Forest).
  - `crowdflow_dna/model/xgboost_ml.py` (XGBoost / LightGBM gradient boosted trees).
  - Leak-free camera-grouped cross-validation pipeline (`training/train_tournament.py`).
  - Temperature scaling probability calibration module (`training/calibrate_probabilities.py`).
- **Dependencies**: Gates M3.1 and M3.2 approval.
- **Acceptance Criteria**:
  - Zero leakage across camera partitions; scalers fitted strictly on training folds.
  - Tree ensembles achieve candidate target $\text{Macro F1} \ge 0.85$ and $\text{Recall}_{\text{severe}} \ge 90.0\%$ on in-domain validation.
  - Single-window inference latency on CPU $\le 2.0\text{ ms}$.
- **Failure Conditions**: Baseline models fail to outperform simple Fruin rules or show massive camera-transfer collapse ($\Delta F1 > 20\%$).
- **Gate Decision**: Successful baselines establish the performance floor that deep models must beat.

---

### Stage Gate M3.4 (CONDITIONAL): Spatiotemporal Deep Learning Experiments
- **Status**: **CONDITIONAL & NON-MANDATORY**. Executed if and only if Gate M3.3 establishes that feature-engineered tree models leave significant temporal variance unexplained and sufficient real trajectory volume ($> 20,000$ windows) is available.
- **Inputs**: Formatted PyG proximity graphs ($r \le 2.0\text{ m}$) across $W=10$ frames; baseline results from M3.3.
- **Deliverables**:
  - `crowdflow_dna/model/gat_model.py` (GATv2 + GRU) and `temporal_tcn.py` (TCN).
  - Multi-camera cross-validation training logs with Focal Loss.
  - Statistical significance tournament report (McNemar's test on keyframes + block bootstrapping).
- **Dependencies**: Gate M3.3 completion and trajectory volume threshold satisfied.
- **Acceptance Criteria**:
  - Deep architecture demonstrates statistically significant improvement ($p < 0.01$) over the best tree ensemble on unseen held-out test cameras.
  - Inference latency meets budget ($\le 15.0\text{ ms}$ on CPU, $\le 30.0\text{ ms}$ on edge).
- **Failure Conditions**: Deep model fails to beat tree ensemble; deep model overfits on camera-specific visual artifacts; inference latency exceeds budget.
- **Gate Decision**: If deep learning fails to beat tree ensembles, **Gate M3.4 is bypassed**, and the tree ensemble from M3.3 is certified as the production model. Deep learning is never forced into production without empirical justification.

---

### Stage Gate M3.5: Independent Evaluation & Pipeline Integration
- **Inputs**: Certified winning model from M3.3 or M3.4; full test video corpus.
- **Deliverables**:
  - Production model integrated into `InferenceRuntime` with automatic Tier 1 Fruin rule fallback.
  - Authoritative validation report (`docs/m3/M3_VALIDATION_REPORT.md`) reporting per-camera metrics and confidence intervals.
  - 100% passing automated test suite (backend pytest + frontend vitest).
- **Dependencies**: Approval of M3.3 and M3.4 (or bypass of M3.4).
- **Acceptance Criteria**:
  - Complete backend test suite passes ($100\%$).
  - Full frontend test suite passes ($100\%$).
  - Intra-sequence temporal flicker rate $\le 3.0\%$.
  - Separate reporting of synthetic vs. real-world benchmark metrics.
- **Failure Conditions**: Any regression on API contracts, test failures, or undocumented technical debt.

---

## 3. Dependency-Based Execution Timeline (12–20 Weeks Planning Range)

Rather than committing to an unrealistic fixed 8-week schedule, Milestone M3 adopts a **realistic dependency-based planning range of 12 to 20 weeks** for a 2–3 developer team ($\approx 30\text{+ hrs/week}$ primary capacity):

```mermaid
gantt
    title M3 Dependency-Based Milestone Schedule (12 to 20 Weeks)
    dateFormat  YYYY-MM-DD
    section Stage Gate M3.0
    Dataset Ingestion & Loader Engineering   :done, m30, 2026-11-17, 21d
    section Stage Gate M3.1
    Annotation Campaign & Consensus Protocol :m31, after m30, 28d
    section Stage Gate M3.2
    Camera Calibration & Homography Engine   :m32, after m30, 21d
    section Stage Gate M3.3
    Tree Ensemble Baseline Tournament        :m33, after m31, 21d
    section Stage Gate M3.4 (Conditional)
    Deep Learning Exploration (TCN / GATv2)  :m34, after m33, 28d
    section Stage Gate M3.5
    System Integration & Authoritative Report:m35, after m34, 14d
```

### Risk Factors That Could Extend the Timeline Toward 20 Weeks
1. **Academic Data Licensing Delays (CUHK MMLab)**: Formal access agreements can require 3–6 weeks of institutional processing.
2. **Annotation Adjudication Bottlenecks**: Resolving borderline flow state transitions through expert consensus requires careful multi-pass review.
3. **Camera Non-Planarity in Real CCTV**: Vanishing point and homography tuning on real municipal cameras frequently encounters lens distortion and non-flat pavement.
4. **Deep Model Convergence Bottlenecks**: Training GATv2 architectures on sparse graph streams often requires extensive learning-rate scheduling and regularization tuning.

---

## 4. Definition of Done (DoD)

Milestone M3 shall **not** be declared complete until every criterion below is verified:

1. **Real-World Data Ingested**: PETS 2009, MOT20, and NYGC (or approved fallback) ingested via automated loaders with SHA-256 verification. Zero raw media in Git.
2. **Documented Non-Circular Ground Truth**: $\ge 1,000$ temporal windows annotated under observable behavioral guidelines with inter-annotator agreement Cohen's $\kappa \ge 0.75$.
3. **Verified Camera Calibration**: `MetricCalibrator` homography achieves reprojection error $\le 0.15\text{ m}$ on surveyed ground fiducials.
4. **Leak-Free Partitioning**: Zero camera or temporal overlap between train, validation, and test splits. Scalers fitted strictly on training data.
5. **Separated Synthetic vs. Real Results**: Synthetic simulation results and real-world video benchmark results are reported in strictly separate documentation tables.
6. **Empirical Parsimony Enforced**: Deep learning is deployed only if it statistically significantly outperforms tree ensembles ($p < 0.01$). Otherwise, Tier 2 tree ensemble is certified.
7. **Operational Stability**: Temporal flicker rate $\le 3.0\%$ within continuous sequences; inference latency meets budget ($\le 15.0\text{ ms}$ on CPU).
8. **Automated Quality Gates**: 100% backend pytest pass; 100% frontend vitest pass; Ruff 0 errors; TypeScript 0 errors.

> [!WARNING]
> **Blocker Clause**:
> If access to real-world ground-truth datasets is delayed, the corresponding validation objectives shall be explicitly marked as **BLOCKED IN DOCUMENTATION**, and the milestone shall not be falsely declared complete.
