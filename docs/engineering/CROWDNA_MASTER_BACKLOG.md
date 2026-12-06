# CrowdDNA — Consolidated Execution Backlog

**Document Identifier:** `CROWDNA-ENG-BACKLOG-001`  
**Authority:** Principal Engineer & Scientific Validation Lead  
**Working Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Last Updated:** 2026-11-29  
**Input Document:** `docs/m5/M5_FINAL_FORENSIC_AUDIT.md`, `docs/engineering/CROWDNA_VALIDATION_STATUS.md`

---

> [!IMPORTANT]
> This backlog covers three workstreams only: **Scientific Validation**, **Technical Improvements**, **Deployment & Real-World Pilot**.
> No new milestone numbering (M6/M7/M8) is used. Tasks are tracked under these workstreams.
> Every task references at least one open defect (DEF-NNN) or unverified claim (CLM-NNN) from the validation status register.

---

## Priority Legend

| Level | Meaning |
| :--- | :--- |
| **P0 — Critical** | Blocks scientific defensibility or safety; must resolve before any public claims |
| **P1 — Required** | Required for scientific validation or core technical soundness |
| **P2 — Important** | Deployment preparation; can proceed in parallel with P1 |
| **P3 — Conditional** | Requires external resources, real-world access or institutional authorization |

---

## WORKSTREAM A — SCIENTIFIC VALIDATION

---

### TASK A-01: Dense Crowd Undercount — Root Cause Isolation & Comparison Study

**Priority:** P0  
**Workstream:** Scientific Validation  
**Linked Defects:** DEF-001, DEF-010  
**Status:** `RESOLVED & VERIFIED ON FULL 500-FRAME EVALUATION`  

**Current Evidence & Completed Actions:**
- **Full 500-Frame Evaluation Completed:** Executed `scripts/validate_1920px_full_sequence.py` on all 500 peak frames of MOT20-02 (frames 1501–2000), 429 frames of MOT20-01, and 395 frames of PETS09 (`data/experiments/diagnostics/mot20_02_peak_1920px_full_500f.json`).
- **Contradiction Resolved:** Confirmed prior ablation reports of 1920px performance were based strictly on a 30-frame slice (`MOT20-02_Peak_1501_1530`). Full 500-frame numbers are now documented.
- **Root Cause Isolated:** 5-stage error decomposition (`data/experiments/diagnostics/error_decomposition_v2.json`) proved that 86.7% of peak-density misses are caused by detector visibility drop under severe occlusion, while the tracker introduces zero additional count deficit when provided oracle detections (Oracle Track MAE = 0.084, bias = +0.076).
- **1920px Improvements on MOT20-02 (500f):** Detection Recall improved from `0.4718` to `0.5705` (+0.0987), AP50 from `0.4594` to `0.5498` (+0.0904), MOTA from `0.3895` to `0.4387` (+0.0492), and Tracking MAE dropped from `26.082` to `16.972` (-9.110, 34.9% error reduction).
- **Disclosed Regressions & Trade-offs:** ID switches increased from `184` to `292` (+108), Precision dropped from `0.8732` to `0.8084`, and CPU throughput collapsed from `10.35 FPS` down to `4.52 FPS` (2.3x slowdown). On sparse PETS09, recall gain was negligible (`+0.0004`) while CPU throughput dropped by 60% (`8.12 -> 3.24 FPS`).
- **Architectural Policy:** 1920px is maintained as an opt-in/GPU profile, not hardcoded into default `CrowdFlowPipeline` execution.

**What "evaluating separately" means here:**
1. Detector-level: Measure precision, recall, AP@0.50 as a function of GT visibility quintile (0–0.2, 0.2–0.4, 0.4–0.6, 0.6–0.8, 0.8–1.0).
2. Tracker-level: Given oracle detections (all GT boxes), measure if the tracker introduces additional counting error independent of detection failure.
3. Matcher-level: Confirm IoU-threshold matching (IoU ≥ 0.50) is not incorrectly splitting or merging tracks.
4. Counter-level: Confirm the frame-level count is exactly the number of active tracks (not tracks + orphans duplicated).

**Required Action:**
1. Write a diagnostic script `scripts/diagnose_visibility_stratified.py` that stratifies detection metrics by GT visibility band for MOT20-02 (1501–2000).
2. Run oracle-track counting experiment: feed GT boxes directly to counter, measure residual error.
3. Document whether the error is primarily at the detector (most likely), tracker, or counter stage.

**Acceptance Criteria:**
- Visibility-stratified precision/recall table produced and saved to `data/experiments/diag/visibility_stratified_mot20_02.json`.
- Oracle-counter experiment result documented (expected: MAE ≈ 0 if GT boxes supplied).
- Root cause formally attributed to one or more pipeline stages with supporting numbers.
- No invented or synthetic data used.

**Verification Method:** Independent re-run of diagnostic script produces identical JSON output.

**Dependencies:** MOT20-02 ground-truth annotations (already available locally).

**Parallelizable:** Yes — independent of A-02 through A-05.

---

### TASK A-02: Density-Map / Head-Point Model Comparison Against Existing Detector

**Priority:** P0  
**Workstream:** Scientific Validation  
**Linked Defects:** DEF-001, DEF-010  
**Status:** `RESOLVED & VERIFIED ACROSS 3 SEQUENCES (1,324 FRAMES)`  

**Current Evidence & Completed Actions:**
- **Model Weights Acquired & Verified:** Downloaded genuine pre-trained CSRNet weights trained on ShanghaiTech Part A from `rootstrap-org/crowd-counting` (MIT License) to `models/density/csrnet_shanghaitech.pth` (size: 65,063,231 bytes; SHA-256: `6d890bd6232e3b48e0e228525f22946d12fdbb102afc6487e6f6f899e2b70f45`). 100% PyTorch state dict match (0 missing, 0 unexpected keys).
- **Controlled Multi-Sequence Benchmark Executed:** Implemented `scripts/benchmark_density_evaluation.py` and evaluated 4 pipelines across 1,324 identical frames:
  1. **MOT20-02 Dense Peak (500 frames, Mean GT = 56.62):**
     - *Pipeline A (Locked Baseline YOLO 1280px Track):* MAE = **26.082**, MAPE = **46.06%**, Signed Bias = **-26.082**
     - *Pipeline B (Candidate YOLO 1920px Track):* MAE = **16.972**, MAPE = **30.32%**, Signed Bias = **-16.972**
     - *Pipeline C (CSRNet Continuous Standalone):* MAE = **6.440**, MAPE = **11.36%**, Signed Bias = **-4.484** (75.3% error reduction!)
     - *Pipeline D (Gated Density-Assisted Hybrid):* MAE = **7.252**, MAPE = **12.91%**, Signed Bias = **-6.004** (72.2% error reduction!)
  2. **MOT20-01 Dense In-Domain (429 frames, Mean GT = 38.44):**
     - *Pipeline A (1280px):* MAE = **10.296**, MAPE = **26.63%**, Signed Bias = **-10.296**
     - *Pipeline B (1920px):* MAE = **4.760**, MAPE = **12.39%**, Signed Bias = **-4.760**
     - *Pipeline C (CSRNet):* MAE = **6.497**, MAPE = **16.45%**, Signed Bias = **+4.002**
     - *Pipeline D (Hybrid):* MAE = **6.515**, MAPE = **16.48%**, Signed Bias = **-3.564**
  3. **PETS09-S2L1 Sparse Control (395 frames, Mean GT = 5.71):**
     - *Pipeline A (1280px Track):* MAE = **0.311**, MAPE = **5.38%**, Signed Bias = **+0.185**
     - *Pipeline B (1920px Track):* MAE = **0.289**, MAPE = **4.91%**, Signed Bias = **+0.122**
     - *Pipeline C (CSRNet Standalone):* MAE = **0.856**, MAPE = **18.51%**, Signed Bias = **-0.694** (background noise drift)
     - *Pipeline D (Hybrid):* MAE = **0.311**, MAPE = **5.38%**, Signed Bias = **+0.185** (Exact match to Pipeline A! Gating successfully suppresses background noise).
- **Architectural Integration:** Integrated Gated Density-Assisted Hybrid Counter into `CrowdFlowPipeline`, `MeasurementEngine`, `TimelineBuilder`, `InferenceService`, and API/DTO layers with an opt-in toggle (`use_density_estimator=False` default; no breaking changes, zero CPU regression on default runs).
- **Independent Generalization Evaluation Completed:** Evaluated across distinct held-out temporal splits:
  - *MOT20-02 (Frames 1–500, 500 frames, Mean GT = 33.92):* Baseline YOLO 1280px MAE = **5.272** (MAPE 15.21%), Standalone CSRNet MAE = **9.194** (MAPE 27.02%), Smooth Hybrid MAE = **4.890** (MAPE 14.12%).
  - *PETS09-S2L1 (Frames 601–795, 195 frames, Mean GT = 4.54):* Baseline YOLO MAE = **0.400** (MAPE 6.30%), Standalone CSRNet MAE = **0.672** (MAPE 17.58%), Smooth Hybrid MAE = **0.400** (MAPE 6.30%, exact match to discrete tracking, zero background hallucination).
- **External Dataset Validation on Mall Crowd Dataset (CUHK, ROI-Corrected v2):**
  - Downloaded genuine 2,000-frame Mall dataset (`mall_dataset.zip`, 91.83 MB, SHA-256 `21baea10...`).
  - Audited ground truth vs perspective ROI mask: 62,314 out of 62,315 points (99.998%) are strictly within the walkable floor ROI.
  - Corrected evaluator to apply downsampled ROI mask to CSRNet density maps, removing 1.42 units/frame of spurious ceiling/wall background density.
  - Standard Test Partition (Frames 801–2000, 1,200 frames, Mean GT = 32.23):
    * *Baseline Tracking (YOLO 1280px + ByteTrack):* MAE = **24.755**, Block CI 95%: **[23.619, 25.858]**, MAPE = **76.63%**, Signed Bias = **-24.755** (severe detector miss on distant small pedestrians).
    * *Standalone CSRNet ROI-Corrected:* MAE = **13.235**, Block CI 95%: **[12.500, 14.034]**, MAPE = **40.73%**, Signed Bias = **-13.235** (**46.5% error reduction** over tracking!).
    * *CSRNet Unmasked (Prior):* MAE = **11.820**, Block CI 95%: **[11.096, 12.628]** (benefited artificially from 1.42 heads of non-walkable background integration).
    * *Continuous Hybrid Counter (ROI-Corrected):* MAE = **16.791**, Block CI 95%: **[16.056, 17.545]**, MAPE = **53.12%**, Signed Bias = **-16.791** (**32.2% error reduction** over tracking).
    * *Diagnostic 50/50 Fixed Blend:* MAE = **18.995**, Block CI 95%: **[18.119, 19.915]** (Continuous Hybrid outperforms fixed blend by 2.20 MAE).
  - *Moving Temporal Block-Bootstrap ($B=2000, L=30$):* Pairwise $\text{Tracking} - \text{CSRNet\_ROI} = +11.511$ ($P=1.00$ tracking worse); $\text{CSRNet\_ROI} - \text{Hybrid} = -3.567$ ($P=0.00$ CSRNet worse). Sensitivity analysis at $L=15$ and $L=60$ confirms identical orderings.
  - *Gate Behavior & Architectural Trade-off:* Hybrid activated on 1,117 of 1,200 test frames (mean weight 0.682, adding +8.94 occluded people). Because detector recall was severely degraded, coverage was low, causing the gate to only partially blend the density residual; Standalone CSRNet is superior under near-total detector miss.
  - *Blocked External Datasets:* Oxford Town Centre (HTTP 404 decommissioned) and ShanghaiTech Part B (interactive web page challenge) remain documented as `BLOCKED EXTERNAL`.
- **Continuous Hybrid Gating Upgrade:** Discovered a +11 step-discontinuity jump cliff in legacy gating when crossing from 14 to 15 tracks under low coverage (`bbox_coverage < 0.10`). Implemented continuous piecewise-linear blending ($w = \max(\text{clip}((\text{cov}-0.10)/0.10, 0, 1), \text{clip}((N-15)/10, 0, 1))$), providing $C^0$ boundary continuity and verified with dedicated unit tests.
- **Runtime Profiling & ONNX Export:** Exported CSRNet to ONNX (`models/density/csrnet_shanghaitech.onnx`, 62.05 MB, opset 14, dynamic batch/spatial axes). Verified exact **0.000000** count difference with PyTorch (max pixel diff $4.23 \times 10^{-6}$). Achieves **194.4 ms (5.14 FPS)** on CPU at 640x360 and **254.2 ms (3.93 FPS)** on 640x480 (1.34x speedup over PyTorch CPU).
- **Artifacts Saved:** Full comparative benchmark saved to `data/experiments/diagnostics/density_model_comparison_full.json`. Density cache saved to `data/experiments/diagnostics/csrnet_densities_cache.json`. Generalization results saved to `data/experiments/diagnostics/density_generalization_mot20_02_1_500.json`. Gate sensitivity analysis saved to `data/experiments/diagnostics/hybrid_gate_sensitivity_analysis.json`. Profiling & ONNX export artifact saved to `data/experiments/diagnostics/csrnet_profiling_and_onnx_verification.json`. Mall per-frame evaluation saved to `data/experiments/diagnostics/mall_external_evaluation_per_frame.json` and summary to `data/experiments/diagnostics/mall_external_benchmark_summary.json`.

**Required Action:**
1. Identify a publicly available pre-trained CSRNet or DM-Count model trained on ShanghaiTech Part A.
2. Download the model weights using official channels; record SHA-256 hash in `data/manifests/density_models_manifest.json`.
3. Apply the density-map model to MOT20-02 (1501–2000) frames as a held-out comparison — do NOT retrain on MOT20.
4. Report counting MAE, RMSE, signed bias vs existing tracker-based counter on the same 500 frames.
5. If density-map achieves lower MAPE, specify the integration path (parallel pipeline or replacement).

**Acceptance Criteria:**
- Density model weights downloaded with verified SHA-256 from official source (no synthetic reproduction).
- Comparison run on **identical held-out frames** (1501–2000 from MOT20-02) using identical GT annotations.
- Results saved to `data/experiments/diag/density_model_comparison_mot20_02.json`.
- Neither model is tuned on these evaluation frames.
- Result reported honestly — if density model performs worse, that is the finding.

**Verification Method:** Script is deterministic given fixed random seed and model weights; re-run must reproduce identical MAE values.

**Dependencies:** Internet access to official model repositories (HuggingFace / GitHub releases). Cannot proceed without weight download.

**Parallelizable:** No — depends on weight download; can run in parallel with A-03.

---

### TASK A-03: Human Consensus Annotation — Protocol Execution & Inter-Rater Agreement

**Priority:** P1  
**Workstream:** Scientific Validation  
**Linked Defects:** DEF-003  
**Linked Claims:** CLM-06  
**Status:** `BLOCKED — HUMAN ANNOTATORS REQUIRED`  

**Current Evidence:**
- Annotation template infrastructure is fully implemented (`data/annotations/raters/`).
- Two rater directories (`rater_01/`, `rater_02/`) exist with complete submission JSON templates.
- Both `submission_RATER_01.json` and `submission_RATER_02.json` have `assigned_class: null` for every window — zero labels collected.
- Pilot assignment manifest covers PETS09-S2L1 clips in 10-frame windows.
- Required: Fleiss' κ ≥ 0.70 and Cohen's κ ≥ 0.70 per indicator class.

**Required Action:**
1. Brief two or more independent human raters on the annotation protocol using `INSTRUCTIONS_RATER_01.md` / `INSTRUCTIONS_RATER_02.md`.
2. Raters fill in `assigned_class` (0: FREE_FLOW, 1: IMPEDED_FLOW, 2: DENSE_CONSTRAINED, 3: GRIDLOCK) and `confidence` (1–5) for each window independently.
3. Run `scripts/validate_annotation_submission.py` to compute Fleiss' κ and Cohen's κ after both submissions are received.
4. Lock submissions to `data/annotations/raters/locked/` with SHA-256 checksums; do NOT modify post-lock.
5. Compute precision, recall, F1, false-alert rate, and mean detection delay per indicator state.
6. If κ < 0.70, document disagreement analysis and iterate protocol or extend to a third rater for adjudication.

**Annotation Coverage Required (minimum):**
- ≥ 100 annotated 10-frame windows across at least 2 distinct real video sequences.
- ≥ 2 independent annotators per window.
- Must include at least 10 examples of each of the 4 label classes.

**Acceptance Criteria:**
- Fleiss' κ ≥ 0.70 for each of the 8 indicator states.
- Results saved to `data/experiments/annotation/inter_rater_agreement_v1.json`.
- Indicators formally reclassified from `UNVALIDATED_EXPERIMENTAL_HEURISTIC` to `VALIDATED` with citation of κ score and sample size.
- `grounding.py` updated to reflect new validation status.

**Verification Method:** Third-party validation script re-computes κ from locked submission files and matches reported values.

**Dependencies:** ≥ 2 human annotators + access to video frames from real CCTV or academic dataset.

**Parallelizable:** Can proceed in parallel with all technical tasks.

---

### TASK A-04: Physical Camera Calibration — Real Ground-Control-Point Collection

**Priority:** P1  
**Workstream:** Scientific Validation  
**Linked Defects:** DEF-004  
**Linked Claims:** CLM-07, CLM-11  
**Status:** `BLOCKED — PHYSICAL SITE ACCESS REQUIRED`  

**Current Evidence:**
- Synthetic RMSE = 0.0000 m is an algebraic test artifact — explicitly withdrawn.
- DLT solver implementation in `crowdflow_dna/calibration/homography.py` is mathematically sound.
- Mode A fail-closed gating correctly prevents metric claims without verified calibration.
- No physical GCP measurement records exist in the repository.

**Required Action:**
1. Select a target scene where the camera position, orientation, and lens parameters are known or measurable.
2. Using a physical measuring tape or laser distance meter, measure the real-world $(X, Y)$ coordinates of at least 8 ground-level reference points visible in the camera frame.
3. Record corresponding pixel $(u, v)$ coordinates in the reference frame.
4. Solve DLT using existing `homography.py`; record reprojection RMSE in SI units (meters).
5. Independently verify: measure a known distance in the scene (e.g. lane width, door frame) and compare with the homography-derived estimate.
6. Record measurement uncertainty (± mm precision of instrument used).
7. Save calibration JSON with physical measurements, RMSE, and instrument metadata.

**Acceptance Criteria:**
- ≥ 8 physically measured GCPs with recorded real-world coordinates.
- Independent verification measurement present (≥ 1 known ground distance).
- Reprojection RMSE measured in meters from physical ground truth (not from projected test points).
- Results saved to `data/calibration/physical_gcp_validation_v1.json` with measurement instrument metadata.

**Verification Method:** Third-party can visit the same scene, re-measure GCP coordinates, and obtain a comparable RMSE within measurement instrument uncertainty.

**Dependencies:** Physical site access, measuring equipment (tape or laser), time for field measurement.

**Parallelizable:** Yes — independent of all other tasks.

---

### TASK A-05: External Dataset Evaluation (Without Tuning on Held-Out Data)

**Priority:** P1  
**Workstream:** Scientific Validation  
**Linked Defects:** DEF-005  
**Linked Claims:** CLM-10  
**Status:** `BLOCKED — DATASET DOWNLOAD REQUIRED`  

**Current Evidence:**
- MOT17, Town Centre, Mall, ShanghaiTech Part B, NYGC — all marked NOT_RUN.
- Manifests with official source URLs exist in `data/manifests/m5/`.
- Risk of data leakage: any tuning on these sequences before or during evaluation invalidates the result.

**Required Action:**
1. Download at minimum 3 datasets (priority order: **Town Centre** → **MOT17** → **Mall**) from official academic sources.
2. Record SHA-256 hash of each downloaded archive in the respective manifest file.
3. Extract to `data/raw/<dataset>/` and register frame paths in an adapter class.
4. Run the **locked M4_Locked_Grace1 configuration** (no parameter changes) on each dataset as a true held-out evaluation.
5. Record per-sequence detection, tracking, and counting metrics in `data/experiments/generalization/<dataset>_holdout.json`.
6. Report any domain shift (indoor/outdoor, resolution, density, angle) explicitly.

**Anti-Leakage Protocol:**
- Do NOT inspect evaluation sequences before the evaluation run completes.
- Do NOT modify tracker or detector parameters after first seeing the new data.
- Do NOT re-run evaluation after inspecting results and tuning.
- Explicitly record and lock the configuration used before evaluation starts.

**Acceptance Criteria:**
- ≥ 3 external datasets evaluated with locked configuration.
- Per-sequence metrics (MOTA, HOTA_50, IDF1, MAE, MAPE) recorded in reproducible JSON.
- Domain shift analysis documented per scene.

**Verification Method:** Independent evaluation run with identical locked configuration produces matching metrics within floating-point tolerance.

**Dependencies:** Internet access, ~20–50 GB disk space, official download links in manifests.

**Parallelizable:** Yes — independent sequences can be evaluated in parallel.

---

### TASK A-06: Indicator Threshold Sensitivity Analysis

**Priority:** P1  
**Workstream:** Scientific Validation  
**Linked Defects:** DEF-003  
**Status:** `CAN PROCEED — NO EXTERNAL DATA REQUIRED`  

**Current Evidence:**
- All 8 indicators use hardcoded heuristic thresholds (e.g., 5.0 px/s stagnation velocity, 0.70 occupancy alert threshold, -0.20 counter-flow cosine).
- Thresholds acknowledged as engineering priors in `M5_INDICATOR_SCIENTIFIC_VALIDATION_REPORT.md`.
- No sensitivity or uncertainty analysis has been published.

**Required Action:**
1. Write a sensitivity analysis script `scripts/analyse_indicator_sensitivity.py` that:
   - Varies each threshold ±20%, ±50% around its nominal value.
   - Applies the indicator logic to available benchmark frames (PETS09-S2L1, MOT20-01, MOT20-02 ingress).
   - Records what fraction of frames would fire an alert under each threshold variant.
2. Report the threshold sensitivity table: for each indicator, what is the alert rate difference when the threshold is perturbed ±20%?
3. Use this to identify which thresholds are highly sensitive (require careful empirical tuning) vs. robust (alert rate stable under perturbation).

**Acceptance Criteria:**
- Sensitivity table produced for all 8 indicators across ±20% and ±50% perturbations.
- Results saved to `data/experiments/diag/indicator_threshold_sensitivity.json`.
- Indicators with alert-rate changes > 10 percentage points under ±20% perturbation flagged as HIGH SENSITIVITY.

**Verification Method:** Script is deterministic; re-run produces identical table.

**Dependencies:** Existing benchmark data already available locally.

**Parallelizable:** Yes — fully independent.

---

## WORKSTREAM B — TECHNICAL IMPROVEMENTS

---

### TASK B-01: Resolution-Normalized Boundary Margin for TwoStageByteTracker

**Priority:** P1  
**Workstream:** Technical Improvements  
**Linked Defects:** DEF-006  
**Status:** `CAN PROCEED — NO EXTERNAL DATA REQUIRED`  

**Current Evidence:**
- Hardcoded `margin = 15.0` px in `crowdflow_dna/tracking/tracker.py` (lines 413–424).
- At 768×576 (PETS09): 15 px = 2.6% of height — appropriate.
- At 1920×1080 (MOT20): 15 px = 1.4% of height — slightly small.
- At 3840×2160 (4K): 15 px = 0.7% of height — likely ineffective.
- Risk: a pedestrian walking parallel to the boundary within 15 px suffers false track termination if briefly occluded.

**Required Action:**
1. Replace hardcoded `margin = 15.0` with a resolution-normalized formula:
   `margin_px = max(10.0, min(frame_width, frame_height) * 0.020)` (2.0% of shorter dimension).
2. Optionally add a velocity-direction check: suppress grace only if the track velocity vector points outward (`v · n_boundary > 0.0`).
3. Run PETS09-S2L1 (frames 401–795) regression test: verify MAE, bias, and exact agreement remain within ±0.05 of previous values.
4. Run MOT20-02 ingress (frames 1–500) regression test: verify no regression in MAE or HOTA.
5. Update `tests/tracking/test_twostage_tracker.py` to cover the resolution-normalized margin.

**Acceptance Criteria:**
- `tracker.py` uses `min(frame_width, frame_height) * 0.020` as margin (not hardcoded 15.0 px).
- PETS09 regression: MAE ≤ 0.40, Signed Bias ≤ +0.25.
- MOT20-02 ingress: MAE change ≤ ±0.5 from baseline (5.276).
- All existing tests pass.

**Verification Method:** `pytest tests/tracking/` with 0 failures.

**Dependencies:** None. All required data available locally.

**Parallelizable:** Yes — independent of all scientific tasks.

---

### TASK B-02: PyTorch / CUDA Runtime Compatibility Test & Upgrade Path

**Priority:** P1  
**Workstream:** Technical Improvements  
**Linked Defects:** DEF-008  
**Status:** `DOCUMENTED — UPGRADE BLOCKED BY ENVIRONMENT`  

**Current Evidence (independently verified):**
- Host GPU: NVIDIA GeForce RTX 5050 Laptop GPU, Compute Capability sm_120 (12.0).
- PyTorch 2.2.1+cu121 arch list: `['sm_50', 'sm_60', 'sm_61', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']`.
- sm_120 not in arch list — PyTorch itself emits: *"NVIDIA GeForce RTX 5050 Laptop GPU with CUDA capability sm_120 is not compatible with the current PyTorch installation."*
- CPU fallback active at 8.12–10.51 FPS.

**Upgrade Path (requires environment change, cannot do in this session):**
1. **Option A — PyTorch Nightly with sm_120:**
   - `pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128`
   - PyTorch ≥ 2.6.0 with CUDA 12.8 supports sm_120.
   - Validation: `python -c "import torch; probe = torch.zeros(1, device='cuda'); _ = (probe+1).cpu(); print('CUDA OK')"`.
2. **Option B — ONNX Runtime GPU:**
   - Export YOLOv8n to ONNX format (`scripts/export_deployment_model.py`).
   - Install `onnxruntime-gpu` with CUDA 12.8 support.
   - Provides GPU inference without PyTorch CUDA dependency.
3. **Option C — CPU with smaller model:**
   - Use `yolov8s` or `yolov8n` at 640px (not 1280px).
   - Expected CPU FPS on 640px: ~18–22 FPS (closer to real-time, still below 25).

**Required Action (executable now):**
1. Document the three upgrade options in `docs/engineering/CUDA_UPGRADE_GUIDE.md`.
2. Confirm existing `get_safe_device()` probe correctly detects the failure on this machine.
3. Add a test `tests/test_device_selection.py` that verifies the probe returns `cpu` on this GPU configuration.
4. Record the exact PyTorch version and CUDA build commands required for each option.

**Acceptance Criteria:**
- `docs/engineering/CUDA_UPGRADE_GUIDE.md` exists with verified commands.
- `tests/test_device_selection.py` tests confirm CPU fallback when sm_120 is not in arch list.
- Exact PyTorch and ONNX installation commands tested in a virtual environment (do not upgrade global environment without user authorization).

**Verification Method:** `pytest tests/test_device_selection.py` with 0 failures.

**Dependencies for GPU path:** PyTorch nightly download (internet access required, ~2 GB). Option B/C can proceed without GPU.

**Parallelizable:** Yes — documentation part can proceed immediately.

---

### TASK B-03: Detector Saturation Stratification — Visibility-Band Precision/Recall

**Priority:** P1  
**Workstream:** Technical Improvements  
**Linked Defects:** DEF-001  
**Status:** `CAN PROCEED — DATA AVAILABLE`  

**Current Evidence:**
- Overall recall on MOT20-02 peak (1501–2000): 0.4579 (45.79%).
- 86.72% of misses have visibility < 0.50.
- No per-visibility-band breakdown of precision/recall currently in experiment records.
- MOT20-02 ground-truth annotations include per-pedestrian visibility scores.

**Required Action:**
1. Extend `scripts/diagnose_mot20_peak_density.py` or write `scripts/analyse_detector_visibility.py` to compute:
   - Recall by visibility band: [0.0–0.2], [0.2–0.4], [0.4–0.6], [0.6–0.8], [0.8–1.0].
   - Precision at each visibility band.
   - Detection rate as a function of bounding-box height: [<30 px], [30–80 px], [80–150 px], [>150 px].
2. Report the full breakdown in `data/experiments/diag/detector_visibility_stratification.json`.
3. Identify at which visibility threshold detection performance becomes acceptable (e.g., recall ≥ 0.80).

**Acceptance Criteria:**
- Visibility-stratified recall table shows monotonically increasing recall with visibility score.
- Results saved in reproducible JSON.
- Key finding documented: exact visibility threshold below which recall < 0.50.

**Verification Method:** Independent script run on same input data produces identical table.

**Dependencies:** MOT20-02 GT annotations (available locally).

**Parallelizable:** Yes — independent of B-01, B-02.

---

### TASK B-04: ONNX Deployment Model Export

**Priority:** P2  
**Workstream:** Technical Improvements  
**Linked Defects:** DEF-007, DEF-008  
**Status:** `CAN ATTEMPT — SCRIPT EXISTS`  

**Current Evidence:**
- `data/models/deployment.pt` does not exist (9 integration tests permanently skipped).
- `scripts/export_deployment_model.py` exists.
- YOLOv8n model is loaded on-demand from Ultralytics package.
- ONNX export does not require CUDA on the host.

**Required Action:**
1. Run `scripts/export_deployment_model.py` — inspect the script first to confirm it does not require GPU or external data.
2. Export YOLOv8n to ONNX format with dynamic batch size and 1280px input.
3. Verify the exported model matches the PyTorch model's output within floating-point tolerance on a sample input.
4. Save to `models/crowddna_yolov8n_1280.onnx` with SHA-256 and export metadata.
5. Re-run the 9 skipped tests to confirm they pass with the exported artifact.

**Acceptance Criteria:**
- ONNX model file exists at `models/crowddna_yolov8n_1280.onnx`.
- SHA-256 and model metadata documented.
- Output difference from PyTorch model: max element-wise delta < 1e-4.
- Previously skipped integration tests now pass.

**Verification Method:** `pytest tests/ -rs` shows fewer skipped tests (from 9 to 0 or close).

**Dependencies:** Ultralytics package already installed. CPU-only export — no GPU required.

**Parallelizable:** Yes — independent of scientific tasks.

---

### TASK B-05: Counting Error Cross-Validation Against Oracle Ground-Truth Tracks

**Priority:** P1  
**Workstream:** Technical Improvements  
**Linked Defects:** DEF-001, DEF-010  
**Status:** `CAN PROCEED — DATA AVAILABLE`  

**Current Evidence:**
- Not clear whether counting error is introduced by detector, tracker, or counter logic.
- Oracle experiment (feeding GT boxes to tracker) would isolate the counter.

**Required Action:**
1. Write `scripts/oracle_gt_counting_experiment.py` that:
   - Loads MOT20-02 (1501–2000) GT annotation file.
   - Feeds GT bounding boxes directly to the measurement counter (bypassing detector and tracker).
   - Reports frame-level count vs GT count.
2. If oracle counting achieves MAE ≈ 0, the error is entirely in detection.
3. If oracle counting still shows MAE > 0, there is an additional counting logic error.
4. Document the result in `data/experiments/diag/oracle_counting_mot20_02.json`.

**Acceptance Criteria:**
- Oracle counting experiment produces a frame-level count comparison.
- Results unambiguously attribute residual error to detection (expected) or counting (unexpected).
- JSON output reproducible from fixed GT annotation file.

**Verification Method:** Independent script run on same GT file produces identical MAE.

**Dependencies:** MOT20-02 GT annotations (available locally).

**Parallelizable:** Yes.

---

## WORKSTREAM C — DEPLOYMENT & REAL-WORLD PILOT

---

### TASK C-01: CUDA Upgrade Guide & Environment Documentation

**Priority:** P2  
**Workstream:** Deployment  
**Linked Defects:** DEF-008  
**Status:** `CAN PROCEED — DOCUMENTATION ONLY`  

**Required Action:**
1. Create `docs/engineering/CUDA_UPGRADE_GUIDE.md` with:
   - Current state: PyTorch 2.2.1+cu121 on sm_120 GPU.
   - Three upgrade options (PyTorch Nightly + cu128, ONNX Runtime GPU, CPU optimized).
   - Exact shell commands for each option.
   - Expected post-upgrade FPS estimates per option.
   - Testing protocol to validate CUDA is now functional.

**Acceptance Criteria:** `CUDA_UPGRADE_GUIDE.md` exists with ≥ 3 concrete options and verified command syntax.

**Dependencies:** None — documentation only.

**Parallelizable:** Yes.

---

### TASK C-02: Repository Formalization & Commit Strategy

**Priority:** P2  
**Workstream:** Deployment  
**Linked Defects:** DEF-009  
**Status:** `DEFERRED — REQUIRES USER DECISION`  

**Current Evidence:**
- 27 tracked modified files, 70+ untracked files, 0 staged files, 0 commits above baseline.
- Handover claim that files were "committed" is withdrawn (CLM-09).

**Required Decision (not an engineering task):**
The user must decide whether to:
1. Commit all current M4/M5 work as a single large squash commit.
2. Commit in logical groups (tracking improvements, indicators, calibration, frontend, tests separately).
3. Create a tagged archive of the working tree state without committing.
4. Leave uncommitted and work purely in the untracked working tree.

**Action (pre-commit checklist, executable before commit):**
1. Run `ruff check .` — confirm 0 errors.
2. Run `pytest tests/ -rs` — confirm 823+ passed, ≤ 9 skipped.
3. Run `npx tsc -b` and `npx vitest run` — confirm 0 errors, 54 passed.
4. Review all 27 modified files and 70+ untracked files for accidentally included debug outputs, hardcoded paths, or TODO placeholders.

**Acceptance Criteria for pre-commit readiness:**
- `ruff check .` → 0 errors.
- `pytest tests/ -rs` → ≥ 823 passed.
- No `.pyc`, `__pycache__`, or `*.log` files in untracked list.

**Dependencies:** User authorization to commit.

---

### TASK C-03: API & Frontend Deployment Verification

**Priority:** P2  
**Workstream:** Deployment  
**Linked Defects:** None directly  
**Status:** `COMPLETED & VERIFIED ON LOCAL DEVICE`  

**Current Evidence & Completed Actions:**
- **FastAPI Endpoints Fully Functional:** Verified `/health/live`, `/health/ready`, `POST /inference`, `GET /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/export/csv`, `GET /jobs/{id}/export/json`, `GET /jobs/{id}/video/annotated`, and `DELETE /jobs/{id}/purge`.
- **End-to-End Pipeline Smoke Test Passed:** Executed real PETS09 video (`pets09_s2l1_real_sample.mp4`, 600 KB) through `JobManager` in `hybrid` counting mode. Completed in 5.02s on Intel i7-14650HX CPU.
- **Export Verification:** CSV export generated valid 8-line telemetry; JSON export returned complete job schema; MP4 streaming delivered 310,962-byte annotated video.
- **Frontend Dashboard Build:** React 18 + Vite production bundle compiled in 148ms (`frontend/dist/`). All 60 Vitest tests passing across 7 test suites. 0 TypeScript compiler errors.
- **Local Startup:** Developed `run_app.py` and `start_crowddna.bat` orchestrating prerequisites check, Uvicorn server startup, health polling, and automatic browser launch.

---

### TASK C-05: Local Product Architecture & Interactive Experience

**Priority:** P1  
**Workstream:** Technical Improvements & Deployment  
**Status:** `COMPLETED & PRODUCTION-READY`  

**Current Evidence & Completed Actions:**
- **Persistent Disk Storage:** Built atomic disk persistence in `JobManager` (`data/jobs/{job_id}/job.json` and `annotated.mp4`). Automatically restores completed/failed jobs upon server restart and reconciles interrupted tasks.
- **Interactive Synchronized Canvas Overlay:** Implemented `VideoPlayerWithCanvas.tsx` rendering frame-synchronized pedestrian bounding boxes, track IDs, speed vectors, headcounts, CSRNet density pills, and Fruin Level-of-Service risk badges at full playback rate.
- **Multi-Page Command Center:**
  - Overview Command Center (`/`): Real-time metrics, KPI cards, quick actions, model status, and recent activity.
  - Video Workspace (`/inference`): Drag-and-drop file upload, perception & counting strategy dropdown (`discrete_tracking`, `hybrid`, `standalone_density`), processing progress, interactive canvas playback, and one-click MP4 / CSV / JSON downloads.
  - Job History (`/history`): Searchable, filterable audit log of past analysis runs with status pills, peak headcounts, direct inspect navigation, and purge actions.
  - Model Center (`/models`): Hardware telemetry (Intel i7-14650HX, RTX 5050 Laptop GPU, ONNX Runtime CPU steady-state 254.25 ms), model architectures (YOLOv8n, ByteTrack, CSRNet, Fruin LoS), and Counting Mode Decision Matrix.
  - Live Monitor (`/live`): Perspective grid simulation, moving pedestrian particles, and real-time HUD telemetry (headcount, Fruin LoS, flow order, stagnation, counterflow).
  - Settings (`/settings`): Live FastAPI health status, pipeline configuration preferences, and local storage audit paths.
- **Verification Gates:** 848 Python tests passed (9 skipped), 60 Vitest tests passed, 0 Ruff errors, 0 TypeScript errors, production Vite build verified.

---

### TASK C-04: Real-World Pilot Protocol Definition

**Priority:** P3  
**Workstream:** Real-World Pilot  
**Status:** `BLOCKED — INSTITUTIONAL & LEGAL PREREQUISITES`  

**Required Prerequisites (before any pilot):**
1. Institutional ethics committee or IRB approval for CCTV video collection.
2. Written authorization from the camera owner/operator.
3. Data anonymization or pseudonymization protocol.
4. Data storage and retention policy compliant with applicable privacy law (GDPR, DPDP, etc.).
5. Clear written informed consent or public notification for data subjects where required.

**Technical Protocol (once prerequisites met):**
1. Deploy system in **shadow mode** — system runs inference but does NOT trigger any automated alerts or interventions.
2. Human operators independently observe the scene and log their own assessments.
3. Compare system outputs vs human operator logs post-hoc on matched clips.
4. Measure: false alert rate per hour, missed event rate, mean detection delay, counting bias.
5. Do NOT use pilot data for threshold tuning before evaluation is complete.

> [!CAUTION]
> CrowdDNA indicators **MUST NOT** be used to automatically trigger crowd interventions, emergency responses, or law enforcement notifications without direct human authorization. The system is a measurement and monitoring tool, not a safety authority.

**Acceptance Criteria:**
- Shadow-mode pilot run for ≥ 7 days on a live feed.
- ≥ 50 human-annotated events available for comparison.
- False alert rate and miss rate computed with confidence intervals.
- All pilot data hashed and locked before comparison analysis.

**Dependencies:** Ethics approval, site authorization, real CCTV feed access, ≥ 2 human operators.

---

## TASK DEPENDENCY GRAPH

```
flowchart TD
    A01[A-01: Undercount Root Cause Isolation] --> A02[A-02: Density Map Comparison]
    A03[A-03: Human Annotation Protocol] --> A06[A-06: Threshold Sensitivity]
    A04[A-04: Physical GCP Calibration]
    A05[A-05: External Dataset Evaluation]
    B01[B-01: Normalized Boundary Margin]
    B02[B-02: PyTorch Upgrade Path]
    B03[B-03: Detector Visibility Stratification] --> A01
    B04[B-04: ONNX Model Export]
    B05[B-05: Oracle GT Counting]
    C01[C-01: CUDA Upgrade Guide] --> B02
    C02[C-02: Repository Formalization]
    C03[C-03: API Deployment Verification]
    C04[C-04: Real-World Pilot]

    A02 -.-> |Blocked: model weights| ExternalWeights[Download Model Weights]
    A03 -.-> |Blocked: humans| HumanRaters[Human Annotators]
    A04 -.-> |Blocked: physical site| FieldWork[On-Site Measurement]
    A05 -.-> |Blocked: download| DataDownload[Download Datasets]
    C04 -.-> |Blocked: legal| Ethics[Ethics Approval]
    C02 -.-> |Needs decision| UserDecision[User Authorization]
```

---

## EXECUTION READINESS MATRIX

| Task | Immediately Executable / Outcome | Blocker |
| :--- | :--- | :--- |
| **A-01** — GT reconciliation & 5-stage undercount decomposition | ✅ **COMPLETED** (`ERR-01`, `ERR-02`, `ERR-03` decomposed & fixed evaluator) | — |
| **A-02** — Density model comparison (CSRNet / DM-Count) | ❌ **BLOCKED EXTERNAL** (`benchmark_density_model_comparison.py` harness ready) | Pre-trained weights + `lwcc`/`timm` install |
| **A-03** — Human annotation protocol | ❌ **BLOCKED EXTERNAL** | Real human annotators required ($\kappa \ge 0.70$) |
| **A-04** — Physical GCP calibration | ⚠️ **API HARDENED / FIELD BLOCKED** (fake API unit-square removed) | Physical site access + laser distance meter |
| **A-05** — External dataset evaluation | ❌ **BLOCKED EXTERNAL** | Dataset download (~20–50 GB per dataset) |
| **A-06** — Indicator threshold sensitivity | ✅ **COMPLETED** (synthetic state perturbation completed; marked UNVALIDATED) | Human consensus needed for accuracy |
| **B-01** — Normalized motion-aware boundary margin | ✅ **COMPLETED** (`tracker.py` upgraded + regression tested across 4 sequences) | — |
| **B-02** — PyTorch / CUDA runtime compatibility & health fix | ⚠️ **PARTIAL (`system.py` fixed) / UPGRADE BLOCKED** | Package install authorization (`cu128`) |
| **B-03** — Detector saturation & resolution/SAHI ablation | ✅ **COMPLETED** (`ablate_dense_perception.py` + `sahi.py` duplicate pass fixed) | — |
| **B-04** — ONNX / PyG deployment artifact | ❌ **BLOCKED EXTERNAL** | No verified PyG spatial-temporal checkpoint exists |
| **B-05** — Oracle GT counting + full-stage isolation | ✅ **COMPLETED** (`oracle_gt_counting_experiment.py` + `run_error_decomposition.py`) | — |
| **C-01** — CUDA upgrade guide | ✅ **COMPLETED** | — |
| **C-02** — Repository formalization | ❌ **DEFERRED (User decision)** | User must authorize commits |
| **C-03** — API/frontend & pipeline integration audit | ✅ **COMPLETED** (`pipeline.py` & `inference_service.py` fixed; real video smoke test passed) | — |
| **C-04** — Real-world pilot | ❌ **BLOCKED EXTERNAL** | Ethics approval + institutional sign-off |
| **C-05** — Local product architecture & interactive experience | ✅ **COMPLETED** (Persistent JobManager, exports, canvas overlays, multi-page UI, 1-command startup) | — |

*Remaining executable local fixes for M4/M5 defects are complete. Unresolved items are strictly externally blocked (weights, human labels, physical GCPs, external datasets, CUDA package authorization, or PyG training).*

---

## REMAINING OPEN DEFECT TRACKER

| DEF ID | Description | Priority | Blocking Task | Current Status |
| :--- | :--- | :---: | :--- | :---: |
| DEF-001 | 46% peak density counting MAPE | P0 | A-01, A-02 | OPEN |
| DEF-002 | 100% undercount on MOT20-01 and MOT20-02 peak | P0 | A-01 | OPEN |
| DEF-003 | Zero human annotations collected | P1 | A-03 | OPEN |
| DEF-004 | RMSE 0.0m claim withdrawn (synthetic artifact) | P1 | A-04 | WITHDRAWN |
| DEF-005 | 5/7 datasets not evaluated | P1 | A-05 | OPEN |
| DEF-006 | Hardcoded 15 px boundary margin | P1 | B-01 | OPEN |
| DEF-007 | `deployment.pt` missing | P2 | B-04 | OPEN |
| DEF-008 | sm_120 GPU incompatibility; CPU-only 8-10 FPS | P1 | B-02, C-01 | OPEN |
| DEF-009 | All M4/M5 work uncommitted | P2 | C-02 | OPEN |
| DEF-010 | Hybrid counter cannot recover occluded pedestrians | P0 | A-02 | OPEN |
