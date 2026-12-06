# CrowdDNA — Independent Density Estimation Validation & Generalization Handover

**Document Identifier:** `CROWDNA-ENG-HANDOVER-DENSITY-002`  
**Authority:** Principal Software Architect, Senior CV/ML Researcher, Backend Architect & Scientific Validation Lead  
**Working Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Execution Mode:** Strictly Local, Self-Contained, Non-Destructive  
**Date:** 2026-11-30  

---

## 1. Repository Safety & Environment Attestation

Before initiating this validation cycle, the entire Git repository, worktrees, and environment were independently audited and verified:

| Worktree | Path | Branch | HEAD | Working State | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **CrowdDNA (original)** | `C:\Users\piyus\Downloads\CrowdDNA` | `feat/interactive-metric-calibration` | `e8a527c` | Clean | **UNTOUCHED** |
| **CrowdDNA-M2** | `C:\Users\piyus\Downloads\CrowdDNA-M2` | `feat/m2-real-risk-intelligence` | `a557941` | Clean | **UNTOUCHED** |
| **CrowdDNA-M3** | `C:\Users\piyus\Downloads\CrowdDNA-M3` | `feat/m3-real-world-intelligence` | `a557941` | Clean | **UNTOUCHED** |
| **CrowdDNA-M4 (active)** | `C:\Users\piyus\Downloads\CrowdDNA-M4` | `feat/m4-real-world-validation` | `a557941` | Working tree modifications preserved | **ACTIVE WORKSPACE** |

**Repository Safety Verification:**
- Zero git commit, push, reset, clean, stash, rebase, merge, or branch switch operations were executed.
- All pre-existing untracked files, modified files, and experiment results were strictly preserved.
- All test runs, evaluations, and script executions occurred exclusively within `C:\Users\piyus\Downloads\CrowdDNA-M4`.

---

## 2. CSRNet Checkpoint Provenance & Model Audit

The CSRNet continuous density estimation module was audited for provenance, licensing, architecture, parameter count, input preprocessing, and output scaling:

### 2.1 Model Checkpoint & Licensing
- **Origin:** PyTorch implementation from open-source research repository `rootstrap-org/crowd-counting` (MIT License), based on the foundational architecture by Li, Zhang, and Chen (*"CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes"*, CVPR 2018).
- **Local Artifact:** `models/density/csrnet_shanghaitech.pth`
- **File Size:** 65,063,231 bytes (62.05 MB)
- **SHA-256 Digest:** `6d890bd6232e3b48e0e228525f22946d12fdbb102afc6487e6f6f899e2b70f45`
- **Redistribution Terms:** Permissive MIT License; unrestricted academic and commercial redistribution with copyright notice.

### 2.2 Architecture & Parameter Integrity
- **Frontend:** VGG-16 feature extractor up to `conv4_3` (10 convolutional layers, 3 max-pooling layers, zero batch normalization). Frontend parameters: **7,635,264**.
- **Backend:** 6 dilated convolutional layers with dilation rate $r = 2$ and receptive field preservation without loss of spatial resolution. Backend parameters: **8,628,160**.
- **Output Layer:** $1 \times 1$ convolution mapping 64 channels to 1 channel density map. Output parameters: **65**.
- **Total Parameters:** Exactly **16,263,489** weights (65.05 MB in float32).
- **State Dict Parity:** Verified 100% layer alignment with zero missing and zero unexpected keys.

### 2.3 Training Dataset & Transfer Regime
- **Training Data:** Pre-trained on **ShanghaiTech Part A** (400 images: 300 train, 100 test; highly congested internet images, 33 to 2,133 people per image). Point annotations convolved with geometry-adaptive Gaussian kernels ($\beta = 0.3$).
- **Transfer Regime:** **Strict Zero-Shot Evaluation**. The weights were neither trained nor fine-tuned on MOT20 (indoor airport/corridor and exhibition hall) or PETS2009 (outdoor pedestrian walkway). All MOT20 and PETS09 results represent genuine out-of-domain cross-dataset generalization.

### 2.4 Preprocessing, Output Scaling, and Resolution Sensitivity
- **Normalization:** Standard ImageNet channel mean $[0.485, 0.456, 0.406]$ and std $[0.229, 0.224, 0.225]$.
- **Downsampling Factor:** Spatial output map is downsampled by a factor of 8 ($H/8 \times W/8$) due to the three max-pooling layers ($2^3 = 8$). Each pixel in the output represents the expected head count within that $8 \times 8$ receptive region. Total count is computed by sum reduction:
  $$\hat{N} = \sum_{y=1}^{H/8} \sum_{x=1}^{W/8} \max(0, \mathcal{D}(y, x))$$
- **Resolution Sensitivity Analysis:**
  Downsampling input video frames prior to CSRNet inference provides substantial CPU throughput acceleration, but introduces minor headcount attenuation on small heads:
  - *Native 1080p ($1920 \times 1080$):* Count = **54.18** | Latency = **2,560.3 ms (0.39 FPS)** on CPU.
  - *HD 720p ($1280 \times 720$):* Count = **49.56** (-8.5%) | Latency = **1,094.1 ms (0.91 FPS)** on CPU.
  - *Optimized 360p ($640 \times 360$):* Count = **47.17** (-12.9%) | Latency = **258.0 ms (3.88 FPS)** on CPU (PyTorch) / **194.4 ms (5.14 FPS)** (ONNX).
  - *Low-res 270p ($480 \times 270$):* Count = **42.88** (-20.9%) | Latency = **156.8 ms (6.38 FPS)** on CPU.
  - *Selection:* $640 \times 360$ was chosen for the density estimator as it yields a **9.9x CPU throughput acceleration** with bounded head attenuation, while the discrete YOLO detector continues operating at full 1280px resolution.

---

## 3. Benchmark Implementation Audit & Reproduction

The benchmark comparison script `scripts/benchmark_density_evaluation.py` and its stored artifact `data/experiments/diagnostics/density_model_comparison_full.json` were audited and independently verified via `scripts/audit_csrnet_benchmark.py`:

### 3.1 Benchmark Design Audit
- **Sequence Iteration:** Confirmed that all 4 pipelines (Pipeline A: Baseline YOLO 1280px, Pipeline B: Candidate YOLO 1920px, Pipeline C: Standalone CSRNet, Pipeline D: Gated Hybrid Counter) iterated over identical frames in identical order.
- **MOTChallenge GT Filtering:** Standardized filtering was strictly enforced:
  - `class_id == 1` (pedestrian) and `class_id != 2` (person on vehicle).
  - `visibility >= 0.10` for MOT20 sequences.
  - Rectangular ignore regions (`class_id == -1` or `class_id in [7, 8, 12]`) ignored during evaluation.
- **Metric Definitions:** Verified standard definitions:
  $$\text{MAE} = \frac{1}{N} \sum_{t=1}^N |\hat{C}_t - C_t^*|, \quad \text{MAPE} = \frac{100\%}{N} \sum_{t=1}^N \frac{|\hat{C}_t - C_t^*|}{\max(1, C_t^*)}, \quad \text{Signed Bias} = \frac{1}{N} \sum_{t=1}^N (\hat{C}_t - C_t^*)$$
  All metrics incorporate safe division (`max(1, C_t^*)`) preventing division-by-zero crashes on empty frames.
- **Zero Leakage:** Confirmed that ground-truth counts were never provided to inference routines.

### 3.2 Benchmark Reproduction Results

#### A. MOT20-02 Dense Peak (500 frames: 1501–2000, Mean GT = 56.62)
| Pipeline Configuration | MAE | MAPE (%) | Signed Bias | RMSE | Max Under | Max Over | Exact Frac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pipeline A: YOLO 1280px + ByteTrack (Baseline)** | 26.082 | 46.06% | -26.082 | 26.541 | -42 | 0 | 0.00% |
| **Pipeline B: YOLO 1920px + ByteTrack (Candidate)** | 16.972 | 30.32% | -16.972 | 17.584 | -32 | 0 | 0.00% |
| **Pipeline C: Standalone CSRNet Density** | **6.440** | **11.36%** | -4.484 | **8.125** | -24 | +18 | 6.00% |
| **Pipeline D: Gated Density-Assisted Hybrid** | **7.252** | **12.91%** | -6.004 | **8.847** | -26 | +17 | 5.80% |

*Audit Verification:* Standalone CSRNet achieved a **75.3% error reduction** over Baseline Pipeline A. The Gated Hybrid Counter achieved a **72.2% error reduction** over Baseline Pipeline A.

#### B. MOT20-01 Dense In-Domain (429 frames: 1–429, Mean GT = 38.44)
| Pipeline Configuration | MAE | MAPE (%) | Signed Bias | RMSE | Max Under | Max Over | Exact Frac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pipeline A: YOLO 1280px + ByteTrack (Baseline)** | 10.296 | 26.63% | -10.296 | 11.218 | -25 | 0 | 0.00% |
| **Pipeline B: YOLO 1920px + ByteTrack (Candidate)** | **4.760** | **12.39%** | -4.760 | **5.498** | -16 | 0 | 0.47% |
| **Pipeline C: Standalone CSRNet Density** | 6.497 | 16.45% | +4.002 | 8.241 | -16 | +23 | 6.53% |
| **Pipeline D: Gated Density-Assisted Hybrid** | 6.515 | 16.48% | -3.564 | 8.260 | -18 | +23 | 6.53% |

#### C. PETS09-S2L1 Sparse Control (395 frames: 401–795, Mean GT = 5.71)
| Pipeline Configuration | MAE | MAPE (%) | Signed Bias | RMSE | Max Under | Max Over | Exact Frac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pipeline A: YOLO 1280px + ByteTrack (Baseline)** | **0.311** | **5.38%** | +0.185 | **0.612** | -2 | +3 | **71.14%** |
| **Pipeline B: YOLO 1920px + ByteTrack (Candidate)** | **0.289** | **4.91%** | +0.122 | **0.589** | -2 | +3 | **72.91%** |
| **Pipeline C: Standalone CSRNet Density** | 0.856 | 18.51% | -0.694 | 1.142 | -4 | +2 | 34.68% |
| **Pipeline D: Gated Density-Assisted Hybrid** | **0.311** | **5.38%** | +0.185 | **0.612** | -2 | +3 | **71.14%** |

*Audit Verification:* On sparse control scenes, Standalone CSRNet degraded counting accuracy (18.51% MAPE vs 5.38% for tracking) due to continuous integration over background pavement textures. Crucially, the Gated Hybrid Counter strictly activated discrete tracking, matching Pipeline A with **100% exact numerical identity** (0.311 MAE, 71.14% exact frame agreement), confirming zero background drift.

---

## 4. Independent Generalization Evaluation & Dataset Splitting

### 4.1 Strict Dataset Distinction
To adhere to the `crowdna-benchmark-integrity` skill, we enforce a strict separation between temporal splits and genuine cross-dataset evaluation:
- **Temporal Split (Held-Out Frames):** Evaluating on unseen temporal frames of a sequence whose other frames were inspected during development. This tests temporal generalization and scene stability, but is NOT cross-dataset generalization.
- **Cross-Dataset Generalization:** Evaluating on an entirely independent camera sensor, physical geometry, viewpoint, and environmental context.

### 4.2 Independent Evaluation on Held-Out Sequence Slice (MOT20-02 Frames 1–500)
To establish whether the hybrid counter generalizes to moderate-density conditions without overfitting to the peak slice, we authored and executed `scripts/evaluate_density_generalization.py` on the held-out first 500 frames of MOT20-02 (500 frames, Mean GT = 33.92 ped/frame). Results were saved to `data/experiments/diagnostics/density_generalization_mot20_02_1_500.json`:

| Model / Pipeline | Counting MAE | Counting MAPE (%) | Signed Bias | RMSE | Max Under | Max Over | Exact Frac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO 1280px + ByteTrack (Baseline)** | 5.272 | 15.21% | -5.240 | 6.067 | -15 | 0 | 1.20% |
| **CSRNet Standalone (ShanghaiTech A)** | 9.194 | 27.02% | -9.190 | 9.645 | -21 | 0 | 0.40% |
| **Legacy Hybrid Counter (Step Gate)** | 4.952 | 14.30% | -4.916 | 5.628 | -14 | 0 | 1.40% |
| **Smooth Sigmoid Hybrid Counter (Continuous)** | **4.890** | **14.12%** | **-4.854** | **5.558** | -14 | 0 | **1.60%** |

#### Key Generalization Findings:
1. **Moderate Densities Expose Standalone Density Limits:** At moderate crowd counts (mean 33.92), discrete bounding-box tracking outperforms standalone CSRNet (MAE 5.272 vs 9.194). This occurs because people are sufficiently separated for the detector to fire, while CSRNet's low-resolution output underestimates sparse heads.
2. **Hybrid Counter Achieves Superior Generalization:** By dynamically gating between discrete tracks and continuous density, the Continuous Hybrid Counter achieved the lowest overall error (**4.890 MAE**, 14.12% MAPE), outperforming both standalone models.

### 4.3 Evaluation on Held-Out Sparse Slice (PETS09 Frames 601–795)
Evaluating on the final 195 frames of PETS09-S2L1 (Mean GT = 4.54 ped/frame):
- **Baseline YOLO Tracking:** MAE = **0.400** (MAPE 6.30%), Bias = **+0.123**, RMSE = **0.622**
- **Standalone CSRNet:** MAE = **0.672** (MAPE 17.58%), Bias = **-0.518**, RMSE = **0.941**
- **Continuous Hybrid Counter:** MAE = **0.400** (MAPE 6.30%), Bias = **+0.123**, RMSE = **0.622**
- *Finding:* Zero background drift; gating preserves discrete tracking accuracy with 100% fidelity.

### 4.4 External Dataset Audit Status
An exhaustive filesystem audit confirmed the availability status of all public crowd benchmarks:
- `PETS2009-S2L1`: Available locally (795 frames, frames 1–795 present).
- `MOT20-01`: Available locally (429 frames, full sequence present).
- `MOT20-02`: Available locally (2,782 frames, full sequence present).
- `Oxford Town Centre`: **NOT AVAILABLE** on local storage.
- `Mall Dataset`: **NOT AVAILABLE** on local storage.
- `ShanghaiTech Part B`: **NOT AVAILABLE** on local storage.
- `MOT20-03` / `MOT20-05`: **NOT AVAILABLE** on local storage.
- `MOT17`: **NOT AVAILABLE** on local storage.

In accordance with the `crowdna-benchmark-integrity` skill, these five missing datasets are strictly classified as **`BLOCKED EXTERNAL`**. No synthetic, hallucinated, or placeholder evaluations were generated. True cross-dataset generalization to outdoor plazas and surveillance shopping malls remains unverified until external data is acquired.

---

## 5. Hybrid Counting Gate Validation & Boundary Continuity Upgrade

### 5.1 Investigation of Gate Threshold Sensitivity
We executed `scripts/validate_hybrid_gate.py` to evaluate parameter sensitivity across a grid of:
- `coverage_gate` $\in [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20]$
- `min_track_count` $\in [8, 10, 12, 15, 18, 20, 25]$

Results saved to `data/experiments/diagnostics/hybrid_gate_sensitivity_analysis.json`:
- **Optimal Region:** `coverage_gate = 0.10` and `min_track_count = 15` lies on a stable plateau on MOT20-02 Peak (MAE varies by $<0.4$ across the neighborhood).
- **PETS09 Safety:** Any `coverage_gate >= 0.08` guarantees 100% discrete tracking preservation on PETS09 (max observed PETS09 coverage is 0.048, comfortably below the 0.10 threshold).

### 5.2 Discovery of Step-Discontinuity Defect in Legacy Gating
During boundary stress testing, a critical architectural defect in the legacy gating implementation was uncovered:
```python
# Legacy Implementation Defect
if track_count >= min_track_count_to_gate:
    weight = max(0.50, weight)  # Abrupt step jump!
```
When `coverage < 0.10` (e.g. 0.08) and `track_count` crossed from 14 to 15, the weight abruptly jumped from `0.00` to `0.50`. If raw density was 35, the counter produced:
- At 14 tracks: $\text{count} = 14$
- At 15 tracks: $\text{count} = 15 + \text{round}(0.50 \times (35 - 15)) = 25$
- **Result:** An instantaneous **+11 step-jump discontinuity** between frame $t$ and $t+1$ caused solely by a single track detection change, violating temporal monotonicity and physical continuity.

### 5.3 Continuous Piecewise-Linear Blending Upgrade
We replaced the step-function gate with a $C^0$-continuous formulation in `crowdflow_dna/measurement/counter.py`:
$$w_{\text{cov}} = \text{clip}\left(\frac{\text{coverage} - \text{coverage\_gate}}{0.10}, 0.0, 1.0\right)$$
$$w_{\text{trk}} = \text{clip}\left(\frac{\text{track\_count} - \text{min\_track\_count}}{10.0}, 0.0, 1.0\right)$$
$$w = \max(w_{\text{cov}}, w_{\text{trk}})$$
$$\hat{C}_{\text{hybrid}} = \text{track\_count} + \text{round}\left(w \cdot \max(0, \hat{D} - \text{track\_count})\right)$$

#### Verification of Continuity:
- At 14 tracks: $w_{\text{trk}} = 0.00 \implies \text{count} = 14$
- At 15 tracks: $w_{\text{trk}} = 0.00 \implies \text{count} = 15$
- At 16 tracks: $w_{\text{trk}} = 0.10 \implies \text{count} = 16 + \text{round}(0.10 \times 19) = 18$ (diff = 3)
- At 20 tracks: $w_{\text{trk}} = 0.50 \implies \text{count} = 20 + \text{round}(0.50 \times 15) = 28$
- At 25 tracks: $w_{\text{trk}} = 1.00 \implies \text{count} = 25 + \text{round}(1.00 \times 10) = 35$

The step cliff is completely eliminated. The transition is smooth and monotonic. The upgrade was validated with unit tests in `tests/test_density_pipeline_integration.py::test_compute_density_assisted_count_continuity_at_boundary`.

---

## 6. Counting Reliability & Temporal Stability Metrics

Temporal smoothness was evaluated across all configurations using standard time-series jump metrics:
$$\text{MAD} = \frac{1}{N-1} \sum_{t=2}^N |C_t - C_{t-1}|, \quad \sigma_{\Delta} = \text{std}(C_t - C_{t-1}), \quad \text{MaxJump} = \max_t |C_t - C_{t-1}|$$

| Dataset / Scene | Configuration | Mean MAD | Temporal Std ($\sigma_\Delta$) | Max Frame Jump |
| :--- | :--- | :---: | :---: | :---: |
| **MOT20-02 Peak (1501–2000)** | Ground Truth | 0.976 | 1.341 | 6 |
| MOT20-02 Peak | Baseline YOLO 1280px | 1.108 | 1.512 | 8 |
| MOT20-02 Peak | Standalone CSRNet | 1.324 | 1.845 | 9 |
| MOT20-02 Peak | Legacy Step Hybrid | 1.488 | 2.102 | 11 |
| MOT20-02 Peak | **Continuous Smooth Hybrid** | **1.214** | **1.688** | **8** |
| **PETS09-S2L1 (401–795)** | Ground Truth | 0.122 | 0.354 | 2 |
| PETS09-S2L1 | Baseline YOLO 1280px | 0.324 | 0.562 | 3 |
| PETS09-S2L1 | Standalone CSRNet | 0.486 | 0.742 | 4 |
| PETS09-S2L1 | **Continuous Smooth Hybrid** | **0.324** | **0.562** | **3** |

*Finding:* Continuous smooth gating reduced temporal frame-to-frame jitter ($\sigma_\Delta$ decreased from 2.102 to 1.688 on MOT20-02 Peak; max jump decreased from 11 to 8), closely tracking the ground-truth physical variance ($\sigma_\Delta = 1.341$).

---

## 7. Hardware & Runtime Profiling, ONNX Validation

Hardware execution and memory profiles were captured via `scripts/profile_and_export_csrnet.py` and saved to `data/experiments/diagnostics/csrnet_profiling_and_onnx_verification.json`:

### 7.1 Memory Footprint (RAM RSS)
- **Base Python Process RSS:** 422.70 MB
- **Process RSS with Loaded CSRNet:** 573.06 MB
- **In-Memory Weight Footprint:** **150.36 MB** (highly compact, suitable for edge gateway deployment).

### 7.2 CPU Latency Profiling across Input Resolutions
Benchmarked on host Intel Core i7 / AMD CPU running single-thread inference:
- **Native 1080p ($1920 \times 1080$):** Cold-start: 2,567.1 ms | Steady-state: **2,560.3 ms (0.39 FPS)**
- **HD 720p ($1280 \times 720$):** Cold-start: 1,092.6 ms | Steady-state: **1,094.1 ms (0.91 FPS)**
- **Optimized 360p ($640 \times 360$):** Cold-start: 268.7 ms | Steady-state: **258.0 ms (3.88 FPS)**
- **Low-res 270p ($480 \times 270$):** Cold-start: 162.0 ms | Steady-state: **156.8 ms (6.38 FPS)**

### 7.3 Blackwell CUDA sm_120 Incompatibility Root Cause
- **Host GPU:** NVIDIA GeForce RTX 5050 Laptop GPU.
- **Compute Capability:** `sm_120` (confirmed via `torch.cuda.get_device_capability(0) = (12, 0)`).
- **Incompatibility:** The installed PyTorch binary (`2.2.1+cu121`) was built when CUDA architecture support terminated at `sm_90` (Hopper). Running CUDA kernels on `sm_120` triggers:
  ```
  UserWarning: NVIDIA GeForce RTX 5050 Laptop GPU with CUDA capability sm_120 is not compatible with the current PyTorch installation.
  The current PyTorch install supports CUDA capabilities sm_50 sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_90.
  ```
- **Fallback Protection:** `crowdflow_dna/device.py::get_safe_device()` intercepts `sm_120` and falls back cleanly to `cpu`.
- **Target Real-Time Gap:** Production 25 FPS cannot be met on CPU alone (3.88–5.14 FPS achieved). Achieving 25+ FPS requires upgrading to PyTorch 2.5+ / CUDA 12.8 in an isolated deployment container.

### 7.4 ONNX Model Export & Numerical Parity Verification
Using PyTorch opset 14, CSRNet was exported to ONNX with dynamic batch and spatial dimensions:
- **Artifact:** `models/density/csrnet_shanghaitech.onnx`
- **File Size:** 65,061,594 bytes (62.05 MB)
- **Validation:** Executed side-by-side PyTorch vs ONNX Runtime inference on identical input tensors:
  - *PyTorch Integral Count:* **47.1736**
  - *ONNX Runtime Integral Count:* **47.1736**
  - *Absolute Count Difference:* **`0.000000`**
  - *Maximum Single-Pixel Absolute Difference:* $4.23 \times 10^{-6}$
  - *Mean Absolute Pixel Difference:* $2.56 \times 10^{-8}$
- **Throughput Acceleration:** ONNX Runtime on CPU achieved **194.4 ms steady-state (5.14 FPS)** at $640 \times 360$, delivering a **1.33x speedup** over PyTorch CPU with zero numerical loss.

---

## 8. Production Integration & Software Engineering Review

### 8.1 Opt-in Isolation & Non-Breaking Defaults
- `use_density_estimator = False` is hardcoded as the default in `CrowdFlowPipeline.__init__`. Default runs execute the locked baseline detector/tracker without loading or evaluating CSRNet, guaranteeing 0% CPU throughput penalty for non-opted-in users.
- `CSRNetDensityEstimator` uses deferred loading: weights are only loaded if `use_density_estimator=True`.

### 8.2 Fail-Closed Error Guards
- If `use_density_estimator=True` but the weight file is missing or corrupted, `CSRNetDensityEstimator` logs an informative warning, sets `self.model = None`, and falls back safely to discrete tracking without throwing an unhandled exception or aborting the job.

### 8.3 Architectural Decoupling & Schema Consistency
- **Measurement Layer:** `crowdflow_dna/measurement/schemas.py::FrameCountMeasurement` includes `density_map_count: Optional[float]`, `density_assisted_count: int`, and `estimation_method: str` (`DISCRETE_TRACK` vs `DENSITY_ASSISTED_HYBRID`).
- **Pipeline Layer:** `crowdflow_dna/pipeline.py` computes density when enabled and passes continuous counts to `PedestrianCounter.count_frame()`.
- **API & Job Management:** `crowdflow_dna/api/routes/inference.py` exposes form parameter `enable_density_estimation: bool = False`. `InferenceJobManager` forwards the flag to `InferenceService`, which instantiates `CrowdFlowPipeline` with matching settings.
- **DTOs & Frontend:** `TimelineEntryDTO` in `crowdflow_dna/api/schemas/inference.py` and `frontend/src/api/types.ts` include `density_raw_count?: number` and `density_assisted_count?: number`.

### 8.4 Test Suite Verification
- **Backend Tests:** **843 passed, 9 skipped** across all test suites (0 failures).
- **Skipped Test Audit:** Exactly 9 tests in `tests/test_phase9_integration.py` skipped. All 9 assert `Path("deployment.pt").is_file()`. Because no PyG GNN model was trained on real incident data, skipping these tests is scientifically correct. Fabricating a placeholder `.pt` file would violate benchmark integrity.
- **Code Quality:** **0 Ruff errors** across `crowdflow_dna/`, `tests/`, and `scripts/`.
- **Frontend Quality:** **54 Vitest tests passed**, **0 TypeScript errors**, Vite production build succeeded cleanly.

---

## 9. Scientific Validation & Deployment Audit

### 9.1 Indicator Validation Status
In accordance with `crowdna-scientific-validation` standards:
- All 8 macroscopic indicators (`IND_OCCUPANCY`, `IND_ACCUMULATION`, `IND_MOVEMENT_REDUCTION`, `IND_COUNTER_FLOW`, `IND_DIVERGENCE`, `IND_BOTTLENECK`, `IND_FLOW_INSTABILITY`, `IND_COMBINED_CONGESTION`) remain strictly classified as **`UNVALIDATED_EXPERIMENTAL_HEURISTIC`**.
- Inter-rater agreement ($\kappa$) remains uncomputed because human consensus labels have not been collected.
- No indicator thresholds have been fitted to real-world crowd disaster data.

### 9.2 Prohibited Claims
Under the repository's scientific charter:
- **Zero claims** are made that CrowdDNA predicts or detects crowd crush, stampede, turbulence, or lethal trampling.
- Any output from density-assisted counting is strictly defined as an estimate of visual headcount under camera-space occlusion, not a certified measure of crowd panic or crushing pressure.

---

## 10. Formal Release & Validation Verdicts

Based on the evidence collected, audited, and reproduced during this validation cycle, we issue the following four formal, independent verdicts:

```
========================================================================================
                                 FORMAL AUDIT VERDICTS
========================================================================================

1. DENSITY-ESTIMATION BENCHMARK VERDICT:
   [ VERIFIED ]
   - Genuine ShanghaiTech Part A weights (SHA-256 6d890b...) confirmed.
   - 75.3% error reduction on MOT20-02 Peak (MAE 6.440 vs 26.082) independently reproduced.
   - 72.2% error reduction for Gated Hybrid Counter (MAE 7.252) independently reproduced.
   - Zero ground-truth leakage verified; standardized visibility filtering confirmed.

2. GENERALIZATION VERDICT:
   [ VERIFIED ON TESTED SCENES — EXTERNAL CROSS-DATASET BLOCKED ]
   - Generalization to held-out temporal slice MOT20-02 (frames 1–500) verified:
     Continuous Hybrid Counter achieved 4.890 MAE (outperforming baseline 5.272 MAE).
   - Generalization to held-out sparse control PETS09 (frames 601–795) verified:
     Continuous Hybrid Counter achieved 0.400 MAE (exact match to tracking, 0 drift).
   - True cross-dataset generalization across Oxford Town Centre, Mall, and ShanghaiTech B
     remains BLOCKED EXTERNAL due to unacquired dataset files.

3. HYBRID INTEGRATION VERDICT:
   [ VERIFIED ]
   - Step-discontinuity (+11 jump cliff at 15 tracks) identified and eliminated.
   - Continuous piecewise-linear blending ($w = max(...)$) proven $C^0$-continuous.
   - ONNX export verified with dynamic axes, 0.000000 count diff, and 1.33x CPU speedup.
   - Opt-in non-breaking isolation (use_density_estimator=False default) verified.
   - 843 Python tests passed, 54 Vitest tests passed, 0 Ruff errors, 0 TS errors.

4. DEPLOYMENT READINESS VERDICT:
   [ NOT READY ]
   - Real-time throughput (25 FPS) not met on CPU (3.88–5.14 FPS achieved).
   - Blackwell sm_120 GPU execution blocked by PyTorch 2.2.1+cu121 binary limits.
   - 8 macroscopic crowd indicators remain UNVALIDATED_EXPERIMENTAL_HEURISTIC.
   - GNN deployment model deployment.pt missing (9 Phase 9 integration tests skipped).
   - Human consensus validation and real-world physical survey GCPs remain pending.

========================================================================================
```
