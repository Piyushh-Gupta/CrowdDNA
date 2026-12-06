# CrowdDNA Milestone M4 — Master Plan & Execution Framework

**Document ID:** `M4-MASTER-PLAN-002` (M4 Execution Sync)  
**Date:** November 29, 2026  
**Status:** ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Baseline HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  

---

## 1. Mission Statement

Milestone M4 transitions CrowdDNA from an engineering-complete baseline to a scientifically defensible, empirically validated, and domain-generalizable crowd intelligence system.

Milestone M4 prioritizes:
- **Measurable empirical improvement** over speculative architectural complexity.
- **Reproducible evaluation protocols** over single-number claims.
- **Honest failure reporting** over optimistic benchmarks.
- **Strict adherence to physical boundaries** over marketing terminology (no claims of "crowd-crush" or "stampede" forecasting).

---

## 2. Milestone Phasing & Sequential Workstreams

Development proceeds in strict sequential phases. Each workstream must pass its quantitative acceptance gate before downstream work begins:

```
Phase 0: Workspace Setup & Historical Discrepancy Audit  [COMPLETED]
   │
   ▼
Phase 1 (M4.1): Dataset Expansion & Provenance Register   [IN PROGRESS]
   │
   ▼
Phase 2 (M4.2): Dense-Crowd Perception & Small-Object Recall
   │
   ▼
Phase 3 (M4.3): Real-World Counting & Measurement Validation
   │
   ▼
Phase 4 (M4.4): Interpretable Indicator Scientific Grounding
   │
   ▼
Phase 5 (M4.5): Temporal Robustness & Alert Stability
   │
   ▼
Phase 6 (M4.6): Cross-Dataset & Cross-Camera Generalization
   │
   ▼
Phase 7: Independent Acceptance Audit & Milestone Closure
```

---

## 3. Discrepancy Forensic Log

The forensic investigation of historical M3 reports established the following root causes:

1. **695 vs 455 ID Switches on MOT20-02:**
   - *Report 1 (`M3_3_HELDOUT_EVALUATION_REPORT.md`):* Recorded **695 ID switches** across all **2,782 frames** of MOT20-02 using the Two-Stage Kalman ByteTracker (250 ID switches / 1,000 frames).
   - *Report 2 (`benchmark_results.json` & `M3_ACCEPTANCE_BASELINE.md`):* Recorded **455 ID switches** across only the first **500 frames** (Segment 1, Ingress) using the baseline Hungarian-IoU tracker (910 ID switches / 1,000 frames).
   - *Resolution:* Discrepancy resolved. The two figures reflect different frame counts (2,782 vs 500) and different tracker algorithms.
2. **MOT20-02 Evaluation Subsets:**
   - Early M3.3 research evaluated all 2,782 frames.
   - Final M3.4 and acceptance audits restricted evaluation to frames 1–500 (Ingress window) to ensure deterministic execution within CPU memory and timeout limits on 1080p footage.
3. **Inference Latency Variations:**
   - 19.94 FPS (50.14 ms/frame): Ultralytics YOLOv8n @ 640px on 768x576 frames on CPU.
   - 8.3–10.9 FPS (92–120 ms/frame): Batched ($B=16$) 1280px inference on 1080p frames on CPU.
   - 4.2–5.4 FPS (185–240 ms/frame): Unbatched single-frame 1280px inference on 1080p frames on CPU.
4. **PyTorch Version Discrepancy:**
   - `docs/LOCAL_VALIDATION_BASELINE.md` erroneously documented `PyTorch: 2.11.0+cu128`.
   - Host environment confirmed: **Python 3.11.0, PyTorch 2.2.1+cu121**.
   - NVIDIA RTX 5050 Laptop GPU has Compute Capability 12.0 (`sm_120`), which is not compiled into PyTorch 2.2.1 (supports up to `sm_90`). PyTorch safely falls back to multi-threaded CPU execution.

---

## 4. Workstream Summary & Objectives

### M4.1 — Dataset Expansion & Provenance
- Register and ingest Oxford Town Centre, Mall Dataset, MOT17, and ShanghaiTech Part B.
- Implement SHA-256 integrity verification, sequence-level manifests, and leakage-free data partitions.

### M4.2 — Dense-Crowd Perception & Tracking
- Evaluate multi-scale / sliced inference (SAHI) for small, distant pedestrians.
- Enhance Kalman observation noise covariance and association windows to mitigate occlusion drops.
- Target: Recall $\ge 50\%$ on MOT20-02 (up from $33.0\%$) and HOTA_50 $\ge 0.380$ (up from $0.289$).

### M4.3 — Counting & Measurement Validation
- Implement hybrid density-aware count estimation combining active tracklets and calibrated detection counts.
- Eliminate the one-sided negative counting bias on MOT20-02 (reduce MAE from $7.946$ to $\le 3.000$).
- Validate continuous counting on Mall Dataset (MAE $\le 2.50$).

### M4.4 — Interpretable Indicator Scientific Grounding
- Establish independent consensus ground-truth annotations for crowd stagnation, accumulation, and counter-flow.
- Generate empirical PR and ROC curves for all 8 indicators.
- Explicitly mark indicators lacking ground-truth validation as experimental heuristics.

### M4.5 — Temporal Robustness & Alert Stability
- Test resilience against dropped frames (5%–30%), burst packet loss, and detector flicker.
- Formulate and measure Alert Switch Rate (ASR) to eliminate alert chatter.

### M4.6 — Cross-Dataset & Cross-Camera Generalization
- Execute blind evaluation on held-out test sequences (Oxford Town Centre, MOT20-03/05, ShanghaiTech Part B).
- Publish a formal Generalization Audit and Operational Deployment Guide.

---

## 5. Architectural Invariants

The following architectural invariants from M3 are preserved:
1. `crowdflow_dna/calibration/` remains the canonical modular planar homography package.
2. `crowdflow_dna/evaluation/perception.py` remains the ground-truth Hungarian bipartite evaluator.
3. `InferenceResultDTO` and REST endpoints maintain full backward compatibility.
4. React dashboard renders authentic indicators with explicit `INSUFFICIENT_DATA` and `CALIBRATION_REQUIRED` states.
