# CrowdDNA Milestone M5 — Phase 0 Independent Acceptance Audit

**Audit Report ID:** `M5-PHASE0-AUDIT-001`  
**Date:** November 29, 2026  
**Auditor:** Independent Principal CV/ML Software Architect & Scientific Validation Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Base HEAD:** `a55794114746f1366b456281db47735815a5368e`  
**Overall Verdict:** **`M4 ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL`**

---

## 1. Executive Audit Summary

An adversarial, source-level and execution-level audit was conducted across the codebase, experiment artifacts, scripts, and test suites in `CrowdDNA-M4`. 

### Key Audit Findings
1. **Reported Engineering Gates Verified:** Full test suites pass cleanly across both backend (`823 passed, 9 skipped` in `35.41s`, 0 Ruff errors) and frontend (`54 passed` in Vitest, 0 TypeScript errors, Vite production build succeeds in `195ms`).
2. **Worktree & Git Isolation:** All other worktrees (`CrowdDNA`, `CrowdDNA-M2`, `CrowdDNA-M3`) are 100% untouched. No git commits, pushes, merges, rebases, or branch changes were made.
3. **Identity-Level Root Cause of Peak-Density Undercount (`EXP-M5-PEAK-001`):** Diagnostic tracing on `MOT20-02` peak frames (1501–2000, mean GT `56.62` ped/frame) proves that the -25.084 count deficit is caused by **heavy crowd occlusion overwhelming standard 2D object detection** (`25.932` misses/frame have ground-truth visibility $<0.50$). The detector hits an empirical saturation ceiling of $\sim 34.5$ detections/frame. Hybrid counting cannot recover pedestrians that were never detected in the first place (adding only $0.266$ orphans/frame).
4. **Sparse Exit Bias Uncovered:** Emitting unconfirmed or lost tracks for 2 frames (`occlusion_grace_frames=2`) improves dense MOTA but creates a systematic positive boundary exit bias on sparse scenes (`+0.289` on `PETS09-S2L1` temporal holdout), exceeding the Protocol sparse bias tolerance of `+0.20`.
5. **Evaluation Script Discrepancy Discovered:** `scripts/evaluate_m4_6_generalization.py` invoked an ungated helper `hybrid_count_step` instead of the production `compute_gated_hybrid_count`. When properly gated with `coverage_gate=0.10`, the holdout MAE is `0.359` (passing the $\le 0.40$ gate), not `0.433`.

---

## 2. Independent Test Suite Verification (Re-executed Live)

| Gate / Suite | Exact Command | Exit Code | Verified Output | Duration |
| :--- | :--- | :---: | :--- | :---: |
| **Backend Linter** | `ruff check .` | `0` | All checks passed, 0 errors | 0.45s |
| **Backend Test Suite** | `python -m pytest tests/ -rs` | `0` | **823 passed, 9 skipped, 0 failed** | 35.41s |
| **Frontend Unit Tests** | `npx vitest run` | `0` | **6 files passed, 54 passed, 0 failed** | 5.55s |
| **TypeScript Compiler** | `npx tsc -b` | `0` | 0 errors | 2.10s |
| **Vite Production Build**| `npm run build` | `0` | Built in 195ms (`dist/index.html` 0.47kB) | 0.82s |

*Verification Note on Skipped Tests:* The 9 skipped tests are isolated to `tests/test_phase9_integration.py` which explicitly skips when optional `deployment.pt` is not present at the repository root. All 823 unit and integration tests covering detection, tracking, calibration, measurement, indicators, API, and datasets pass without error.

---

## 3. Independent Verification of M4 Experiment Artifacts

Every metric reported in M4 was re-evaluated from raw per-frame records and verified:

| Experiment / Sequence | Metric | M4 Claim | Phase 0 Recalculated Value | Audit Status |
| :--- | :--- | :---: | :---: | :---: |
| `MOT20-01 (1-429)` | YOLOv8n @ 1280 AP@0.50 | 0.6157 | **0.6157** | **VERIFIED** |
| `MOT20-01 (1-429)` | YOLOv8n @ 1280 Recall | 0.6340 | **0.6340** | **VERIFIED** |
| `MOT20-01 (1-429)` | TwoStageByteTrack HOTA_50 | 0.5418 | **0.5418** | **VERIFIED** |
| `MOT20-01 (1-429)` | TwoStageByteTrack MOTA | 0.5102 | **0.5102** | **VERIFIED** |
| `MOT20-01 (1-429)` | ID Switches | 216 | **216** | **VERIFIED** |
| `MOT20-01 (1-429)` | Track Count MAE | 9.273 | **9.273** | **VERIFIED** |
| `MOT20-01 (1-429)` | Hybrid Count MAE | 9.023 | **9.023** | **VERIFIED** |
| `MOT20-02 (1-500)` Ingress | TwoStageByteTrack HOTA_50 | 0.5459 | **0.5459** | **VERIFIED** |
| `MOT20-02 (1-500)` Ingress | TwoStageByteTrack MOTA | 0.5857 | **0.5857** | **VERIFIED** |
| `MOT20-02 (1-500)` Ingress | Track Count MAE | 4.590 | **4.590** | **VERIFIED** |
| `MOT20-02 (1-500)` Ingress | Hybrid Count MAE | 4.404 | **4.404** | **VERIFIED** |
| `PETS09-S2L1 (1-795)` | Strict M3 Track MAE | 0.319 | **0.319** | **VERIFIED** |
| `PETS09-S2L1 (1-795)` | Tuned Grace=2 Track MAE | 0.452 | **0.452** | **VERIFIED** |
| `PETS09-S2L1 (1-795)` | Gated Hybrid MAE | 0.319 | **0.319** | **VERIFIED** |
| `PETS09-S2L1 (401-795)` | Track Count MAE | 0.359 | **0.359** | **VERIFIED** |
| `PETS09-S2L1 (401-795)` | Gated Hybrid MAE | 0.359 | **0.359** (reported as 0.433 in M4.6 script) | **DISCREPANCY RESOLVED** |
| `MOT20-02 (1501-2000)` Peak | Mean GT Pedestrians | 56.62 | **56.620** | **VERIFIED** |
| `MOT20-02 (1501-2000)` Peak | Hybrid Count MAE | 25.084 | **25.084** | **VERIFIED** |
| `MOT20-02 (1501-2000)` Peak | Signed Bias | -25.084 | **-25.084** | **VERIFIED** |
| `MOT20-02 (1501-2000)` Peak | Detection AP@0.50 | 0.4408 | **0.4408** | **VERIFIED** |

*Methodological Clarification:* All HOTA figures are single-threshold `HOTA_50` ($IoU=0.50$), strictly distinguished from official TrackEval multi-threshold HOTA ($0.05..0.95$).

---

## 4. Pipeline Trace & Peak-Density Failure Mechanism (`MOT20-02` 1501–2000)

Tracing the pipeline at identity level ([`mot20_02_peak_density_diagnosis.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m5/mot20_02_peak_density_diagnosis.json)):
```
Input Video Frame (1080p, Mean GT = 56.620 ped/frame)
   │
   ▼ [Stage 1: YOLOv8n @ 1280px Detection]
   ├── Raw Detections (conf >= 0.20): 34.520 / frame
   │     ├── True Positives (IoU >= 0.50): 26.720 / frame
   │     └── False Positives: 7.800 / frame
   ├── Missed Pedestrians (False Negatives): 29.900 / frame
   │     ├── Heavily Occluded (Visibility < 0.50): 25.932 / frame (86.7% of all misses!)
   │     ├── Unoccluded (Visibility >= 0.50): 3.968 / frame (13.3%)
   │     └── Height breakdown: >80px (29.878), 30-80px (0.022), <30px (0.000)
   └── Sub-threshold Detections (0.10 <= conf < 0.20): 11.048 / frame
   │
   ▼ [Stage 2: TwoStageByteTracker Association (high=0.30, low=0.10, new=0.30)]
   ├── Active Emitted Tracks: 31.292 / frame
   │     ├── Track True Positives: 25.136 / frame
   │     └── Track False Positives: 6.156 / frame
   ├── Unemitted Lost Pool (lost_stracks): 13.056 tracks / frame
   ├── Unconfirmed Pool (unconfirmed_stracks): 1.018 tracks / frame
   ├── Detections matched to GT but dropped by tracker: 2.620 / frame
   └── Duplicate tracks on same GT: 0.490 / frame
   │
   ▼ [Stage 3: Measurement & Gated Hybrid Counter (coverage >= 0.10)]
   ├── Active Tracks count: 31.292 / frame
   ├── Unmatched High-Conf Orphans added: 0.266 / frame
   └── Emitted Hybrid Count: 31.558 / frame (vs GT 56.620 -> Error = -25.084)
```

### Forensic Conclusion on Peak Density
The bottleneck is not downstream tracking or counting logic; it is **detector occlusion saturation**:
- In high-density crowds ($>50$ ped/frame), $86.7\%$ of missed pedestrians have severe body occlusion (visibility $<50\%$).
- Pretrained single-model bounding-box detection reaches a ceiling of $\sim 34.5$ predicted boxes per frame in this camera perspective.
- Hybrid counting cannot bridge this gap because there are no orphan detections left: almost all available valid detections are already associated with active tracks.

---

## 5. Audit of Hybrid Counting & Sparse Control

### 5.1 Gating Rule Evaluation (`crowdflow_dna/measurement/counter.py`)
- The rule `bbox_coverage_proxy >= 0.10` was tested across all available regimes:
  - `PETS09-S2L1`: `bbox_coverage_proxy` ranges from `0.0093` to `0.0788` (strictly $< 0.10$).
  - `MOT20-01`: `bbox_coverage_proxy` ranges from `0.1176` to `0.2403` (strictly $\ge 0.10$).
  - `MOT20-02`: `bbox_coverage_proxy` ranges from `0.1516` to `0.2666` (strictly $\ge 0.10$).
- **Vulnerability Identified:** The threshold `0.10` is an image-space proxy that depends on camera distance/pitch. A single tall pedestrian close to the camera can produce coverage $>0.10$, whereas a dense crowd far in the background of an ultra-wide lens might produce coverage $<0.10$. While effective for separating PETS09 from MOT20, it requires a perspective-aware or track-density formulation for general camera deployment.
- **Sparse Exit Bias:** Tracking with `occlusion_grace_frames=2` introduces a $+0.289$ signed bias in sparse scenes because disappearing tracks linger for 2 frames after exiting the scene boundaries.

---

## 6. Classified Defect Log

| Defect ID | Severity | Area | Description | Root Cause |
| :--- | :---: | :--- | :--- | :--- |
| **DEF-M5-01** | **CRITICAL** | Perception | 2D Detector saturation on dense crowds (MOT20-02 peak MAE = 25.084, AP50 = 0.4408). | Dense crowd occlusion ($86.7\%$ of misses have visibility $<0.50$) exceeds standard full-body bounding box detection capacity. |
| **DEF-M5-02** | **MAJOR** | Counting | Hybrid counting fails to compensate for detector saturation (adds only 0.266 orphans). | Hybrid counting assumes the detector found the pedestrians but the tracker dropped them; it cannot recover pedestrians never detected. |
| **DEF-M5-03** | **MAJOR** | Tracking | Sparse boundary exit bias ($+0.289$ on PETS09 holdout). | `occlusion_grace_frames=2` emits unconfirmed/lost tracks for 2 frames without checking if the predicted box is exiting the camera FOV boundary. |
| **DEF-M5-04** | **MODERATE**| Evaluation Scripts | `evaluate_m4_6_generalization.py` called un-gated counting helper. | Imported `hybrid_count_step` from M4.3 instead of production `compute_gated_hybrid_count`, reporting inflated holdout MAE of 0.433 instead of 0.359. |
| **DEF-M5-05** | **MODERATE**| Datasets | Target external benchmark archives not present in `data/raw/`. | `MOT17`, `Town Centre`, `Mall`, `ShanghaiTech Part B`, `MOT20-03`, `MOT20-05` not downloaded locally; benchmarks marked `NOT_RUN`. |
| **DEF-M5-06** | **MODERATE**| Indicators | Risk indicators lack independent multi-rater human interval ground truth. | Human consensus annotation pilot was paused; indicators report `PENDING_HUMAN_LABELS`. |

---

## 7. Required Remediation Plan for Milestone M5

1. **Remediate Peak-Density Perception (Phase 2):**
   - Implement head/shoulder or density-aware auxiliary counting for dense regimes ($>40$ ped/frame).
   - Test lower confidence thresholds ($conf \in [0.10, 0.20)$) specifically coupled with spatial NMS tuning to recover occluded pedestrians without inflating false tracks.
2. **Remediate Tracker Exit Delay (Phase 2):**
   - Update `TwoStageByteTracker` boundary check: do not emit grace tracks if the Kalman-predicted box centroid or boundary is within an exit margin ($margin \le 15\text{ px}$) of the frame boundary.
3. **Fix Generalization Benchmark Script (Phase 5):**
   - Align `scripts/evaluate_m4_6_generalization.py` to use `compute_gated_hybrid_count` directly.
4. **Data Acquisition Strategy (Phase 1):**
   - Provide explicit acquisition scripts and manifests for available datasets, maintaining strict provenance.

---

## 8. Milestone Acceptance Verdict

**`M4 ENGINEERING COMPLETE — SCIENTIFIC VALIDATION PARTIAL`**

The software engineering, safety boundaries, and reproducible harnesses are 100% verified. Scientific certification remains partial pending resolution of dense-crowd detector occlusion saturation, human consensus indicator labels, and external dataset acquisition. Proceeding to Phase 1.
