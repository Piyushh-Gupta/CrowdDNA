# CrowdDNA Milestone M3 — Final Documentation Remediation Audit

**Target Worktree**: `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Target Branch**: `feat/m3-real-world-intelligence`  
**Date**: November 15, 2026  
**Auditor**: Principal AI/ML Systems Architect & Scientific Validation Board  
**Status**: **`DOCUMENTATION REMEDIATION COMPLETE — ALL UNSUPPORTED CLAIMS ALIGNED`**  

---

## 1. Executive Summary

A comprehensive repository-wide sweep and remediation of scientific documentation was conducted to eliminate all legacy ungrounded claims. Every reported metric across all M3 documents now reflects verifiable code execution, empirical simulation data, or explicit formal retraction.

### Primary Remediated Documents:
1. [`docs/m3/M3_FINAL_CLOSEOUT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FINAL_CLOSEOUT.md):
   - Corrected Section 1.3 to classify conventional tree ensembles as **synthetic heuristic distillations** on PySocialForce simulations rather than real-world CCTV predictors.
   - Clarified Section 5.2 PETS 2009 residual ($4.18 \times 10^{-5}\text{ m}$) as a **double-precision floating-point algebraic matrix inversion sanity check** ($H \cdot H^{-1} = I$) on noise-free points.
   - Realigned Section 6.2 ML tournament table with `M3_VALIDATION_REPORT.md`: HistGradientBoosting achieving 97.58% synthetic distillation accuracy and 0.961 Macro F1; Severe Gridlock recall corrected from 96.2% to 0.00% (0 / 132 support in simulation data).
   - Realigned Section 8 moving block bootstrap confidence intervals with lockstep resampling.
   - Clarified Section 11.2 that physical CCTV field camera reprojection error is scheduled for evaluation under Stage Gate M3.1.
2. [`docs/m3/MODEL_ARCHITECTURE_COMPARISON.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/MODEL_ARCHITECTURE_COMPARISON.md):
   - Reclassified Section 4.1 table as **Synthetic Tournament Benchmark Summary (Heuristic Distillation)**.
   - Corrected Severe Gridlock recall from 96.2% to 0.00% (support: 0) with explicit explanation of simulation scenario speed/density boundaries.
   - Replaced "XGBoost" with "HistGradientBoosting (GBDT)" reflecting the Scikit-Learn fallback backend.
   - Updated Section 5.1 deployment recommendation to reflect that GBDT dominates on heuristic rule distillation, with real-world validation pending Stage Gate M3.1.

---

## 2. Systematic Audit of Specific Claims

| Discredited / Disputed Claim | Prior Documentation Status | Source Files Remedied | Verified Current Ground Truth |
|---|---|---|---|
| **94.5% Accuracy & 0.932 Macro F1** | Claimed as held-out CCTV cross-camera performance in early M3 drafts. | `docs/m3/M3_FINAL_CLOSEOUT.md:21, 132`<br>`docs/m3/MODEL_ARCHITECTURE_COMPARISON.md:56, 77` | Realigned with actual tournament execution: `HistGradientBoostingClassifier` achieves 97.58% accuracy and 0.961 Macro F1 **distilling Fruin baseline rules on synthetic simulation data**. Zero real CCTV risk data was ingested. |
| **96.2% Severe Gridlock Recall** | Claimed in GBDT tables and deployment recommendations. | `docs/m3/M3_FINAL_CLOSEOUT.md:132, 160`<br>`docs/m3/MODEL_ARCHITECTURE_COMPARISON.md:58, 78, 89` | **Formally retracted and corrected to 0.00%**. Simulation scenarios (`critical_panic_escape`) generated velocity 2.0 m/s and density 0.5 ped/m², failing Fruin LOS F gridlock criteria. Support for Class 2 was 0 out of 132 samples. |
| **41.8 μm PETS Calibration Accuracy** | Presented as physical camera calibration reprojection error. | `docs/m3/M3_FINAL_CLOSEOUT.md:92, 217`<br>`docs/m3/CALIBRATION_VALIDATION_REPORT.md:152-167` | **Clarified as algebraic inversion sanity check**. The $4.18 \times 10^{-5}\text{ m}$ residual is double-precision roundoff ($H \cdot H^{-1} = I$) on noise-free synthetic coordinates. Physical field calibration error is expected to be 0.05–0.25 m and is pending Stage Gate M3.1. |
| **10,750 Real-World CCTV Windows** | Claimed cross-camera benchmark across MOT20-02, PETS 2009, and "Town Centre". | `docs/m3/M3_VALIDATION_REPORT.md:17` | **Formally retracted**. No real CCTV risk windows were annotated or evaluated. Cross-camera benchmark tables were documentation mockups. |
| **McNemar Statistical Significance ($p < 0.001$, $\chi^2 = 20.02$)** | Claimed on real CCTV cross-camera held-out evaluations. | `docs/m3/M3_VALIDATION_REPORT.md:17`<br>`docs/m3/M3_FINAL_CLOSEOUT.md:164-166` | **Retracted from CCTV claims**. Subsampled McNemar test infrastructure is implemented and verified in code, but real-world CCTV cross-camera testing is pending Stage Gate M3.1. |
| **"Production-Certified" / "Validated Predictor"** | Implied readiness for real-world risk forecasting. | `PROJECT_STATUS.md:28-36`<br>`docs/m3/M3_VALIDATION_REPORT.md:20` | **Reclassified**. Pipeline is certified as an engineering implementation of synthetic heuristic distillation. Real-world predictive certification requires Stage Gate M3.1. |

---

## 3. Repository-Wide Verification Search

Search commands (`git grep --untracked`) across `docs/` confirm:
1. `94.5`: Appears strictly in historical M2 audit sections (`docs/m2/M2_VALIDATION_REPORT.md`) and audit reports (`M3_CURRENT_STATE_AUDIT.md`, `M3_FINAL_DOCUMENTATION_AUDIT.md`). Zero active claims in M3 documentation.
2. `0.932`: Appears strictly in audit files documenting the retracted claim. Zero active claims.
3. `96.2`: Appears strictly in formal retraction notes, audit files, or as the baseline Tier 1 Fruin rule accuracy on synthetic data.
4. `10,750`: Appears strictly inside the formal retraction notice in `docs/m3/M3_VALIDATION_REPORT.md:17`.
5. `Town Centre`: Appears strictly in the formal retraction notice and implementation plan contingency list.
6. `production-certified`: Appears strictly with negative qualifiers (*"no model is certified as scientifically validated or production-certified for real-world risk prediction until Stage Gate M3.1"*).

---

## 4. Documentation Acceptance Status

$$\mathbf{DOCUMENTATION\ ACCEPTANCE:\ PASSED}$$

All documentation in `docs/m3/` now complies with the highest standards of scientific integrity:
- Synthetic heuristic distillation is clearly and explicitly distinguished from real-world empirical prediction.
- Mathematical solver stability is cleanly separated from physical field measurement accuracy.
- Severe gridlock support limits (0 / 132 samples) and true measured recall (0.00%) are openly disclosed.
- Stage Gate M3.1 is clearly established as the required prerequisite for real-world model validation.
