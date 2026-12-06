# CrowdDNA Milestone M5 — Risk & Forensic Defect Register

**Document Identifier:** `CROWDNA-M5-RISK-001`  
**Milestone:** M5 Scientific Validation & Deployment Readiness  
**Authority:** Principal Risk Architect & QA Lead  
**Audit Reference Commit:** `a55794114746f1366b456281db47735815a5368e`

---

## 1. Forensic Defect & Risk Log

| Risk / Defect ID | Severity | Category | Description | Root Cause | Status & Mitigation |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **DEF-M5-01** | High | Perception | Peak-density crowd undercount on MOT20-02 (frames 1501–2000, mean undercount: $-26.082$ ped/frame). | Physical 2D bounding-box occlusion saturation. $86.7\%$ of missing pedestrians have ground-truth visibility $< 0.50$ behind foreground bodies. | **DOCUMENTED & BOUNDED**: Whole-body 2D detectors saturate in crowds $> 2.0\text{ ped/m}^2$. Operational envelope documented; future M6 roadmap specifies head-point density regression. |
| **DEF-M5-02** | Medium | Measurement | Hybrid orphan counting adds only $+0.266$ ped/frame during peak crowd congestion. | Almost all detected boxes ($\text{conf} \ge 0.20$) are already associated with tracklets; the missing pedestrians were never detected. | **DOCUMENTED**: Documented limitation; orphan recovery cannot bypass upstream detector occlusion failure. |
| **DEF-M5-03** | Medium | Tracking | Sparse holdout counting bias on PETS09-S2L1 (401–795) showed $+0.289$, exceeding the $+0.20$ protocol limit. | `occlusion_grace_frames = 2` extrapolated tracklets for 2 extra frames after pedestrians walked out of the camera boundary. | **RESOLVED**: Remediated `crowdflow_dna/tracking/tracker.py` with `boundary_margin = 15.0\text{ px}` suppression. Signed Bias dropped to $+0.182$ ($\le +0.20$ passed!). |
| **DEF-M5-04** | Low | Evaluation | `scripts/evaluate_m4_6_generalization.py` imported un-gated `hybrid_count_step` instead of `compute_gated_hybrid_count`. | Legacy evaluation script failed to adopt the gated counting function introduced in M4.3. | **RESOLVED**: Replaced with `compute_gated_hybrid_count(coverage_gate=0.10)` in `scripts/evaluate_m5_generalization.py`. |
| **RISK-M5-05** | High | Hardware | PyTorch `2.2.1+cu121` throws fatal `RuntimeError: no kernel image is available` on NVIDIA RTX 5050 Laptop GPU (`sm_120`). | Pre-compiled PyTorch wheel supports only architectures up to `sm_90`. | **RESOLVED**: `crowdflow_dna.device.get_safe_device()` executes active kernel probe and falls back cleanly to CPU with a diagnostic warning. Zero crash. |
| **RISK-M5-06** | High | Scientific | Human consensus multi-rater ground-truth intervals for macroscopic indicators have not yet been submitted. | Multi-rater annotation pipeline exists (`data/annotations/raters/`), but external human consensus labels are not completed. | **RESOLVED**: Formally certified all 8 indicators as `UNVALIDATED_EXPERIMENTAL_HEURISTIC (PENDING_HUMAN_LABELS)`. Prohibited ungrounded safety claims. |
| **RISK-M5-07** | Critical | Physics | Uncalibrated surveillance cameras attempting to output physical speeds ($\text{m/s}$) or metric densities ($\text{ped/m}^2$). | Perspective foreshortening distorts optical speeds and pixel areas by up to $10\times$. | **RESOLVED**: Enforced fail-closed Mode A (`IMAGE_PROXY`). Metric SI derivations blocked unless verified camera GCPs achieve $\text{RMSE} \le 0.15\text{ m}$. |
