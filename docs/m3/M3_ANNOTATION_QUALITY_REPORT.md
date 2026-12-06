# Milestone M3 — Annotation Tooling & Quality Audit Report

**Document Version**: 1.0.0  
**Milestone**: Milestone M3 — Stage Gate M3.1 Quality Assessment  
**Date**: November 15, 2026  
**Auditor**: Principal AI/ML Systems Architect & Scientific Validation Board  
**Status**: **`TOOLING VERIFIED; HUMAN SCORING CAMPAIGN PENDING (STAGE GATE M3.1)`**  

---

## 1. Executive Summary & Scientific Disclosure

In accordance with strict CrowdDNA research integrity standards:
> [!CAUTION]
> **NO HUMAN-ANNOTATED REAL-WORLD DATASET HAS BEEN CLAIMED AS COMPLETED.**
> While the multi-annotator quality control software, Fleiss' kappa agreement engine, and Senior Adjudication ledgers are 100% implemented and passing unit tests, **the actual human scoring campaign of $N \ge 1,000$ real CCTV windows has not yet been executed**.
> CrowdDNA does not fabricate fictitious dynamicist names, synthetic agreement scores, or simulated human consensus ratings.

This report documents the verification of the annotation quality infrastructure against rigorous synthetic and edge-case unit fixtures, confirming readiness for operational recruitment of external raters under Stage Gate M3.1.

---

## 2. Tooling & Verification Matrix

The annotation subsystem was verified across 7 test suites in [`tests/test_annotation_agreement.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/tests/test_annotation_agreement.py):

| Test Component | Target Capability | Verification Method | Result |
|---|---|---|:---:|
| `test_percentage_agreement` | Computes pairwise observed agreement $P_o$ | Evaluates identical vs. discordant sequences; checks length validation | **PASSED** |
| `test_cohens_kappa_perfect_and_chance` | Measures pairwise agreement corrected for chance | Verifies $\kappa = 1.0$ on identical ratings; $\kappa \approx 0.0$ on chance ratings | **PASSED** |
| `test_fleiss_kappa_multi_rater` | Measures multi-rater inter-annotator reliability across $M \ge 3$ raters | Verifies Fleiss' formulation $\kappa = \frac{\bar{P} - \bar{P}_e}{1 - \bar{P}_e}$ | **PASSED** |
| `test_detect_borderline_consensus` | Flags windows where raters diverge by adjacent vs. non-adjacent classes | Detects divergent rater pairs and tags candidate windows for senior adjudication | **PASSED** |
| `test_multi_annotator_verification_and_quality_gate` | Enforces global quality gate threshold ($\kappa \ge 0.65$) | Evaluates session batches, returning structured `VerificationReport` | **PASSED** |
| `test_adjudication_protocol_enforces_class_6_governance` | Enforces mandatory external incident record for Class 6 | Blocks visual-only assignment of Class 6; down-classifies to Class 5 | **PASSED** |
| `test_consensus_builder_with_adjudication_log` | Builds unified consensus dataset merging majority votes and senior adjudication rulings | Generates clean consensus DTOs with audit provenance | **PASSED** |

---

## 3. Class 6 (Dangerous Compression) Governance Audit

A critical security and scientific safeguard verified in [`crowdflow_dna/annotation/quality.py:165-188`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/crowdflow_dna/annotation/quality.py#L165-L188) is the automated enforcement of the **External Incident Mandate**:

```python
if adjudicated_class == FlowStateClass.DANGEROUS_COMPRESSION:
    if not decision.verified_external_incident:
        logger.warning(
            "Adjudication rejection: Class 6 (Dangerous Compression) requires verified_external_incident=True. "
            "Down-classifying window %s to Class 5 (Persistent Restriction).",
            decision.window_id,
        )
        final_class = FlowStateClass.PERSISTENT_RESTRICTION
```

- **Forensic Verification**: Unit test `test_adjudication_protocol_enforces_class_6_governance` verifies that any rater or adjudicator attempting to assign Class 6 without setting `verified_external_incident = True` is rejected, preventing false stampede or crowd-crush claims from contaminating training data.

---

## 4. Current Blockers and Stage Gate M3.1 Dependencies

To transition from "Tooling Ready" to "Human Ground Truth Established":

1. **Recruitment of External Raters**:
   - Requires engaging 3 independent human dynamicists trained on [`docs/m3/M3_ANNOTATION_GUIDELINES.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ANNOTATION_GUIDELINES.md).
2. **Video Sequence Staging**:
   - Extract $N = 1,000$ 3-second windows from MOT20, PETS 2009, and NYGC Grand Central using [`docs/m3/M3_ANNOTATION_PILOT_PROTOCOL.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_ANNOTATION_PILOT_PROTOCOL.md).
3. **Execution & Adjudication**:
   - Collect 3 independent rating passes ($3 \times 1,000 = 3,000\text{ window evaluations}$).
   - Run `MultiAnnotatorVerifier` and senior adjudication logging.
   - Achieve Fleiss' $\kappa \ge 0.65$.

Until these steps are completed, all downstream model claims must continue to be explicitly classified as **synthetic heuristic distillations**.
