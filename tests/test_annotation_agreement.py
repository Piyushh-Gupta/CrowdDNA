"""Unit tests for inter-annotator agreement metrics, quality auditing, and adjudication."""

from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from crowdflow_dna.annotation.agreement import (
    calculate_cohens_kappa,
    calculate_fleiss_kappa,
    calculate_percentage_agreement,
    detect_borderline_consensus,
)
from crowdflow_dna.annotation.quality import (
    AdjudicationLog,
    MultiAnnotatorVerifier,
)
from crowdflow_dna.annotation.schemas import (
    AnnotationSession,
    FlowStateClass,
    WindowAnnotation,
)


def test_percentage_agreement() -> None:
    """Test pairwise percentage agreement calculations."""
    labels_a = [0, 1, 2, 2, 0]
    labels_b = [0, 1, 2, 1, 0]

    pct = calculate_percentage_agreement(labels_a, labels_b)
    assert pct == 0.8

    # Edge cases
    with pytest.raises(ValueError):
        calculate_percentage_agreement([], [])
    with pytest.raises(ValueError):
        calculate_percentage_agreement([0], [0, 1])


def test_cohens_kappa_perfect_and_chance() -> None:
    """Test Cohen's kappa under perfect, chance, and boundary conditions."""
    # Perfect agreement
    a = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    b = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    assert calculate_cohens_kappa(a, b) == 1.0

    # Constant labels boundary condition (pe = 1.0, po = 1.0)
    assert calculate_cohens_kappa([1, 1, 1], [1, 1, 1]) == 1.0

    # Substantial agreement
    rater1 = [0, 0, 1, 1, 2, 2, 4, 4]
    rater2 = [0, 0, 1, 1, 2, 3, 4, 4]  # 1 disagreement on 8 items
    kappa = calculate_cohens_kappa(rater1, rater2)
    assert kappa > 0.80

    with pytest.raises(ValueError):
        calculate_cohens_kappa([1, 2], [1])


def test_fleiss_kappa_multi_rater() -> None:
    """Test Fleiss' kappa for multi-rater matrices (3+ raters)."""
    # 3 raters, 4 subjects, perfect agreement
    ratings_perfect = [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [0, 0, 0],
    ]
    assert calculate_fleiss_kappa(ratings_perfect) == 1.0

    # 3 raters, 4 subjects with partial agreement
    ratings_partial = [
        [0, 0, 0],  # unanimous
        [1, 1, 2],  # majority 1
        [2, 2, 2],  # unanimous
        [0, 1, 0],  # majority 0
    ]
    kappa = calculate_fleiss_kappa(ratings_partial)
    assert 0.40 <= kappa <= 1.0

    # Count matrix input (N=2, K=3), 3 raters per subject
    counts_matrix = [
        [3, 0, 0],
        [0, 3, 0],
    ]
    assert calculate_fleiss_kappa(counts_matrix, input_is_category_counts=True) == 1.0

    with pytest.raises(ValueError):
        calculate_fleiss_kappa([[1]])  # Only 1 rater


def test_detect_borderline_consensus() -> None:
    """Test detection of tied and borderline multi-rater annotations."""
    items = {
        "win_unanimous": [1, 1, 1],
        "win_tie": [0, 1, 0, 1],         # 2 vs 2 tie
        "win_split": [0, 1, 2],          # 3-way split, ratio 0.33
        "win_clear": [2, 2, 2, 1],       # ratio 0.75 >= 0.60
    }

    borderline = detect_borderline_consensus(items, consensus_threshold=0.60)
    flagged_ids = {item["item_id"] for item in borderline}

    assert "win_unanimous" not in flagged_ids
    assert "win_clear" not in flagged_ids
    assert "win_tie" in flagged_ids
    assert "win_split" in flagged_ids

    tie_item = next(i for i in borderline if i["item_id"] == "win_tie")
    assert tie_item["is_tie"] is True


def test_multi_annotator_verification_and_quality_gate() -> None:
    """Test MultiAnnotatorVerifier on paired annotation sessions."""
    verifier = MultiAnnotatorVerifier(target_kappa=0.75)

    def make_window(w_id: str, annot_id: str, cls_val: FlowStateClass) -> WindowAnnotation:
        return WindowAnnotation(
            window_id=w_id,
            sequence_id="seq1",
            start_frame=0,
            end_frame=10,
            annotator_id=annot_id,
            assigned_class=cls_val,
            confidence=0.9,
        )

    # Session 1 (Alice)
    session_a = AnnotationSession(
        session_id="sess_a",
        dataset_name="pets2009",
        sequence_id="seq1",
        annotator_ids=["alice"],
        window_annotations=[
            make_window("w1", "alice", FlowStateClass.FREE_FLOW),
            make_window("w2", "alice", FlowStateClass.INCREASING_CONCENTRATION),
            make_window("w3", "alice", FlowStateClass.FLOW_BREAKDOWN),
            make_window("w4", "alice", FlowStateClass.FREE_FLOW),
            make_window("w5", "alice", FlowStateClass.INCREASING_CONCENTRATION),
            make_window("w6", "alice", FlowStateClass.FLOW_BREAKDOWN),
            make_window("w7", "alice", FlowStateClass.IMPEDED_FLOW),
        ],
    )

    # Session 2 (Bob) - agrees on w1-w6, disagrees on w7
    session_b = AnnotationSession(
        session_id="sess_b",
        dataset_name="pets2009",
        sequence_id="seq1",
        annotator_ids=["bob"],
        window_annotations=[
            make_window("w1", "bob", FlowStateClass.FREE_FLOW),
            make_window("w2", "bob", FlowStateClass.INCREASING_CONCENTRATION),
            make_window("w3", "bob", FlowStateClass.FLOW_BREAKDOWN),
            make_window("w4", "bob", FlowStateClass.FREE_FLOW),
            make_window("w5", "bob", FlowStateClass.INCREASING_CONCENTRATION),
            make_window("w6", "bob", FlowStateClass.FLOW_BREAKDOWN),
            make_window("w7", "bob", FlowStateClass.BOTTLENECK_FORMATION),  # Conflict
        ],
    )

    conflicts = verifier.find_conflicts([session_a, session_b])
    assert conflicts == ["w7"]

    audit = verifier.verify_sessions([session_a, session_b])
    assert audit["total_common_windows"] == 7
    assert audit["conflict_count"] == 1
    assert "alice_vs_bob" in audit["pairwise_cohens_kappa"]
    assert audit["passed_quality_gate"] is True  # Kappa >= 0.75


def test_adjudication_protocol_enforces_class_6_governance() -> None:
    """Test that Class 6 (Dangerous Compression) strictly requires external incident records."""
    verifier = MultiAnnotatorVerifier()

    dummy_annots = [
        WindowAnnotation(
            window_id="w_crush",
            sequence_id="test",
            start_frame=0,
            end_frame=10,
            annotator_id="rater1",
            assigned_class=FlowStateClass.PERSISTENT_RESTRICTION,
            confidence=0.8,
        )
    ]

    # Attempting to assign Class 6 WITHOUT external incident verification MUST FAIL
    with pytest.raises(ValueError, match="Class 6 \\(Dangerous Compression\\) shall NEVER be assigned"):
        verifier.adjudicate_conflict(
            window_id="w_crush",
            original_annotations=dummy_annots,
            adjudicated_class=FlowStateClass.DANGEROUS_COMPRESSION,
            adjudicator_id="senior_expert",
            scientific_rationale="High bounding box density observed.",
            verified_external_incident=False,
        )

    # Assigning Class 6 WITH verified external incident succeeds
    decision = verifier.adjudicate_conflict(
        window_id="w_crush",
        original_annotations=dummy_annots,
        adjudicated_class=FlowStateClass.DANGEROUS_COMPRESSION,
        adjudicator_id="senior_expert",
        scientific_rationale="Physical torso compression verified by hospital incident report.",
        verified_external_incident=True,
    )
    assert decision.adjudicated_class == FlowStateClass.DANGEROUS_COMPRESSION
    assert decision.verified_external_incident is True


def test_consensus_builder_with_adjudication_log() -> None:
    """Test full consensus synthesis from multi-annotator sessions and adjudication log."""
    verifier = MultiAnnotatorVerifier()

    w1_a = WindowAnnotation(
        window_id="w1", sequence_id="s1", start_frame=0, end_frame=10,
        annotator_id="a1", assigned_class=FlowStateClass.FREE_FLOW, confidence=0.9, attributes=["walking"]
    )
    w1_b = WindowAnnotation(
        window_id="w1", sequence_id="s1", start_frame=0, end_frame=10,
        annotator_id="a2", assigned_class=FlowStateClass.FREE_FLOW, confidence=0.8, attributes=["overtaking"]
    )

    w2_a = WindowAnnotation(
        window_id="w2", sequence_id="s1", start_frame=11, end_frame=20,
        annotator_id="a1", assigned_class=FlowStateClass.IMPEDED_FLOW, confidence=0.7
    )
    w2_b = WindowAnnotation(
        window_id="w2", sequence_id="s1", start_frame=11, end_frame=20,
        annotator_id="a2", assigned_class=FlowStateClass.BOTTLENECK_FORMATION, confidence=0.8
    )

    sess1 = AnnotationSession(session_id="s1", dataset_name="pets", sequence_id="s1", annotator_ids=["a1"], window_annotations=[w1_a, w2_a])
    sess2 = AnnotationSession(session_id="s2", dataset_name="pets", sequence_id="s1", annotator_ids=["a2"], window_annotations=[w1_b, w2_b])

    # Resolving without adjudication log should raise ValueError due to conflict in w2
    with pytest.raises(ValueError, match="lacks an adjudication decision"):
        verifier.build_consensus_annotations([sess1, sess2], adjudication_log=AdjudicationLog(session_id="s1"))

    # Supply adjudication decision for w2
    adj_decision = verifier.adjudicate_conflict(
        window_id="w2",
        original_annotations=[w2_a, w2_b],
        adjudicated_class=FlowStateClass.IMPEDED_FLOW,
        adjudicator_id="expert_1",
        scientific_rationale="Absence of lateral funnel wedge confirms impeded corridor flow, not bottleneck.",
    )
    adj_log = AdjudicationLog(session_id="s1", decisions=[adj_decision])

    consensus = verifier.build_consensus_annotations([sess1, sess2], adjudication_log=adj_log)
    assert len(consensus) == 2

    # w1 is unanimous
    cw1 = next(w for w in consensus if w.window_id == "w1")
    assert cw1.assigned_class == FlowStateClass.FREE_FLOW
    assert set(cw1.attributes) == {"walking", "overtaking"}

    # w2 is adjudicated
    cw2 = next(w for w in consensus if w.window_id == "w2")
    assert cw2.assigned_class == FlowStateClass.IMPEDED_FLOW
    assert "expert_1" in cw2.annotator_id

    # Test JSON export/import of log
    with tempfile.TemporaryDirectory() as tmp_dir:
        log_file = Path(tmp_dir) / "adjudication_log.json"
        adj_log.export_json(log_file)
        loaded = AdjudicationLog.load_json(log_file)
        assert len(loaded.decisions) == 1
        assert loaded.decisions[0].window_id == "w2"
