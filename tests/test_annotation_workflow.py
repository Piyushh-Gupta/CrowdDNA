"""Unit tests for M3.1 annotation workflow, temporal sampling, and export integrity."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import pytest

from crowdflow_dna.annotation.schemas import FlowStateClass
from crowdflow_dna.annotation.workflow import (
    AnnotatorAssignmentManager,
    PilotAdjudicationDecision,
    PilotAnnotation,
    PilotFlowClass,
    TemporalWindow,
    WindowExtractor,
    WorkflowExportValidator,
    generate_window_id,
)
from crowdflow_dna.dataset.registry import DatasetRegistry
from crowdflow_dna.dataset.schemas import DatasetManifest


def test_window_id_stability_and_determinism() -> None:
    """Verify that window identifier generation is strictly deterministic."""
    id1 = generate_window_id("PETS2009-S2L1", 0, 9, 0)
    id2 = generate_window_id("PETS2009-S2L1", 0, 9, 0)
    assert id1 == id2
    assert id1 == "PETS2009-S2L1_F000000_F000009_W0000"

    # Spaces in sequence IDs should be normalized
    id_spaced = generate_window_id("PETS 2009 S2L1", 10, 19, 1)
    assert id_spaced == "PETS_2009_S2L1_F000010_F000019_W0001"


def test_temporal_window_validation() -> None:
    """Verify frame bounds validation on TemporalWindow."""
    w = TemporalWindow(
        window_id="test_w0",
        sequence_id="seq1",
        window_idx=0,
        start_frame=0,
        end_frame=9,
        start_time_s=0.0,
        end_time_s=0.9,
        fps=10.0,
        duration_s=1.0,
    )
    assert w.window_id == "test_w0"
    assert w.duration_s == 1.0

    # Negative end frame or end < start should raise ValueError
    with pytest.raises(ValueError):
        TemporalWindow(
            window_id="invalid_w",
            sequence_id="seq1",
            window_idx=0,
            start_frame=10,
            end_frame=5,  # Invalid: end < start
            start_time_s=1.0,
            end_time_s=0.5,
            fps=10.0,
            duration_s=0.5,
        )


def test_window_extractor_sampling_and_strides() -> None:
    """Verify temporal window extraction with non-overlapping and strided slicing."""
    extractor = WindowExtractor(window_size_frames=10, stride_frames=10)

    # 25 frames at 10 fps -> should yield 2 full 10-frame windows (frames 0-9, 10-19)
    windows = extractor.extract_windows(
        sequence_id="MOT20-02",
        total_frames=25,
        fps=10.0,
        camera_id="cam_01",
    )
    assert len(windows) == 2
    assert windows[0].start_frame == 0
    assert windows[0].end_frame == 9
    assert windows[0].start_time_s == 0.0
    assert windows[0].end_time_s == 0.9

    assert windows[1].start_frame == 10
    assert windows[1].end_frame == 19
    assert windows[1].start_time_s == 1.0
    assert windows[1].end_time_s == 1.9

    # Max windows limit
    windows_limited = extractor.extract_windows(
        sequence_id="MOT20-02",
        total_frames=100,
        fps=10.0,
        max_windows=3,
    )
    assert len(windows_limited) == 3

    # Total frames less than window size -> returns empty list
    windows_short = extractor.extract_windows(
        sequence_id="SHORT",
        total_frames=5,
        fps=10.0,
    )
    assert len(windows_short) == 0


def test_pilot_flow_class_mappings() -> None:
    """Verify 4-class taxonomy mappings to 3-class and from 7-class."""
    # 4-class to 3-class macro baseline mapping
    assert PilotFlowClass.FREE_FLOW.to_3class() == 0
    assert PilotFlowClass.IMPEDED_FLOW.to_3class() == 1
    assert PilotFlowClass.DENSE_CONSTRAINED_FLOW.to_3class() == 2
    assert PilotFlowClass.STAGNANT_QUEUE_BOTTLENECK.to_3class() == 2
    assert PilotFlowClass.UNCLASSIFIABLE.to_3class() == -1

    # 7-class to 4-class conversion
    assert PilotFlowClass.from_7class(FlowStateClass.FREE_FLOW) == PilotFlowClass.FREE_FLOW
    assert PilotFlowClass.from_7class(FlowStateClass.INCREASING_CONCENTRATION) == PilotFlowClass.FREE_FLOW
    assert PilotFlowClass.from_7class(FlowStateClass.IMPEDED_FLOW) == PilotFlowClass.IMPEDED_FLOW
    assert PilotFlowClass.from_7class(FlowStateClass.BOTTLENECK_FORMATION) == PilotFlowClass.DENSE_CONSTRAINED_FLOW
    assert PilotFlowClass.from_7class(FlowStateClass.FLOW_BREAKDOWN) == PilotFlowClass.DENSE_CONSTRAINED_FLOW
    assert PilotFlowClass.from_7class(FlowStateClass.PERSISTENT_RESTRICTION) == PilotFlowClass.STAGNANT_QUEUE_BOTTLENECK

    # Class 6 (Dangerous Compression) must be strictly rejected
    with pytest.raises(ValueError, match="Dangerous Compression"):
        PilotFlowClass.from_7class(FlowStateClass.DANGEROUS_COMPRESSION)


def test_annotator_assignment_and_rater_isolation() -> None:
    """Verify strict rater isolation, multi-rater assignments, and revision tracking."""
    manager = AnnotatorAssignmentManager(registered_raters=["RATER_A", "RATER_B", "RATER_C"])

    w1 = TemporalWindow(
        window_id="W001",
        sequence_id="seq1",
        window_idx=0,
        start_frame=0,
        end_frame=9,
        start_time_s=0.0,
        end_time_s=0.9,
        fps=10.0,
        duration_s=1.0,
    )

    assignments = manager.assign_windows([w1])
    assert set(assignments.keys()) == {"RATER_A", "RATER_B", "RATER_C"}
    assert assignments["RATER_A"] == ["W001"]

    # Submit annotations from Rater A and Rater B
    manager.submit_annotation(
        PilotAnnotation(
            window_id="W001",
            sequence_id="seq1",
            rater_id="RATER_A",
            assigned_class=PilotFlowClass.FREE_FLOW,
            confidence=0.9,
            is_ambiguous=False,
            behavioral_cues=["open_spacing"],
        )
    )

    manager.submit_annotation(
        PilotAnnotation(
            window_id="W001",
            sequence_id="seq1",
            rater_id="RATER_B",
            assigned_class=PilotFlowClass.IMPEDED_FLOW,
            confidence=0.7,
            is_ambiguous=True,
            behavioral_cues=["lane_locking"],
        )
    )

    annots = manager.get_annotations_for_window("W001")
    assert len(annots) == 2
    assert {a.rater_id for a in annots} == {"RATER_A", "RATER_B"}

    # Resubmission from Rater A increments revision
    manager.submit_annotation(
        PilotAnnotation(
            window_id="W001",
            sequence_id="seq1",
            rater_id="RATER_A",
            assigned_class=PilotFlowClass.IMPEDED_FLOW,
            confidence=0.85,
            notes="Revised after re-inspecting speed",
        )
    )
    revised_a = next(a for a in manager.get_annotations_for_window("W001") if a.rater_id == "RATER_A")
    assert revised_a.revision == 2
    assert revised_a.assigned_class == PilotFlowClass.IMPEDED_FLOW


def test_conflict_detection_and_adjudication() -> None:
    """Verify conflict detection when raters diverge and formal adjudication logging."""
    manager = AnnotatorAssignmentManager(registered_raters=["R1", "R2", "R3"])

    # Concordant window
    manager.submit_annotation(
        PilotAnnotation(window_id="W_AGREE", sequence_id="s1", rater_id="R1", assigned_class=PilotFlowClass.FREE_FLOW, confidence=1.0)
    )
    manager.submit_annotation(
        PilotAnnotation(window_id="W_AGREE", sequence_id="s1", rater_id="R2", assigned_class=PilotFlowClass.FREE_FLOW, confidence=0.9)
    )

    # Discordant window
    manager.submit_annotation(
        PilotAnnotation(window_id="W_CONFLICT", sequence_id="s1", rater_id="R1", assigned_class=PilotFlowClass.FREE_FLOW, confidence=0.8)
    )
    manager.submit_annotation(
        PilotAnnotation(window_id="W_CONFLICT", sequence_id="s1", rater_id="R2", assigned_class=PilotFlowClass.DENSE_CONSTRAINED_FLOW, confidence=0.9)
    )

    conflicts = manager.find_conflicts(min_raters=2)
    assert conflicts == ["W_CONFLICT"]

    # Adjudicate conflict
    original_annots = manager.get_annotations_for_window("W_CONFLICT")
    decision = PilotAdjudicationDecision(
        window_id="W_CONFLICT",
        adjudicator_id="EXPERT_ADJUDICATOR_01",
        original_annotations=original_annots,
        adjudicated_class=PilotFlowClass.IMPEDED_FLOW,
        scientific_rationale="Pedestrians adjust pace to avoid collisions, but flow does not break down.",
    )
    manager.record_adjudication(decision)

    assert manager.get_adjudication("W_CONFLICT") is not None
    assert manager.get_adjudication("W_CONFLICT").adjudicated_class == PilotFlowClass.IMPEDED_FLOW


def test_export_validation_and_checksum_integrity() -> None:
    """Verify export completeness validation, conflict checking, and SHA-256 integrity."""
    manager = AnnotatorAssignmentManager(registered_raters=["R1"])
    w1 = TemporalWindow(
        window_id="W1",
        sequence_id="s1",
        window_idx=0,
        start_frame=0,
        end_frame=9,
        start_time_s=0.0,
        end_time_s=0.9,
        fps=10.0,
        duration_s=1.0,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "annotations_export.json"

        # Case 1: Incomplete export (no annotations submitted yet)
        is_valid, summary = WorkflowExportValidator.validate_and_export([w1], manager, out_path, required_raters=1)
        assert is_valid is False
        assert summary["missing_windows"] == ["W1"]

        # Case 2: Complete export
        manager.submit_annotation(
            PilotAnnotation(window_id="W1", sequence_id="s1", rater_id="R1", assigned_class=PilotFlowClass.FREE_FLOW, confidence=0.95)
        )
        is_valid, summary = WorkflowExportValidator.validate_and_export([w1], manager, out_path, required_raters=1)
        assert is_valid is True
        assert len(summary["missing_windows"]) == 0
        assert "sha256" in summary
        assert out_path.is_file()

        # Check export content matches schema
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["version"] == "1.0.0"
        assert data["total_windows"] == 1
        assert "W1" in data["annotations"]
        assert data["checksum_sha256"] == summary["sha256"]


def test_pilot_unclassifiable_handling() -> None:
    """Verify that unclassifiable windows can be explicitly recorded without guessing."""
    manager = AnnotatorAssignmentManager(registered_raters=["R1"])
    annot = PilotAnnotation(
        window_id="W_OCCLUDED",
        sequence_id="seq1",
        rater_id="R1",
        assigned_class=PilotFlowClass.UNCLASSIFIABLE,
        confidence=0.2,
        is_ambiguous=True,
        notes="Severe camera glare; pedestrians completely silhouetted",
    )
    manager.submit_annotation(annot)
    retrieved = manager.get_annotations_for_window("W_OCCLUDED")[0]
    assert retrieved.assigned_class == PilotFlowClass.UNCLASSIFIABLE
    assert retrieved.assigned_class.to_3class() == -1
    assert retrieved.is_ambiguous is True


def test_dataset_manifest_and_provenance_validation() -> None:
    """Verify that dataset registry enforces canonical manifests and cryptographic schemas."""
    registry = DatasetRegistry(include_defaults=True)

    # Built-in canonical datasets
    mot20 = registry.get("mot20")
    assert mot20.dataset_name == "mot20"
    assert "https://motchallenge.net" in mot20.official_source_url
    assert mot20.is_calibrated is False

    pets = registry.get("pets2009")
    assert pets.dataset_name == "pets2009"
    assert pets.is_calibrated is True
    assert len(pets.archive_sha256) == 64 or pets.archive_sha256.startswith("UNVERIFIED_")

    # Custom registration
    custom_manifest = DatasetManifest(
        dataset_name="custom_hallway",
        official_source_url="https://internal.research/hallway_cctv",
        license_type="Internal Research Use Only",
        archive_sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        total_sequences=2,
        total_frames=500,
        fps=15.0,
        resolution=(1280, 720),
        is_calibrated=True,
        annotation_types=["bbox", "head_point"],
    )
    registry.register(custom_manifest)
    assert registry.get("custom_hallway").dataset_name == "custom_hallway"
