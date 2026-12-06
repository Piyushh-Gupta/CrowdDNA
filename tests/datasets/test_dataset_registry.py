"""Unit tests for dataset registry, manifests, and integrity verification."""

from __future__ import annotations

from pathlib import Path
import tempfile
import pytest

from crowdflow_dna.dataset.registry import DatasetRegistry
from crowdflow_dna.dataset.schemas import (
    BoundingBox,
    DatasetManifest,
    FrameAnnotationDTO,
    TrackAnnotation,
)


def test_bounding_box_geometry() -> None:
    """Test 2D bounding box geometric properties and bottom-center contact points."""
    bbox = BoundingBox(x1=100.0, y1=50.0, x2=140.0, y2=150.0)
    assert bbox.width == 40.0
    assert bbox.height == 100.0
    assert bbox.area == 4000.0
    assert bbox.center == (120.0, 100.0)
    assert bbox.bottom_center == (120.0, 150.0)


def test_frame_annotation_dto_instantiation() -> None:
    """Test FrameAnnotationDTO instantiation and track association."""
    bbox = BoundingBox(x1=10.0, y1=20.0, x2=30.0, y2=60.0)
    track = TrackAnnotation(
        track_id=1,
        bbox=bbox,
        feet_point=bbox.bottom_center,
        ground_coord_m=(2.5, -1.0),
        confidence=0.95,
    )
    frame_dto = FrameAnnotationDTO(
        dataset_name="pets2009",
        sequence_id="S2_L1",
        camera_id="View_001",
        frame_index=15,
        timestamp_s=2.14,
        tracks=[track],
        total_count=1,
        consensus_flow_class=0,
        label_confidence=0.9,
    )

    assert frame_dto.total_count == 1
    assert len(frame_dto.tracks) == 1
    assert frame_dto.tracks[0].track_id == 1
    assert frame_dto.tracks[0].ground_coord_m == (2.5, -1.0)


def test_dataset_registry_defaults() -> None:
    """Test registry preloaded with canonical M3 datasets."""
    registry = DatasetRegistry(include_defaults=True)
    datasets = registry.list_datasets()
    assert len(datasets) >= 4

    mot20 = registry.get("mot20")
    assert mot20.license_type == "CC BY-NC-SA 3.0"
    assert mot20.total_sequences == 8
    assert mot20.total_frames == 13414

    pets = registry.get("pets2009")
    assert pets.is_calibrated is True
    assert "3d_world" in pets.annotation_types

    nygc = registry.get("nygc")
    assert nygc.total_frames == 50010
    assert "trajectory" in nygc.annotation_types


def test_dataset_registry_custom_register() -> None:
    """Test registering and retrieving custom dataset manifest."""
    registry = DatasetRegistry(include_defaults=False)
    assert len(registry.list_datasets()) == 0

    custom = DatasetManifest(
        dataset_name="custom_crowd",
        official_source_url="https://example.org/data",
        license_type="MIT",
        archive_sha256="abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234",
        total_sequences=2,
        total_frames=500,
        fps=30.0,
        resolution=(1280, 720),
        is_calibrated=False,
        annotation_types=["bbox"],
    )
    registry.register(custom)
    assert registry.has_dataset("custom_crowd")
    retrieved = registry.get("custom_crowd")
    assert retrieved.total_frames == 500

    with pytest.raises(KeyError):
        registry.get("nonexistent_dataset")


def test_sha256_computation_and_verification() -> None:
    """Test SHA-256 calculation and archive integrity verification."""
    registry = DatasetRegistry(include_defaults=False)

    with tempfile.NamedTemporaryFile("wb", delete=False) as tf:
        tf.write(b"CrowdDNA M3 Synthetic Test Archive Data\n")
        temp_path = Path(tf.name)

    try:
        calculated_sha = registry.compute_sha256(temp_path)
        assert len(calculated_sha) == 64

        manifest = DatasetManifest(
            dataset_name="synth_data",
            official_source_url="https://local.test",
            license_type="Test",
            archive_sha256=calculated_sha,
            total_sequences=1,
            total_frames=10,
            fps=25.0,
            resolution=(1920, 1080),
            is_calibrated=False,
            annotation_types=["bbox"],
        )
        registry.register(manifest)

        # Successful verification
        assert registry.verify_archive("synth_data", temp_path) is True

        # Failed verification with bad expected hash
        bad_hash = "0000000000000000000000000000000000000000000000000000000000000000"
        assert registry.verify_archive("synth_data", temp_path, expected_sha256=bad_hash) is False
    finally:
        if temp_path.exists():
            temp_path.unlink()


def test_manifest_export_and_import() -> None:
    """Test JSON export and re-import of dataset manifest."""
    registry = DatasetRegistry(include_defaults=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        export_file = Path(tmp_dir) / "mot20_export.json"
        registry.export_manifest("mot20", export_file)
        assert export_file.is_file()

        # Re-import into fresh registry
        fresh_registry = DatasetRegistry(include_defaults=False)
        imported = fresh_registry.import_manifest(export_file)
        assert imported.dataset_name == "mot20"
        assert fresh_registry.has_dataset("mot20")
        assert fresh_registry.get("mot20").total_frames == 13414
