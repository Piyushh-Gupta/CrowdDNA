"""Dataset registry for managing manifests and cryptographic integrity.

Provides registry management for standardized datasets, facilitating retrieval,
manifest creation, and SHA-256 archive verification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from crowdflow_dna.dataset.schemas import (
    DatasetAvailabilityStatus,
    DatasetManifest,
)

# Canonical pre-configured dataset specifications
DEFAULT_MANIFESTS: Dict[str, DatasetManifest] = {
    "mot20": DatasetManifest(
        dataset_name="mot20",
        official_source_url="https://motchallenge.net/data/MOT20/",
        license_type="CC BY-NC-SA 3.0",
        archive_sha256="UNVERIFIED_PENDING_ARCHIVE_HASH",
        total_sequences=8,
        total_frames=13414,
        fps=25.0,
        resolution=(1920, 1080),
        is_calibrated=False,
        calibration_level="none",
        availability_status=DatasetAvailabilityStatus.PARTIALLY_AVAILABLE,
        local_extraction_path="data/raw/mot20",
        annotation_types=["bbox", "track_id"],
    ),
    "pets2009": DatasetManifest(
        dataset_name="pets2009",
        official_source_url="http://www.cvg.reading.ac.uk/PETS2009/a.html",
        license_type="University of Reading Academic License",
        archive_sha256="UNVERIFIED_PENDING_ARCHIVE_HASH",
        total_sequences=8,
        total_frames=10000,
        fps=7.0,
        resolution=(768, 576),
        is_calibrated=True,
        calibration_level="metric_3d_metadata",
        availability_status=DatasetAvailabilityStatus.PARTIALLY_AVAILABLE,
        local_extraction_path="data/raw/pets2009",
        annotation_types=["bbox", "track_id", "3d_world", "head_point"],
    ),
    "mot17": DatasetManifest(
        dataset_name="mot17",
        official_source_url="https://motchallenge.net/data/MOT17/",
        license_type="CC BY-NC-SA 3.0",
        archive_sha256="UNVERIFIED_PENDING_DOWNLOAD",
        total_sequences=14,
        total_frames=11235,
        fps=30.0,
        resolution=(1920, 1080),
        is_calibrated=False,
        calibration_level="none",
        availability_status=DatasetAvailabilityStatus.UNVERIFIED_PENDING_DOWNLOAD,
        annotation_types=["bbox", "track_id"],
    ),
    "town_centre": DatasetManifest(
        dataset_name="town_centre",
        official_source_url="https://www.robots.ox.ac.uk/ActiveVision/Research/Projects/2009bbenfold_headpose/project.html",
        license_type="Oxford University Academic Research License",
        archive_sha256="UNVERIFIED_PENDING_DOWNLOAD",
        total_sequences=1,
        total_frames=4500,
        fps=25.0,
        resolution=(1920, 1080),
        is_calibrated=True,
        calibration_level="metric_3d_metadata",
        availability_status=DatasetAvailabilityStatus.UNVERIFIED_PENDING_DOWNLOAD,
        annotation_types=["bbox", "head_bbox", "track_id"],
    ),
    "mall": DatasetManifest(
        dataset_name="mall",
        official_source_url="https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html",
        license_type="Academic Research Use (QMUL / CUHK)",
        archive_sha256="UNVERIFIED_PENDING_DOWNLOAD",
        total_sequences=1,
        total_frames=2000,
        fps=2.0,
        resolution=(640, 480),
        is_calibrated=False,
        calibration_level="perspective_map",
        availability_status=DatasetAvailabilityStatus.UNVERIFIED_PENDING_DOWNLOAD,
        annotation_types=["head_point"],
    ),
    "shanghaitech_part_b": DatasetManifest(
        dataset_name="shanghaitech_part_b",
        official_source_url="https://github.com/desenzhou/ShanghaiTechDataset",
        license_type="Academic Research Use",
        archive_sha256="UNVERIFIED_PENDING_DOWNLOAD",
        total_sequences=716,
        total_frames=716,
        fps=0.0,
        resolution=(1024, 768),
        is_calibrated=False,
        calibration_level="none",
        availability_status=DatasetAvailabilityStatus.UNVERIFIED_PENDING_DOWNLOAD,
        annotation_types=["head_point"],
    ),
    "nygc": DatasetManifest(
        dataset_name="nygc",
        official_source_url="http://mmlab.ie.cuhk.edu.hk/projects/grandcentral.html",
        license_type="CUHK Academic Research Agreement",
        archive_sha256="UNVERIFIED_PENDING_DOWNLOAD",
        total_sequences=1,
        total_frames=50010,
        fps=25.0,
        resolution=(720, 480),
        is_calibrated=False,
        calibration_level="none",
        availability_status=DatasetAvailabilityStatus.UNVERIFIED_PENDING_DOWNLOAD,
        annotation_types=["track_id", "trajectory"],
    ),
}


class DatasetRegistry:
    """Registry maintaining metadata manifests and verifying dataset archive integrity."""

    def __init__(self, include_defaults: bool = True) -> None:
        """Initialize registry with optional default canonical manifests.

        Args:
            include_defaults: Whether to preload canonical manifests (MOT20, PETS 2009, NYGC, Mall).
        """
        self._manifests: Dict[str, DatasetManifest] = {}
        if include_defaults:
            for name, manifest in DEFAULT_MANIFESTS.items():
                self._manifests[name.lower()] = manifest.model_copy()

    def register(self, manifest: DatasetManifest) -> None:
        """Register or update a dataset manifest.

        Args:
            manifest: DatasetManifest instance to register.
        """
        self._manifests[manifest.dataset_name.lower()] = manifest

    def get(self, dataset_name: str) -> DatasetManifest:
        """Retrieve manifest by dataset identifier.

        Args:
            dataset_name: Dataset identifier.

        Returns:
            The associated DatasetManifest.

        Raises:
            KeyError: If dataset_name is not registered.
        """
        name_key = dataset_name.lower()
        if name_key not in self._manifests:
            raise KeyError(
                f"Dataset '{dataset_name}' not found in registry. "
                f"Available datasets: {list(self._manifests.keys())}"
            )
        return self._manifests[name_key]

    def list_datasets(self) -> List[DatasetManifest]:
        """Return list of all registered dataset manifests.

        Returns:
            List of DatasetManifest objects.
        """
        return list(self._manifests.values())

    def has_dataset(self, dataset_name: str) -> bool:
        """Check whether a dataset is registered.

        Args:
            dataset_name: Dataset identifier.

        Returns:
            True if registered, False otherwise.
        """
        return dataset_name.lower() in self._manifests

    @staticmethod
    def compute_sha256(file_path: Union[str, Path], chunk_size: int = 65536) -> str:
        """Compute SHA-256 cryptographic hash of a file.

        Args:
            file_path: Path to target file.
            chunk_size: Read buffer size in bytes.

        Returns:
            Hex-encoded SHA-256 digest string.

        Raises:
            FileNotFoundError: If target file does not exist.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found for hash calculation: {path}")

        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                hasher.update(chunk)
        return hasher.hexdigest()

    def verify_archive(
        self,
        dataset_name: str,
        archive_path: Union[str, Path],
        expected_sha256: Optional[str] = None,
    ) -> bool:
        """Verify the integrity of a dataset archive against recorded SHA-256.

        Args:
            dataset_name: Registered dataset name.
            archive_path: Path to local archive file to verify.
            expected_sha256: Optional explicit SHA-256 to check against instead of registry.

        Returns:
            True if computed hash matches expected hash, False otherwise.

        Raises:
            KeyError: If dataset is not registered and no explicit hash provided.
            FileNotFoundError: If archive_path does not exist.
        """
        path = Path(archive_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found for archive verification: {path}")

        # Reject 0-byte or empty files immediately (prevents empty-string hash bypass)
        if path.stat().st_size == 0:
            import logging
            logging.getLogger(__name__).warning(
                "Rejecting archive verification for '%s': target file is 0 bytes.", dataset_name
            )
            return False

        target_hash = expected_sha256
        if target_hash is None:
            manifest = self.get(dataset_name)
            target_hash = manifest.archive_sha256

        # Check for unverified or empty-string hash placeholder
        empty_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        if not target_hash or target_hash.upper().startswith("UNVERIFIED") or target_hash.lower() == empty_hash:
            import logging
            logging.getLogger(__name__).error(
                "Archive verification unavailable for dataset '%s': Official source has not published a cryptographic checksum. "
                "In accordance with M3 scientific integrity rules, verification is rejected rather than inventing an unverified checksum.",
                dataset_name,
            )
            return False

        computed_hash = self.compute_sha256(path)
        return computed_hash.lower() == target_hash.lower()

    def export_manifest(self, dataset_name: str, output_path: Union[str, Path]) -> None:
        """Export manifest to JSON file.

        Args:
            dataset_name: Dataset name to export.
            output_path: File destination path.
        """
        manifest = self.get(dataset_name)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(manifest.model_dump_json(indent=2))

    def import_manifest(self, file_path: Union[str, Path]) -> DatasetManifest:
        """Import manifest from JSON file and register it.

        Args:
            file_path: Path to manifest JSON.

        Returns:
            The loaded and registered DatasetManifest.
        """
        path = Path(file_path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        manifest = DatasetManifest.model_validate(data)
        self.register(manifest)
        return manifest
