#!/usr/bin/env python3
"""Dataset integrity verification and manifest management tool for CrowdDNA M3.

Enforces the Milestone M3 dataset governance protocol:
- ZERO automatic downloading of large media into the git repository.
- Verification of local dataset archives using cryptographic SHA-256 checksums.
- Generation and export of frozen dataset ingestion manifests.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

from crowdflow_dna.dataset.registry import DatasetRegistry
from crowdflow_dna.dataset.schemas import DatasetManifest


def create_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser for dataset verification."""
    parser = argparse.ArgumentParser(
        description="Verify archive checksums and manage manifests for CrowdDNA M3 datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["mot20", "pets2009", "nygc", "mall", "all"],
        help="Target dataset identifier",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Path to downloaded archive file to verify using SHA-256",
    )
    parser.add_argument(
        "--generate-manifest",
        action="store_true",
        help="Generate and export manifest JSON to output path or directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/m3/manifests"),
        help="Destination directory for exported manifest JSON files",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Display list of registered datasets and licensing terms",
    )
    return parser


def print_dataset_info(manifest: DatasetManifest) -> None:
    """Print formatted summary of dataset metadata and legal terms."""
    print("=" * 70)
    print(f"Dataset:       {manifest.dataset_name.upper()}")
    print(f"License:       {manifest.license_type}")
    print(f"Official URL:  {manifest.official_source_url}")
    print(f"Expected SHA:  {manifest.archive_sha256}")
    print(f"Total Frames:  {manifest.total_frames:,} across {manifest.total_sequences} sequences")
    print(f"Native FPS:    {manifest.fps} FPS | Resolution: {manifest.resolution[0]}x{manifest.resolution[1]}")
    print(f"Calibrated:    {'YES (Surveyed 3D World Markers)' if manifest.is_calibrated else 'NO'}")
    print(f"Annotations:   {', '.join(manifest.annotation_types)}")
    print("=" * 70)


def main(args: List[str] | None = None) -> int:
    """Main execution function for dataset CLI."""
    parser = create_parser()
    opts = parser.parse_args(args)
    registry = DatasetRegistry(include_defaults=True)

    if opts.list:
        print("\nRegistered Datasets in CrowdDNA M3:")
        for manifest in registry.list_datasets():
            print_dataset_info(manifest)
        return 0

    if opts.verify is not None:
        if opts.dataset == "all":
            print("Error: Specify a specific --dataset (e.g., --dataset mot20) when verifying an archive.", file=sys.stderr)
            return 1

        archive_path = Path(opts.verify)
        if not archive_path.is_file():
            print(f"Error: Archive file not found at {archive_path}", file=sys.stderr)
            return 1

        print(f"Computing SHA-256 for: {archive_path}")
        computed_sha256 = registry.compute_sha256(archive_path)
        manifest = registry.get(opts.dataset)

        print(f"Computed SHA-256: {computed_sha256}")
        print(f"Expected SHA-256: {manifest.archive_sha256}")

        if computed_sha256.lower() == manifest.archive_sha256.lower():
            print(f"SUCCESS: Archive integrity verified for '{opts.dataset}'.")
            return 0
        else:
            print(
                f"CHECKSUM MISMATCH: Archive '{archive_path}' does not match official manifest for '{opts.dataset}'!",
                file=sys.stderr,
            )
            return 2

    if opts.generate_manifest:
        output_dir = Path(opts.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        target_datasets = (
            [m.dataset_name for m in registry.list_datasets()]
            if opts.dataset == "all"
            else [opts.dataset]
        )

        for name in target_datasets:
            manifest_file = output_dir / f"{name}_manifest.json"
            registry.export_manifest(name, manifest_file)
            print(f"Exported manifest for '{name}' -> {manifest_file}")
        return 0

    # Default action if no flags provided: display instructions
    print("\nCrowdDNA M3 Dataset Ingestion Tool")
    print("-" * 50)
    print("In accordance with Milestone M3 governance, large media files are never")
    print("automatically downloaded into the repository.")
    print("\nTo inspect registered datasets:    python scripts/datasets/download_datasets.py --list")
    print("To export manifest JSON files:    python scripts/datasets/download_datasets.py --generate-manifest")
    print("To verify a downloaded archive:   python scripts/datasets/download_datasets.py --dataset mot20 --verify <archive_path>")
    print("-" * 50)
    return 0


if __name__ == "__main__":
    sys.exit(main())
