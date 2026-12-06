"""CrowdDNA Dataset Infrastructure.

Provides schemas, registry, and dataset adapters for real-world
pedestrian and crowd surveillance datasets (MOT20, PETS 2009, NYGC).
"""

from crowdflow_dna.dataset.registry import DatasetRegistry
from crowdflow_dna.dataset.schemas import (
    BoundingBox,
    DatasetManifest,
    FrameAnnotationDTO,
    TrackAnnotation,
)

__all__ = [
    "BoundingBox",
    "DatasetManifest",
    "DatasetRegistry",
    "FrameAnnotationDTO",
    "TrackAnnotation",
]
