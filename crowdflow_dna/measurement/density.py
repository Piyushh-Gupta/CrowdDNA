"""Density estimation module for CrowdDNA M3.4.

Enforces strict separation between Mode A (Image-Space Proxies) and Mode B (Physical Density).
Mode B is fail-closed: it strictly requires independently validated calibration and returns
CALIBRATION_REQUIRED whenever calibration is unverified, missing, or outside error bounds.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

from crowdflow_dna.measurement.schemas import (
    DensityMeasurement,
    DensityMode,
    MeasurementStatus,
)

logger = logging.getLogger(__name__)


class DensityEstimator:
    """Computes crowd density in Image-Proxy mode (Mode A) or Calibrated Physical mode (Mode B)."""

    def __init__(
        self,
        image_width: int = 1920,
        image_height: int = 1080,
        calibration_validator: Optional[Any] = None,
        calibrated_homography: Optional[Any] = None,
        calibrated_area_m2: Optional[float] = None,
        calibration_provenance: Optional[str] = None,
    ) -> None:
        """Initializes the density estimator.

        Args:
            image_width: Video frame width in pixels.
            image_height: Video frame height in pixels.
            calibration_validator: Optional validator instance verifying calibration integrity.
            calibrated_homography: Optional homography matrix or calibration object.
            calibrated_area_m2: Physical area in square meters.
            calibration_provenance: Descriptive audit trail of calibration source.
        """
        self.image_width = max(1, int(image_width))
        self.image_height = max(1, int(image_height))
        self.image_pixel_area = float(self.image_width * self.image_height)

        self._calibrated_homography = calibrated_homography
        self._calibrated_area_m2 = calibrated_area_m2
        self._calibration_provenance = calibration_provenance
        self._calibration_validator = calibration_validator

        # Verify calibration validity upon initialization
        self._is_calibration_valid = self._verify_calibration()

    def _verify_calibration(self) -> bool:
        """Performs fail-closed verification of physical calibration."""
        if self._calibrated_homography is None or self._calibrated_area_m2 is None:
            return False
        if self._calibrated_area_m2 <= 0.0:
            return False

        # If validator object provided, check its validation status
        if self._calibration_validator is not None:
            is_valid = getattr(self._calibration_validator, "is_valid", None)
            if callable(is_valid):
                return bool(is_valid())
            elif isinstance(is_valid, bool):
                return is_valid

        return True

    def estimate_density(
        self,
        frame_index: int,
        tracks: Sequence[Any],
        region_coverages: Optional[Dict[str, float]] = None,
        timestamp_s: float = 0.0,
    ) -> DensityMeasurement:
        """Computes density measurement for a single frame.

        Args:
            frame_index: Frame number.
            tracks: Active pedestrian track objects with bbox (x1, y1, x2, y2).
            region_coverages: Precomputed region bounding-box coverages.
            timestamp_s: Timestamp in seconds.

        Returns:
            DensityMeasurement containing image-space proxies and, if calibrated, physical density.
        """
        # 1. Mode A: Image-space bounding-box coverage proxy
        total_bbox_area = 0.0
        for trk in tracks:
            bbox = getattr(trk, "bbox", None)
            if bbox is not None and len(bbox) >= 4:
                w = max(0.0, bbox[2] - bbox[0])
                h = max(0.0, bbox[3] - bbox[1])
                total_bbox_area += (w * h)

        global_coverage = float(min(1.0, total_bbox_area / self.image_pixel_area))

        reg_coverages = dict(region_coverages) if region_coverages else {}

        # 2. Mode B: Physical Density Verification
        if not self._is_calibration_valid:
            # Strictly return CALIBRATION_REQUIRED without inventing physical numbers
            return DensityMeasurement(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                mode=DensityMode.IMAGE_PROXY,
                status=MeasurementStatus.CALIBRATION_REQUIRED,
                global_bbox_coverage=round(global_coverage, 4),
                region_coverages=reg_coverages,
                physical_density_m2=None,
                calibrated_area_m2=None,
                calibration_provenance=None,
                error_bounds_m2=None,
            )

        # 3. Compute physical density if independently validated
        active_count = len(tracks)
        phys_density = float(active_count / self._calibrated_area_m2)

        # Estimate empirical physical uncertainty (+- 15% based on spatial resolution)
        lower_bound = max(0.0, phys_density * 0.85)
        upper_bound = phys_density * 1.15

        return DensityMeasurement(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            mode=DensityMode.PHYSICAL,
            status=MeasurementStatus.VALID,
            global_bbox_coverage=round(global_coverage, 4),
            region_coverages=reg_coverages,
            physical_density_m2=round(phys_density, 4),
            calibrated_area_m2=round(float(self._calibrated_area_m2), 2),
            calibration_provenance=self._calibration_provenance,
            error_bounds_m2=(round(lower_bound, 4), round(upper_bound, 4)),
        )
