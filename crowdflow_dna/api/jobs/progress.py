"""Bounded provisional upload previews derived from completed observations."""

from base64 import b64encode
from collections.abc import Callable
import logging
from time import monotonic
from typing import Any

import cv2
import numpy as np

from crowdflow_dna.api.operational_measurement import SpatialHeatmaps, footpoints

logger = logging.getLogger(__name__)


def progress_observer(
    publish: Callable[[dict[str, Any]], None],
) -> Callable[..., None]:
    """Encode at most five small synchronized observations per second."""
    last = float("-inf")
    heatmaps = SpatialHeatmaps()

    def observe(
        frame: np.ndarray,
        source_index: int,
        source_time: float,
        sample_rate: int,
        source_fps: float,
        detections: int | None,
        active_tracks: int | None,
        tracks: list[dict[str, Any]],
        indicators: list[Any],
    ) -> None:
        nonlocal last
        height, width = frame.shape[:2]
        if source_fps > 0:
            heatmaps.observe(
                ordinal=source_index, epoch=0, time=source_time, step=sample_rate, max_gap=1.75 * sample_rate / source_fps,
                points=footpoints(tracks, width, height) if detections is not None else {},
                valid=detections is not None,
            )
        now = monotonic()
        if now - last < 0.2:
            return
        last = now
        try:
            scale = min(1, 800 / width, 450 / height)
            preview = cv2.resize(
                frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            ) if scale < 1 else frame
            ok, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 68])
            if not ok or jpeg.nbytes > 384_000:
                return
            publish({
                "sequence": source_index,
                "timestamp_s": source_time,
                "observed_interval_s": sample_rate / source_fps if source_fps > 0 else None,
                "width": width,
                "height": height,
                "detections": detections,
                "active_tracks": active_tracks,
                "tracks": tracks[:512],
                "tracks_truncated": len(tracks) > 512,
                "heatmaps": heatmaps.snapshot(),
                "jpeg": b64encode(jpeg).decode("ascii"),
                "findings": [{
                    "name": indicator.name,
                    "state": getattr(indicator.state, "value", indicator.state),
                    "explanation": indicator.explanation,
                } for indicator in indicators[:12]],
            })
        except (AttributeError, TypeError, ValueError, cv2.error):
            logger.debug("Provisional preview skipped", exc_info=True)

    return observe
