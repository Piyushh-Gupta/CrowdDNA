"""Check shared live analysis against a saved M7 run on identical decoded frames."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.ingestion.video_loader import VideoIngestor
from crowdflow_dna.pipeline import CrowdFlowPipeline
from scripts.compare_m7 import _accuracy, _ground_truth, _indicator_agreement


def main() -> None:
    """Compare measured outputs without introducing latest-frame loss."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=["discrete_tracking", "hybrid", "standalone_density"])
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    video, metadata = VideoIngestor().load(str(args.clip), time.monotonic() + 120)
    pipeline = CrowdFlowPipeline(counting_mode=args.mode)
    graph, fps = pipeline._prepare_analysis(metadata, [], live=True)
    expected = reference["timeline"]
    raw: list[Any] = []
    timeline = []
    mot = []
    original = Yolov8Detector.detect

    def detect(self: Yolov8Detector, *inputs: Any, **options: Any) -> Any:
        items = original(self, *inputs, **options)
        raw.append(items)
        return items

    try:
        with patch.object(Yolov8Detector, "detect", detect):
            for i, frame in enumerate(video):
                baseline = expected[i]
                _, _, count, _, density, indicators, _, rows = pipeline._process_frame(
                    i, frame, graph, metadata["width"], metadata["height"],
                    source_frame_index=baseline["source_frame_index"],
                    timestamp_s=baseline["timestamp_s"], observation_interval_s=1.0 / fps, annotate=False,
                )
                timeline.append({
                    "source_frame_index": count.frame_index * metadata["sample_rate"] + 1,
                    "timestamp_s": count.timestamp_s,
                    "density_assisted_count": count.density_assisted_count,
                    "density_map_count": count.density_map_count,
                    "density_mode": density.mode.value, "density_status": density.status.value,
                    "estimation_method": count.estimation_method,
                    "indicators": [{"indicator_id": item.indicator_id, "region_id": item.region_id,
                                    "state": item.state.value} for item in indicators],
                })
                mot.extend(rows)
    finally:
        video.close()

    truth = _ground_truth(args.clip.stem, Path("data/raw/pets2009/gt/gt.txt"), args.mot_root)
    candidate = {"timeline": timeline, "mot_predictions": mot, "raw_detections": raw}
    old, new = _accuracy(reference, truth), _accuracy(candidate, truth)
    delta = {key: new[key] - old[key] for key in old}
    agreement = _indicator_agreement(expected, timeline)
    exact_fields = (
        "source_frame_index", "timestamp_s", "density_mode", "density_assisted_count",
        "density_map_count", "estimation_method",
    )
    time_and_count_match = len(expected) == len(timeline) and all(
        all(a[key] == b[key] for key in exact_fields)
        and b["density_status"] == "CALIBRATION_REQUIRED"
        for a, b in zip(expected, timeline)
    )
    exact_detections = raw == [list(map(tuple, frame)) for frame in reference["raw_detections"]]
    exact_mot = mot == reference["mot_predictions"]
    data = {
        "sequence": args.clip.stem, "mode": args.mode, "frames": len(timeline),
        "m7": old, "m8": new, "delta": delta, "indicator_agreement": agreement,
        "exact_times_calibration_and_counts": time_and_count_match,
        "exact_raw_detections": exact_detections,
        "exact_mot_predictions": exact_mot,
        "passes": time_and_count_match and exact_detections and exact_mot
        and delta["ap50"] >= -0.005 and delta["hota"] >= -0.01
        and delta["idf1"] >= -0.01 and delta["wape_pct"] <= 1
        and all(score >= 0.99 for score in agreement.values()),
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if not data["passes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
