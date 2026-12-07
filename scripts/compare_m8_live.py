"""Compare first-epoch live observations on identical source frame IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.compare_m7 import _accuracy, _ground_truth, _indicator_agreement


def _read(path: Path) -> dict[int, dict[str, Any]]:
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    selected = {}
    previous = 0
    for row in rows:
        if row["epoch"] != 1 or not row["measurement"]["valid"]:
            continue
        frame = row["source_frame_index"]
        measurement = row["measurement"]
        if frame <= previous or measurement["source_frame_index"] != frame:
            raise ValueError(f"Unordered or inconsistent source frame IDs in {path}")
        if any(box["frame"] != frame for box in measurement["tracks"]):
            raise ValueError(f"MOT rows do not match source frame {frame} in {path}")
        previous = frame
        selected[frame] = row
    return selected


def _payload(rows: dict[int, dict[str, Any]], frames: set[int]) -> dict[str, Any]:
    selected = [rows[index] for index in sorted(frames)]
    return {
        "timeline": [
            {
                "source_frame_index": row["source_frame_index"], "timestamp_s": row["timestamp_s"],
                "density_assisted_count": row["measurement"]["estimated_count"],
                "indicators": row["measurement"]["indicators"],
            }
            for row in selected
        ],
        "mot_predictions": [box for row in selected for box in row["measurement"]["tracks"]],
        "raw_detections": [row["raw_detections"] for row in selected],
    }


def main() -> None:
    """Score each sampling policy on overlapping frames and its full observed set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixed, adaptive = _read(args.fixed), _read(args.adaptive)
    common = fixed.keys() & adaptive.keys()
    if not common:
        raise ValueError("The recordings have no common observed frames.")
    for frame in common:
        left, right = fixed[frame], adaptive[frame]
        left_pts = left["measurement"]["source_timestamp_s"]
        right_pts = right["measurement"]["source_timestamp_s"]
        if left_pts is None or left_pts != right_pts or left["raw_detections"] != right["raw_detections"]:
            raise ValueError(f"Could not verify shared replay frame {frame}")
    truth = _ground_truth(args.sequence, Path("data/raw/pets2009/gt/gt.txt"), args.mot_root)
    shared = [_payload(rows, common) for rows in (fixed, adaptive)]
    b, c = (_accuracy(item, truth) for item in shared)
    delta = {name: c[name] - b[name] for name in b}
    indicators = _indicator_agreement(shared[0]["timeline"], shared[1]["timeline"])
    result = {
        "sequence": args.sequence,
        "fixed_frames": len(fixed), "adaptive_frames": len(adaptive), "shared_frames": len(common),
        "shared_source_frame_ids": sorted(common),
        "frame_accounting": {
            label: {k: list(rows.values())[-1][k] for k in
                    ("captured_frames", "sampling_skips", "dropped_frames", "expired_before_analysis")}
            for label, rows in (("fixed", fixed), ("adaptive", adaptive))
        },
        "matched_frames": {"fixed": b, "adaptive": c, "delta": delta, "indicator_agreement": indicators},
        "all_observed_frames": {
            label: _accuracy(_payload(rows, set(rows)), truth)
            for label, rows in (("fixed", fixed), ("adaptive", adaptive))
        },
        "m7_accuracy_margins_met_on_shared_frames": (
            delta["ap50"] >= -0.005 and delta["hota"] >= -0.01 and delta["idf1"] >= -0.01
            and delta["wape_pct"] <= 1 and all(score >= 0.99 for score in indicators.values())
        ),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
