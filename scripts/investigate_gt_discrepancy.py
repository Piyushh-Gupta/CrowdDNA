"""Diagnostic tool to reconcile MOT20-02 ground-truth count definitions.

Investigates the discrepancy between:
- Benchmark GT mean = 56.620 pedestrians/frame (28,310 instances across frames 1501-2000)
- Full Class-1 GT mean = 78.502 pedestrians/frame (39,251 instances across frames 1501-2000)

Produces:
- Exact annotation counts by class_id, conf flag, and visibility bands.
- Duplicate (frame_id, track_id) check.
- Track continuity check for vis < 0.10 annotations (do they become visible elsewhere?).
- Frame-by-frame records under both definitions.
- Saved artifact: data/experiments/diagnostics/gt_reconciliation_mot20_02.json
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def investigate_mot20_gt(
    gt_path: Path,
    start_frame: int = 1501,
    end_frame: int = 2000,
) -> Dict[str, Any]:
    """Perform comprehensive forensic breakdown of MOT20 gt.txt annotations."""
    if not gt_path.exists():
        raise FileNotFoundError(f"GT file not found: {gt_path}")

    with open(gt_path, "rb") as f:
        gt_sha256 = hashlib.sha256(f.read()).hexdigest()

    class_counts: Counter[int] = Counter()
    conf_counts: Counter[Tuple[int, float]] = Counter()
    vis_band_counts: Counter[str] = Counter()
    all_tracks_high_vis: Set[int] = set()
    low_vis_tracks_in_window: Set[int] = set()
    duplicate_pairs: List[Tuple[int, int]] = []
    seen_pairs: Set[Tuple[int, int]] = set()

    per_frame_full: Dict[int, int] = defaultdict(int)
    per_frame_vis10: Dict[int, int] = defaultdict(int)
    per_frame_all_classes: Dict[int, int] = defaultdict(int)
    low_vis_heights: List[float] = []
    low_vis_in_bounds: int = 0
    low_vis_total: int = 0

    all_rows_in_window = 0

    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.split("#")[0].strip()
            if not line_str:
                continue
            cols = [c.strip() for c in line_str.split(",")]
            if len(cols) < 6:
                continue
            fid = int(float(cols[0]))
            tid = int(float(cols[1]))
            x, y, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
            conf = float(cols[6]) if len(cols) > 6 else 1.0
            cid = int(float(cols[7])) if len(cols) > 7 else 1
            vis = float(cols[8]) if len(cols) > 8 else 1.0

            if cid == 1 and conf > 0 and vis >= 0.30:
                all_tracks_high_vis.add(tid)

            if not (start_frame <= fid <= end_frame):
                continue

            all_rows_in_window += 1
            pair = (fid, tid)
            if pair in seen_pairs:
                duplicate_pairs.append(pair)
            seen_pairs.add(pair)

            class_counts[cid] += 1
            conf_counts[(cid, conf)] += 1
            per_frame_all_classes[fid] += 1

            if cid == 1 and conf > 0:
                per_frame_full[fid] += 1
                if vis == 0.0:
                    vis_band_counts["vis_eq_0.00"] += 1
                elif vis < 0.10:
                    vis_band_counts["vis_0.00_to_0.10"] += 1
                elif vis < 0.30:
                    vis_band_counts["vis_0.10_to_0.30"] += 1
                elif vis < 0.50:
                    vis_band_counts["vis_0.30_to_0.50"] += 1
                else:
                    vis_band_counts["vis_ge_0.50"] += 1

                if vis >= 0.10:
                    per_frame_vis10[fid] += 1
                else:
                    low_vis_total += 1
                    low_vis_tracks_in_window.add(tid)
                    low_vis_heights.append(h)
                    # Check if center is inside 1920x1080 image bounds
                    cx, cy = x + w / 2.0, y + h / 2.0
                    if 0 <= cx <= 1920 and 0 <= cy <= 1080:
                        low_vis_in_bounds += 1

    frames = list(range(start_frame, end_frame + 1))
    full_counts = [per_frame_full[fid] for fid in frames]
    vis10_counts = [per_frame_vis10[fid] for fid in frames]
    diff_counts = [per_frame_full[fid] - per_frame_vis10[fid] for fid in frames]

    tracks_visible_elsewhere = len(low_vis_tracks_in_window & all_tracks_high_vis)

    summary = {
        "experiment_id": "DIAG-GT-RECONCILIATION-MOT20-02",
        "gt_file": str(gt_path),
        "gt_sha256": gt_sha256,
        "frame_range": {"start": start_frame, "end": end_frame, "n_frames": len(frames)},
        "raw_rows_in_window": all_rows_in_window,
        "duplicate_frame_track_pairs": len(duplicate_pairs),
        "class_distribution": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "conf_distribution_by_class": {f"class_{k[0]}_conf_{k[1]}": int(v) for k, v in sorted(conf_counts.items())},
        "class1_active_visibility_bands": dict(vis_band_counts),
        "definitions_comparison": {
            "benchmark_filtered_vis_ge_0.10": {
                "rule": "class_id == 1 and conf > 0 and visibility >= 0.10",
                "total_instances": int(sum(vis10_counts)),
                "mean_per_frame": round(float(np.mean(vis10_counts)), 3),
                "min_per_frame": int(np.min(vis10_counts)),
                "max_per_frame": int(np.max(vis10_counts)),
            },
            "full_class1_unfiltered_vis": {
                "rule": "class_id == 1 and conf > 0 (all visibilities >= 0.0)",
                "total_instances": int(sum(full_counts)),
                "mean_per_frame": round(float(np.mean(full_counts)), 3),
                "min_per_frame": int(np.min(full_counts)),
                "max_per_frame": int(np.max(full_counts)),
            },
            "excluded_heavily_occluded_vis_lt_0.10": {
                "rule": "class_id == 1 and conf > 0 and visibility < 0.10",
                "total_instances": int(sum(diff_counts)),
                "mean_per_frame": round(float(np.mean(diff_counts)), 3),
                "unique_track_ids": len(low_vis_tracks_in_window),
                "tracks_with_high_vis_elsewhere_in_sequence": tracks_visible_elsewhere,
                "pct_tracks_visible_elsewhere": round(
                    100.0 * tracks_visible_elsewhere / max(1, len(low_vis_tracks_in_window)), 2
                ),
                "pct_centers_inside_image_bounds": round(
                    100.0 * low_vis_in_bounds / max(1, low_vis_total), 2
                ),
                "mean_bbox_height_px": round(float(np.mean(low_vis_heights)), 2) if low_vis_heights else 0.0,
            },
        },
        "per_frame_records": [
            {
                "frame_id": fid,
                "full_class1_count": per_frame_full[fid],
                "vis_ge_0.10_count": per_frame_vis10[fid],
                "excluded_vis_lt_0.10_count": per_frame_full[fid] - per_frame_vis10[fid],
                "all_classes_count": per_frame_all_classes[fid],
            }
            for fid in frames
        ],
    }
    return summary


if __name__ == "__main__":
    gt_file = ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-02" / "gt" / "gt.txt"
    out_file = ROOT / "data" / "experiments" / "diagnostics" / "gt_reconciliation_mot20_02.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    res = investigate_mot20_gt(gt_file, 1501, 2000)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "per_frame_records"}, indent=2))
