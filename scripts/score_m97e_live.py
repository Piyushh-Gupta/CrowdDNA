"""Score live streams on verified paired source frames and expose selection coverage."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from typing import Any

from scripts.compare_m7 import _accuracy, _ground_truth, _indicator_agreement
from scripts.compare_m8_live import _payload


def source_rows(path: Path) -> dict[int, dict[str, Any]]:
    """Read detailed, valid first-pass rows with strictly aligned frame identities."""
    selected: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            observed = row.get("measurement")
            if row["epoch"] != 1 or observed is None or not observed["valid"]:
                continue
            index = row["source_frame_index"]
            if (index in selected or (selected and index <= next(reversed(selected)))
                    or observed["source_frame_index"] != index
                    or any(track["frame"] != index for track in observed["tracks"])):
                raise ValueError(f"Source frame verification failed for {path}, frame {index}")
            selected[index] = row
    return selected


def align_source_frames(
    reference: dict[int, dict[str, Any]], candidate: dict[int, dict[str, Any]],
    verified_grid: dict[int, float] | None = None,
) -> tuple[set[int], set[int]]:
    """Check nominal source timestamps and identical frozen detector evidence."""
    common = set(reference) & set(candidate)
    certified = set()
    for frame in common:
        a, b = reference[frame], candidate[frame]
        left = a["measurement"]["source_timestamp_s"]
        right = b["measurement"]["source_timestamp_s"]
        timestamps_match = left is not None and left == right
        if verified_grid is not None and frame in verified_grid:
            expected = verified_grid[frame]
            timestamps_match = (left is None or abs(left - expected) < 1e-6) and (
                right is None or abs(right - expected) < 1e-6
            )
        if timestamps_match and a["raw_detections"] == b["raw_detections"]:
            certified.add(frame)
    return certified, common - certified


def verified_prefix(reference: Path, candidate: Path, frames: int) -> dict[int, float]:
    """Verify identical decoded BGR frames and media PTS for a bounded prefix."""
    from fractions import Fraction

    def digest(path: Path) -> tuple[Fraction, list[tuple[int, str]]]:
        cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-map", "0:v:0",
               "-pix_fmt", "bgr24", "-threads", "1", "-frames:v",
               str(frames), "-f", "framemd5", "-"]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=180)
        lines = result.stdout.splitlines()
        base = Fraction(next(line.split()[-1] for line in lines if line.startswith("#tb 0:")))
        rows = [(int(fields[2]), fields[-1].strip()) for line in lines if line and not line.startswith("#")
                for fields in (line.split(","),)]
        return base, rows

    base, rows = digest(reference)
    if len(rows) != frames or (base, rows) != digest(candidate):
        raise ValueError("Decoded source fingerprints or media PTS did not match")
    if any(right[0] <= left[0] for left, right in zip(rows, rows[1:])):
        raise ValueError("Source PTS must increase strictly")
    return {index: float((pts - rows[0][0]) * base) for index, (pts, _) in enumerate(rows, 1)}


def main() -> None:
    """Score all observed frames and report explicitly verified paired coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-media", type=Path, nargs=2, metavar=("REFERENCE", "CANDIDATE"),
                        help="Verify the complete prefix directly when replay telemetry lacks nominal PTS.")
    args = parser.parse_args()
    if args.expected_frames < 1:
        parser.error("--expected-frames must be positive")
    rows = {name: source_rows(getattr(args, name)) for name in ("reference", "candidate")}
    if any(max(values, default=0) > args.expected_frames for values in rows.values()):
        parser.error("Telemetry exceeds the annotated source prefix")
    grid = verified_prefix(*args.verify_media, args.expected_frames) if args.verify_media else None
    certified, mismatch = align_source_frames(rows["reference"], rows["candidate"], grid)
    truth = _ground_truth(args.sequence, Path("data/raw/pets2009/gt/gt.txt"), args.mot_root)
    result = dict(
        sequence=args.sequence, expected_source_frames=args.expected_frames,
        frame_identity="decoded_prefix_pts_and_boxes" if grid is not None else "telemetry_pts_and_boxes",
        observed={name: len(values) for name, values in rows.items()},
        coverage={name: len(values)/args.expected_frames for name, values in rows.items()},
        certified_shared=len(certified), certified_source_coverage=len(certified)/args.expected_frames,
        common_id_mismatches=sorted(mismatch), reference_only=len(set(rows["reference"])-set(rows["candidate"])),
        candidate_only=len(set(rows["candidate"])-set(rows["reference"])), shared_ids=sorted(certified),
        all_observed={name: _accuracy(_payload(values, set(values)), truth) if values else None
                      for name, values in rows.items()},
        matched=None, margins_pass=False,
    )
    if certified:
        left, right = (_payload(rows[label], certified) for label in ("reference", "candidate"))
        b, c = (_accuracy(payload, truth) for payload in (left, right))
        delta = {key: c[key]-b[key] for key in b}
        indicators = _indicator_agreement(left["timeline"], right["timeline"])
        eligible = Counter(row["indicator_id"] for entry in left["timeline"] for row in entry["indicators"]
                           if row["state"] != "INSUFFICIENT_DATA")
        result["matched"] = dict(reference=b, candidate=c, delta=delta, indicators=indicators,
                                 eligible_indicator_observations=eligible)
        result["margins_pass"] = (
            len(certified) >= 30 and not mismatch and delta["ap50"] >= -.005 and delta["hota"] >= -.01
            and delta["idf1"] >= -.01 and delta["wape_pct"] <= 1
            and bool(indicators) and all(score >= .99 for score in indicators.values())
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
