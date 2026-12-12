"""Capture provenance-pinned, analysis-only detector experiments for M9.7C."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from crowdflow_dna.benchmark.mot_loader import parse_seqinfo
from crowdflow_dna.detection.detector import BoundingBox, Yolov8Detector
from scripts.cache_m97b_detections import WEIGHTS_SHA256

MODELS = {
    "s": ("yolov8s.pt", WEIGHTS_SHA256),
    "n": ("yolov8n.pt", "31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95"),
    "m": ("yolov8m.pt", "6c25b0b63b1a433843f06d821a9ac1deb8d5805f74f0f38772c7308c5adc55a5"),
}
CONFIGURATIONS = {
    "frozen": ("s", 1600, False),
    "res1280": ("s", 1280, False),
    "res1920": ("s", 1920, False),
    "tiles": ("s", 1600, True),
    "nano": ("n", 1600, False),
    "medium": ("m", 1600, False),
}
DEVELOPMENT = ("MOT20-01", "MOT20-02", "PETS2009")
VALIDATION = ("MOT20-03", "MOT20-05")


def model_path(model: str, alternatives: Path) -> tuple[Path, str]:
    """Resolve an explicit checkpoint and verify its digest before loading."""
    name, expected = MODELS[model]
    path = Path(name) if model == "s" else alternatives / name
    with path.open("rb") as checkpoint:
        if file_digest(checkpoint, "sha256").hexdigest() != expected:
            raise ValueError(f"Unverified checkpoint: {path}")
    return path.resolve(), expected


def merge_tiles(boxes: list[BoundingBox], width: int, height: int) -> list[BoundingBox]:
    """Clip translated person boxes and perform stable confidence-ordered global NMS."""
    candidates = sorted(boxes, key=lambda box: -box[4])
    coords = np.asarray([box[:4] for box in candidates], dtype=np.float64).reshape(-1, 4)
    coords[:, ::2] = np.clip(coords[:, ::2], 0, width)
    coords[:, 1::2] = np.clip(coords[:, 1::2], 0, height)
    areas = np.prod(coords[:, 2:] - coords[:, :2], axis=1)
    pending = np.flatnonzero((coords[:, 2:] > coords[:, :2]).all(axis=1))
    kept: list[BoundingBox] = []
    while len(pending) and len(kept) < 1000:
        i = int(pending[0])
        x1, y1, x2, y2 = map(float, coords[i])
        kept.append((x1, y1, x2, y2, candidates[i][4], 0))
        remaining = pending[1:]
        upper_left = np.maximum(coords[i, :2], coords[remaining, :2])
        lower_right = np.minimum(coords[i, 2:], coords[remaining, 2:])
        intersection = np.prod(np.maximum(0, lower_right - upper_left), axis=1)
        union = areas[i] + areas[remaining] - intersection
        pending = remaining[intersection <= .65 * union]
    return kept


def tiled_detect(
    image: np.ndarray, detect: Callable[[np.ndarray], list[BoundingBox]],
) -> list[BoundingBox]:
    """Score left and right tiles with a 20% full-width overlap, then merge in source coordinates."""
    height, width = image.shape[:2]
    left_end, right_start = (3 * width + 4) // 5, 2 * width // 5
    boxes = []
    for first, last in ((0, left_end), (right_start, width)):
        for x1, y1, x2, y2, confidence, cls in detect(np.ascontiguousarray(image[:, first:last])):
            boxes.append((x1 + first, y1, x2 + first, y2, confidence, cls))
    return merge_tiles(boxes, width, height)


def capture(
    sequence: str, source: Path, first: int, last: int, step: int, candidate: str,
    detector: Yolov8Detector, weights_hash: str, output: Path,
) -> None:
    """Capture a source-aligned cache with image provenance and detection timings."""
    if output.exists():
        raise FileExistsError(output)
    meta = parse_seqinfo(source / "seqinfo.ini")
    image_root = source / meta.im_dir
    if not image_root.is_dir():
        image_root = source
    frame_rows = []
    fingerprint = sha256()
    use_tiles = CONFIGURATIONS[candidate][2]
    started = perf_counter()
    for frame in range(first, min(last, meta.seq_length) + 1, step):
        data = (image_root / f"{frame:06d}{meta.im_ext}").read_bytes()
        fingerprint.update(frame.to_bytes(4, "big"))
        fingerprint.update(sha256(data).digest())
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (meta.im_height, meta.im_width):
            raise ValueError(f"Invalid JPEG dimensions for {sequence} frame {frame}")
        start = perf_counter()
        detections = tiled_detect(image, detector.detect) if use_tiles else detector.detect(image)
        frame_rows.append(dict(frame=frame, time_s=(frame-1)/meta.frame_rate, detections=detections,
                               detector_ms=(perf_counter()-start)*1000))
    payload = dict(sequence=sequence, width=meta.im_width, height=meta.im_height, fps=meta.frame_rate,
                   step=step, candidate=candidate, image_manifest_sha256=fingerprint.hexdigest(),
                   weights_sha256=weights_hash, precision="fp32", imgsz=detector.imgsz, device=detector.device,
                   confidence=.12, nms=.65, max_det=1000, decoder=f"OpenCV {cv2.__version__} JPEG",
                   frames=frame_rows, wall_s=perf_counter()-started)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".tmp").open("w", encoding="utf-8") as stream:
        json.dump(payload, stream)
    output.with_suffix(".tmp").replace(output)
    print(candidate, sequence, len(frame_rows), round(payload["wall_s"], 2), flush=True)


def main() -> None:
    """Capture development, native-cadence diagnostics, or a frozen validation shortlist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "native", "validation"), required=True)
    parser.add_argument("--candidate", choices=CONFIGURATIONS, action="append")
    parser.add_argument("--shortlist", type=Path)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--pets-images", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sequences = DEVELOPMENT
    candidates = args.candidate or list(CONFIGURATIONS)[1:]
    if args.phase == "native":
        candidates, sequences = ["frozen"], ("PETS2009", "MOT20-02")
    if args.phase == "validation":
        if args.shortlist is None or args.candidate:
            parser.error("Locked validation requires the saved development shortlist")
        shortlist = json.loads(args.shortlist.read_text(encoding="utf-8"))
        candidates, sequences = [shortlist["candidate"]], VALIDATION
    if not torch.cuda.is_available():
        parser.error("CUDA is required for these detector comparisons")
    for candidate in candidates:
        model, imgsz, _ = CONFIGURATIONS[candidate]
        path, weights_hash = model_path(model, args.weights)
        detector = Yolov8Detector(str(path), imgsz=imgsz, conf_threshold=.12, iou_threshold=.65, max_det=1000)
        if not detector.device.startswith("cuda") or detector.half:
            raise RuntimeError("Frozen CUDA FP32 runtime is required")
        for name in sequences:
            root = args.pets_images if name == "PETS2009" else args.mot_root / name
            first = 1 if args.phase == "native" and name == "PETS2009" else 91
            last = parse_seqinfo(root / "seqinfo.ini").seq_length if args.phase == "validation" else 270
            step = 1 if args.phase == "native" else 3
            capture(name, root, first, last, step, candidate, detector, weights_hash,
                    args.out / candidate / f"{name}.json")
        del detector
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
