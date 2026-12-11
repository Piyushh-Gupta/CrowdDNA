"""Capture the frozen M9.7B detection cache from public benchmark image sequences."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import cv2
import numpy as np

from crowdflow_dna import config
from crowdflow_dna.benchmark.mot_loader import parse_seqinfo
from crowdflow_dna.detection.detector import Yolov8Detector

WEIGHTS_SHA256 = "268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d"


def capture(sequence: str, root: Path, first: int, output: Path, detector: Yolov8Detector) -> None:
    """Decode each fixed-stride image and write the ordered detections and input fingerprints."""
    meta = parse_seqinfo(root / "seqinfo.ini")
    image_root = root / meta.im_dir
    if not image_root.is_dir():
        image_root = root  # PETS View 001 stores JPEGs alongside seqinfo.ini.
    frames = []
    images = sha256()
    for frame in range(first, meta.seq_length + 1, config.FRAME_SAMPLE_RATE):
        path = image_root / f"{frame:06d}{meta.im_ext}"
        data = path.read_bytes()
        images.update(frame.to_bytes(4, "big"))
        images.update(sha256(data).digest())
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (meta.im_height, meta.im_width):
            raise ValueError(f"Unable to decode benchmark frame at its source dimensions: {path}")
        frames.append({"frame": frame, "time_s": (frame - 1) / meta.frame_rate,
                       "detections": detector.detect(bgr)})
        if len(frames) % 100 == 0:
            print(sequence, frame, flush=True)
    result = dict(sequence=sequence, width=meta.im_width, height=meta.im_height, fps=meta.frame_rate,
                  step=config.FRAME_SAMPLE_RATE, decoder=f"OpenCV {cv2.__version__} JPEG",
                  weights_sha256=WEIGHTS_SHA256, image_manifest_sha256=images.hexdigest(),
                  detector=dict(model=Path(detector.model_path).name, confidence=.12, iou=.65, max_det=1000,
                                imgsz=1600, device=detector.device, precision="fp32", batch=1), frames=frames)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(output)
    print(sequence, len(frames), "finished", flush=True)


def main() -> None:
    """Capture development and locked validation inputs without scoring them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mot-root", type=Path, required=True)
    parser.add_argument("--pets-images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = Path(config.DETECTOR_MODEL_PATH)
    with weights.open("rb") as checkpoint:
        if file_digest(checkpoint, "sha256").hexdigest() != WEIGHTS_SHA256:
            parser.error("The detector weights differ from the M9.7A frozen checkpoint")
    detector = Yolov8Detector(str(weights))
    if (not detector.device.startswith("cuda") or detector.half
            or (detector.imgsz, detector._confidence_threshold, detector.iou_threshold, detector.max_det)
            != (1600, .12, .65, 1000) or config.FRAME_SAMPLE_RATE != 3):
        parser.error("The detector runtime differs from the M9.7A frozen configuration")
    args.out.mkdir(parents=True, exist_ok=True)
    for sequence, root, first in (
        ("MOT20-01", args.mot_root / "MOT20-01", 1),
        ("MOT20-02", args.mot_root / "MOT20-02", 1),
        ("PETS2009", args.pets_images, 1),
        ("MOT20-03", args.mot_root / "MOT20-03", 91),
        ("MOT20-05", args.mot_root / "MOT20-05", 91),
    ):
        output = args.out / f"{sequence}.json"
        if output.exists():
            parser.error(f"Output already exists: {output}")
        capture(sequence, root, first, output, detector)


if __name__ == "__main__":
    main()
