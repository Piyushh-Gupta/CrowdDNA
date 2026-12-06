"""Profile CPU latency/memory and export CSRNet to ONNX with numerical validation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import psutil
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdflow_dna.density.csrnet import CSRNet, CSRNetDensityEstimator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("csrnet_profiler")


def get_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def main():
    logger.info("Starting CSRNet Profiling and ONNX Export...")
    weights_path = ROOT / "models" / "density" / "csrnet_shanghaitech.pth"
    onnx_path = ROOT / "models" / "density" / "csrnet_shanghaitech.onnx"

    # 1. Profile Memory
    rss_start = get_rss_mb()
    _ = CSRNetDensityEstimator(weights_path=weights_path, target_resolution=(640, 360))
    rss_loaded = get_rss_mb()
    logger.info("RSS Start: %.2f MB | RSS Loaded: %.2f MB (Model footprint: %.2f MB)",
                rss_start, rss_loaded, rss_loaded - rss_start)

    # 2. Profile Latency across Resolutions (Cold-Start vs Steady-State)
    sample_img_path = ROOT / "data" / "raw" / "mot20" / "train" / "MOT20-02" / "img1" / "001501.jpg"
    img = Image.open(sample_img_path).convert("RGB")

    resolutions = [
        ("native_1080p", (1920, 1080)),
        ("hd_720p", (1280, 720)),
        ("optimized_360p", (640, 360)),
        ("lowres_270p", (480, 270)),
    ]

    latency_records = {}

    for name, res in resolutions:
        est = CSRNetDensityEstimator(weights_path=weights_path, target_resolution=res)
        
        # Cold start (first inference)
        t0 = time.perf_counter()
        cold_res = est.estimate(img)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        # Steady state (average over 5 warm iterations)
        warm_times = []
        counts = []
        for _ in range(5):
            t_warm = time.perf_counter()
            r = est.estimate(img)
            warm_times.append((time.perf_counter() - t_warm) * 1000.0)
            counts.append(r.estimated_count)

        steady_ms = float(np.mean(warm_times))
        std_ms = float(np.std(warm_times))
        steady_fps = 1000.0 / max(1e-6, steady_ms)

        latency_records[name] = {
            "resolution": list(res),
            "cold_start_ms": round(cold_ms, 2),
            "steady_state_mean_ms": round(steady_ms, 2),
            "steady_state_std_ms": round(std_ms, 2),
            "steady_state_fps": round(steady_fps, 2),
            "predicted_count": round(float(np.mean(counts)), 2),
            "output_shape": list(cold_res.output_resolution),
        }
        logger.info("%-15s (%dx%d) -> Cold: %6.1fms | Steady: %6.1fms (%.2f FPS) | Count: %.2f",
                    name, res[0], res[1], cold_ms, steady_ms, steady_fps, float(np.mean(counts)))

    rss_post_inference = get_rss_mb()

    # 3. Export to ONNX
    logger.info("Exporting CSRNet to ONNX at %s...", onnx_path)
    model = CSRNet()
    ckpt = torch.load(weights_path, map_location="cpu")
    clean_state = {k.replace("module.", ""): v for k, v in ckpt.items()}
    model.load_state_dict(clean_state, strict=True)
    model.eval()

    # Create dummy input with dynamic axes for flexible resolution
    dummy_input = torch.randn(1, 3, 360, 640)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["density_map"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "density_map": {0: "batch_size", 2: "map_height", 3: "map_width"},
        },
    )
    logger.info("ONNX export complete. Validating ONNX model graph...")
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    onnx_size_bytes = onnx_path.stat().st_size
    logger.info("ONNX model valid. File size: %d bytes (%.2f MB)", onnx_size_bytes, onnx_size_bytes / (1024 * 1024))

    # 4. Numerical Equivalence & Benchmark: PyTorch vs ONNX Runtime
    logger.info("Benchmarking ONNX Runtime and verifying numerical equivalence...")
    ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # Prepare normalized input tensor from PIL image
    img_resized = img.resize((640, 360), Image.BILINEAR)
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    # Normalize with ImageNet mean/std
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm_img = (img_np - mean) / std
    norm_img = np.transpose(norm_img, (2, 0, 1))  # [3, H, W]
    ort_input = np.expand_dims(norm_img, axis=0)  # [1, 3, H, W]

    # PyTorch inference
    with torch.no_grad():
        pyt_tensor = torch.from_numpy(ort_input)
        pyt_out = model(pyt_tensor).clamp(min=0.0).numpy()
        pyt_count = float(np.sum(pyt_out))

    # ONNX Runtime inference
    t0_ort = time.perf_counter()
    ort_out = ort_session.run(["density_map"], {"input": ort_input})[0]
    ort_out = np.clip(ort_out, a_min=0.0, a_max=None)
    ort_cold_ms = (time.perf_counter() - t0_ort) * 1000.0
    ort_count = float(np.sum(ort_out))

    # Measure ONNX Runtime steady state
    ort_warm_times = []
    for _ in range(5):
        t = time.perf_counter()
        _ = ort_session.run(["density_map"], {"input": ort_input})[0]
        ort_warm_times.append((time.perf_counter() - t) * 1000.0)
    ort_steady_ms = float(np.mean(ort_warm_times))

    # Numerical differences
    max_abs_diff = float(np.max(np.abs(pyt_out - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(pyt_out - ort_out)))
    count_diff = abs(pyt_count - ort_count)

    logger.info("Numerical Parity: PyTorch Count=%.4f | ONNX Count=%.4f | Diff=%.6f", pyt_count, ort_count, count_diff)
    logger.info("Max Pixel Diff: %.6e | Mean Pixel Diff: %.6e", max_abs_diff, mean_abs_diff)
    logger.info("Latency @ 640x360: PyTorch Steady=%.1fms (%.2f FPS) vs ORT Steady=%.1fms (%.2f FPS)",
                latency_records["optimized_360p"]["steady_state_mean_ms"],
                latency_records["optimized_360p"]["steady_state_fps"],
                ort_steady_ms,
                1000.0 / max(1e-6, ort_steady_ms))

    # Save complete profiling report
    profile_artifact = {
        "title": "CSRNet Runtime Profiling and ONNX Export Verification",
        "date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "memory_profile_mb": {
            "rss_start": round(rss_start, 2),
            "rss_model_loaded": round(rss_loaded, 2),
            "model_memory_delta": round(rss_loaded - rss_start, 2),
            "rss_post_inference": round(rss_post_inference, 2),
        },
        "latency_by_resolution": latency_records,
        "onnx_export": {
            "onnx_path": str(onnx_path.relative_to(ROOT)),
            "onnx_size_bytes": onnx_size_bytes,
            "opset_version": 14,
            "providers": ["CPUExecutionProvider"],
            "numerical_equivalence": {
                "pytorch_predicted_count": round(pyt_count, 4),
                "onnx_predicted_count": round(ort_count, 4),
                "count_absolute_difference": round(count_diff, 6),
                "max_pixel_absolute_difference": max_abs_diff,
                "mean_pixel_absolute_difference": mean_abs_diff,
                "parity_verified": bool(count_diff < 1e-3 and max_abs_diff < 1e-4),
            },
            "onnx_runtime_performance_360p": {
                "cold_start_ms": round(ort_cold_ms, 2),
                "steady_state_ms": round(ort_steady_ms, 2),
                "steady_state_fps": round(1000.0 / max(1e-6, ort_steady_ms), 2),
                "speedup_vs_pytorch": round(latency_records["optimized_360p"]["steady_state_mean_ms"] / max(1e-6, ort_steady_ms), 2),
            },
        },
    }

    out_file = ROOT / "data" / "experiments" / "diagnostics" / "csrnet_profiling_and_onnx_verification.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(profile_artifact, f, indent=2)

    logger.info("Saved profiling and ONNX artifact to %s", out_file)


if __name__ == "__main__":
    main()
