"""Dedicated hardware profiling for PyTorch CPU, ONNX Runtime CPU, and GPU on Mall resolution."""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from PIL import Image  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from crowdflow_dna.density.csrnet import CSRNetDensityEstimator  # noqa: E402
from crowdflow_dna.device import get_safe_device  # noqa: E402
WEIGHTS_PATH = ROOT / "models" / "density" / "csrnet_shanghaitech.pth"
ONNX_PATH = ROOT / "models" / "density" / "csrnet_shanghaitech.onnx"
SAMPLE_IMG_PATH = ROOT / "data" / "raw" / "mall" / "mall_dataset" / "frames" / "seq_000001.jpg"


def get_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def main():
    img = Image.open(SAMPLE_IMG_PATH).convert("RGB")
    w, h = img.size  # 640, 480
    img_np = np.asarray(img)

    print("=================================================================")
    print("           HARDWARE & RUNTIME EXECUTION PROFILING               ")
    print("=================================================================")

    # 1. Device check
    safe_device = get_safe_device()
    print(f"Host Safe Device: {safe_device}")
    cuda_available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {cuda_available}")
    if cuda_available:
        dev_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"Detected GPU: {dev_name} (Compute Capability: sm_{cap[0]}{cap[1]})")
        try:
            # Test allocating tensor on CUDA
            t = torch.randn(1, 3, 480, 640, device="cuda")
            _ = torch.nn.functional.conv2d(t, torch.randn(64, 3, 3, 3, device="cuda"))
            print("CUDA Execution Test: SUCCESS")
        except Exception as e:
            print(f"CUDA Execution Test: FAILED ({type(e).__name__}: {e})")

    # 2. PyTorch CPU Native (640x480)
    rss_before = get_rss_mb()
    pyt_est = CSRNetDensityEstimator(weights_path=WEIGHTS_PATH, target_resolution=(640, 480))
    rss_loaded = get_rss_mb()

    # Cold start
    t0 = time.perf_counter()
    r_cold = pyt_est.estimate(img)
    pyt_cold_ms = (time.perf_counter() - t0) * 1000.0

    # Steady state (10 warm runs)
    pyt_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = pyt_est.estimate(img)
        pyt_times.append((time.perf_counter() - t0) * 1000.0)
    pyt_steady_ms = float(np.mean(pyt_times))

    # 3. ONNX Runtime CPU Native (640x480)
    ort_sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    norm_img = (img_np.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    ort_tensor = np.transpose(norm_img, (2, 0, 1))[None, ...]

    # Cold start
    t0 = time.perf_counter()
    out = ort_sess.run(["density_map"], {"input": ort_tensor})[0]
    ort_cold_ms = (time.perf_counter() - t0) * 1000.0

    # Steady state (10 warm runs)
    ort_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        out = ort_sess.run(["density_map"], {"input": ort_tensor})[0]
        ort_times.append((time.perf_counter() - t0) * 1000.0)
    ort_steady_ms = float(np.mean(ort_times))

    # Numerical difference
    pyt_count = r_cold.estimated_count
    ort_count = float(np.sum(np.clip(out, 0, None)))
    count_diff = abs(pyt_count - ort_count)

    print("\n--- Benchmark Results (Mall Native Resolution: 640x480) ---")
    print(f"Memory RSS (Initial): {rss_before:.2f} MB")
    print(f"Memory RSS (Loaded):  {rss_loaded:.2f} MB (Footprint: {rss_loaded - rss_before:.2f} MB)")
    print(f"PyTorch CPU (Cold Start):   {pyt_cold_ms:.2f} ms ({1000.0/pyt_cold_ms:.2f} FPS)")
    print(f"PyTorch CPU (Steady State): {pyt_steady_ms:.2f} ms ({1000.0/pyt_steady_ms:.2f} FPS)")
    print(f"ONNX CPU (Cold Start):      {ort_cold_ms:.2f} ms ({1000.0/ort_cold_ms:.2f} FPS)")
    print(f"ONNX CPU (Steady State):    {ort_steady_ms:.2f} ms ({1000.0/ort_steady_ms:.2f} FPS)")
    print(f"ONNX Speedup over PyTorch:  {pyt_steady_ms / ort_steady_ms:.2f}x")
    print(f"PyTorch vs ONNX Count Diff: {count_diff:.6f} (PyTorch: {pyt_count:.4f}, ONNX: {ort_count:.4f})")
    print("=================================================================")


if __name__ == "__main__":
    main()
