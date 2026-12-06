#!/usr/bin/env python3
"""CrowdDNA — Unified One-Command Local Product Launcher.

Orchestrates local application startup for CrowdDNA on the user's HP Omen laptop:
1. Validates Python environment, PyTorch, GPU architecture, and safe CPU fallback.
2. Verifies FFmpeg and model checkpoints (YOLOv8, CSRNet ONNX).
3. Ensures persistent job storage directory exists.
4. Starts the FastAPI backend server (port 8000).
5. Optionally spawns the Vite frontend dev server (port 5173) or serves compiled UI.
6. Automatically opens the application in the default web browser.
7. Handles clean, graceful shutdown on Ctrl+C.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request
import webbrowser


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Check whether a local TCP port is already bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def check_environment() -> None:
    """Validate runtime environment, hardware, dependencies, and model checkpoints."""
    print("=" * 72)
    print(" CROWDNA — REAL-WORLD CROWD INTELLIGENCE PLATFORM")
    print(" Local Product Deployment & Execution Environment Check")
    print("=" * 72)

    # 1. Python version check
    py_ver = sys.version_info
    print(f"[*] Python Version: {py_ver.major}.{py_ver.minor}.{py_ver.micro} ({sys.executable})")
    if py_ver < (3, 10):
        print("[!] ERROR: CrowdDNA requires Python 3.10 or newer.")
        sys.exit(1)

    # 2. PyTorch & Compute Hardware Diagnostics
    try:
        import torch
        from crowdflow_dna.device import get_safe_device

        safe_dev = get_safe_device()
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "None"
        print(f"[*] PyTorch Version: {torch.__version__}")
        print(f"[*] CUDA Available: {cuda_avail} (Detected GPU: {gpu_name})")
        print(f"[*] Safe Execution Device: {safe_dev}")
        if cuda_avail and "5050" in gpu_name:
            if safe_dev == "cuda":
                print("    -> GPU Acceleration ACTIVE on RTX 5050 Laptop GPU (sm_120 via CUDA 12.8 runtime)!")
            else:
                print("    -> Note: RTX 5050 (Blackwell sm_120) safely routed via CPU fallback to protect stability.")
    except Exception as exc:
        print(f"[!] Warning: Device diagnostic probe raised: {exc}")

    # 3. FFmpeg Verification
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        print(f"[*] FFmpeg Binary: Found ({ffmpeg_path})")
    else:
        print("[!] Warning: ffmpeg executable not found in PATH. Video encoding may fail.")

    # 4. Checkpoints Verification
    csrnet_onnx = Path("models/density/csrnet_shanghaitech.onnx")
    csrnet_pth = Path("models/density/csrnet_shanghaitech.pth")
    if csrnet_onnx.is_file():
        size_mb = csrnet_onnx.stat().st_size / (1024 * 1024)
        print(f"[*] CSRNet Density Checkpoint: Found ({csrnet_onnx}, {size_mb:.2f} MB)")
    elif csrnet_pth.is_file():
        size_mb = csrnet_pth.stat().st_size / (1024 * 1024)
        print(f"[*] CSRNet Density Checkpoint: Found ({csrnet_pth}, {size_mb:.2f} MB)")
    else:
        print("[!] Note: CSRNet checkpoint not found at models/density/. Discrete tracking active.")

    # 5. Persistent Storage
    jobs_dir = Path("data/jobs")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    existing_jobs = list(jobs_dir.glob("*/job.json"))
    print(f"[*] Persistent Job Storage: Ready ({jobs_dir.resolve()}, {len(existing_jobs)} saved jobs)")

    # 6. Frontend Dist Check
    dist_index = Path("frontend/dist/index.html")
    if dist_index.is_file():
        print(f"[*] Compiled Frontend Assets: Found ({dist_index})")
    else:
        print("[!] Note: frontend/dist not built. Run 'npm run build' or use '--dev' for Vite server.")

    print("-" * 72)


def wait_for_backend(url: str, timeout_seconds: float = 15.0) -> bool:
    """Poll backend health endpoint until responsive or timeout expires."""
    start_time = time.time()
    while time.time() - start_time < timeout_seconds:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> None:
    """Launch backend, frontend, and open the application in browser."""
    parser = argparse.ArgumentParser(description="CrowdDNA One-Command Local Startup")
    parser.add_argument("--host", default="127.0.0.1", help="Backend host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Backend port (default: 8000)")
    parser.add_argument("--dev", action="store_true", help="Launch Vite dev server on port 5173 for live hot-reload")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically launch web browser")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution even if GPU environment is available")
    args = parser.parse_args()

    # Automatic GPU environment detection and re-exec if not in GPU env
    if not args.cpu and "venv-gpu" not in sys.executable.lower():
        candidates = [
            Path("../CrowdDNA/.venv-gpu/Scripts/python.exe"),
            Path(".venv-gpu/Scripts/python.exe"),
        ]
        for cand in candidates:
            if cand.is_file():
                gpu_py = str(cand.resolve())
                print(f"[*] Detected GPU-accelerated environment with sm_120 support: {gpu_py}")
                print("[*] Re-launching with GPU environment...")
                ret = subprocess.call([gpu_py, str(Path(__file__).resolve())] + sys.argv[1:])
                sys.exit(ret)

    check_environment()

    backend_port = args.port
    if is_port_in_use(backend_port, args.host):
        print(f"[!] Warning: Port {backend_port} is already in use. Attempting to connect to existing backend.")
    
    processes: list[subprocess.Popen[Any]] = []

    try:
        # Start FastAPI Backend via uvicorn
        print(f"[*] Starting CrowdDNA FastAPI backend on http://{args.host}:{backend_port} ...")
        backend_cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "crowdflow_dna.api.app:app",
            "--host",
            args.host,
            "--port",
            str(backend_port),
            "--log-level",
            "info",
        ]
        backend_env = dict(os.environ)
        if not args.dev:
            backend_env["CROWDDNA_SERVE_STATIC"] = "1"
        backend_proc = subprocess.Popen(backend_cmd, env=backend_env)
        processes.append(backend_proc)

        backend_url = f"http://{args.host}:{backend_port}"
        print(f"[*] Waiting for backend health probe at {backend_url}/health ...")
        if wait_for_backend(backend_url):
            print("[✓] Backend is healthy and ready to accept crowd analysis jobs!")
        else:
            print("[!] Warning: Backend probe timed out. Continuing startup...")

        # Determine target browser URL
        target_url = backend_url
        if args.dev:
            print("[*] Launching Vite frontend dev server on http://localhost:5173 ...")
            npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
            frontend_proc = subprocess.Popen(
                [npm_cmd, "run", "dev"],
                cwd=str(Path("frontend").resolve()),
            )
            processes.append(frontend_proc)
            target_url = "http://localhost:5173"
            time.sleep(1.5)
        else:
            dist_index = Path("frontend/dist/index.html")
            if dist_index.is_file():
                target_url = f"http://{args.host}:{backend_port}/"
            else:
                target_url = f"http://{args.host}:{backend_port}/docs"

        # Open web browser
        if not args.no_browser:
            print(f"[*] Opening browser to {target_url} ...")
            try:
                webbrowser.open(target_url)
            except Exception as b_exc:
                print(f"[!] Could not auto-launch browser: {b_exc}")

        print("=" * 72)
        print(" CROWDNA IS LIVE AND RUNNING!")
        print(f" • Web Command Center:   {target_url}")
        print(f" • REST API Docs:        {backend_url}/docs")
        print(f" • Health Diagnostics:   {backend_url}/health")
        print(" Press Ctrl+C at any time to gracefully stop the application.")
        print("=" * 72)

        # Keep parent process alive to monitor children
        while True:
            for p in processes:
                if p.poll() is not None:
                    print(f"[!] A child process exited with code {p.returncode}. Shutting down...")
                    return
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\n[*] Received shutdown signal. Terminating CrowdDNA services cleanly...")
    finally:
        for p in processes:
            try:
                p.terminate()
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        print("[✓] All CrowdDNA services stopped safely.")


if __name__ == "__main__":
    main()
