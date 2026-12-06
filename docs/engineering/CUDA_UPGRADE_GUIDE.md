# CrowdDNA — CUDA Upgrade Guide

**Document Identifier:** `CROWDNA-ENG-CUDA-UPGRADE-001`  
**Task:** Backlog Item B-02  
**Status:** DOCUMENTED — upgrade execution requires user authorization  
**Last Updated:** 2026-11-29

---

## 1. Current Hardware & Runtime State

| Item | Verified Value |
| :--- | :--- |
| Host GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Compute Capability | sm_120 (Blackwell architecture) |
| Installed PyTorch | `2.2.1+cu121` |
| Installed CUDA | 12.1 |
| PyTorch arch list | `sm_50, sm_60, sm_61, sm_70, sm_75, sm_80, sm_86, sm_90` |
| sm_120 in arch list | **NO** |
| CUDA tensor execution | **BLOCKED** (kernel image not available for sm_120) |
| Active runtime | CPU fallback via `get_safe_device()` |
| CPU inference throughput | 8.12–10.51 FPS @ imgsz 1280 |
| Real-time target | 25 FPS (not met) |

**Diagnostic confirmation command:**
```powershell
cd "C:\Users\piyus\Downloads\CrowdDNA-M4"
python -c "import torch; c = torch.cuda.get_device_capability(0); sm = f'sm_{c[0]}{c[1]}'; al = torch.cuda.get_arch_list(); print('GPU:', torch.cuda.get_device_name(0)); print('Cap:', sm); print('In arch list:', sm in al)"
```
Expected output on current machine:
```
GPU: NVIDIA GeForce RTX 5050 Laptop GPU
Cap: sm_120
In arch list: False
```

---

## 2. Upgrade Options

### OPTION A — PyTorch Nightly with CUDA 12.8 (Preferred for Full GPU Support)

**Requirement:** CUDA Toolkit 12.8 installed on host (from NVIDIA website).  
**Expected outcome:** Full GPU inference on sm_120; projected > 100 FPS at 1280px input (TensorRT further boosts this).

**Step 1 — Verify CUDA 12.8 is available on the host:**
```powershell
nvcc --version
# Should show CUDA 12.8 or higher
nvidia-smi
# Should show Driver Version ≥ 550.x for CUDA 12.8 compatibility
```

**Step 2 — Create a clean virtual environment (do not modify global Python):**
```powershell
python -m venv .venv-cu128
.venv-cu128\Scripts\Activate.ps1
```

**Step 3 — Install PyTorch Nightly with CUDA 12.8:**
```powershell
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

**Step 4 — Validate sm_120 is now supported:**
```powershell
python -c "import torch; c = torch.cuda.get_device_capability(0); sm = f'sm_{c[0]}{c[1]}'; al = torch.cuda.get_arch_list(); print('sm_120 in arch list:', sm in al); probe = torch.zeros(1, device='cuda'); _ = (probe+1).cpu(); print('CUDA probe: OK')"
```

**Step 5 — Install remaining dependencies:**
```powershell
pip install ultralytics scipy numpy opencv-python fastapi uvicorn
```

**Step 6 — Run test suite to confirm all 823 tests still pass:**
```powershell
cd "C:\Users\piyus\Downloads\CrowdDNA-M4"
python -m pytest tests/ -rs
```

**Estimated throughput with CUDA on sm_120:** Based on RTX 5050 Laptop performance class (similar to RTX 4060 Mobile): YOLOv8n at 1280px expected ≈ 60–90 FPS. With TensorRT FP16 export: ≈ 120–160 FPS.

---

### OPTION B — ONNX Runtime with GPU Execution Provider

**Requirement:** CUDA 12.x + cuDNN 9.x installed. No PyTorch CUDA dependency.  
**Expected outcome:** GPU inference via ONNX Runtime; avoids PyTorch arch list restriction.

**Step 1 — Export YOLOv8n to ONNX (CPU-only, no CUDA required):**
```powershell
cd "C:\Users\piyus\Downloads\CrowdDNA-M4"
python scripts/export_deployment_model.py
# Or via Ultralytics CLI:
yolo export model=yolov8n.pt format=onnx imgsz=1280 dynamic=True
```

**Step 2 — Install ONNX Runtime GPU:**
```powershell
pip install onnxruntime-gpu
# Requires cuDNN 9.x — check: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
```

**Step 3 — Validate ONNX GPU execution:**
```python
import onnxruntime as ort
providers = ort.get_available_providers()
print("Providers:", providers)  # Should include 'CUDAExecutionProvider'

session = ort.InferenceSession("models/crowddna_yolov8n_1280.onnx",
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
```

**Estimated throughput:** ONNX Runtime + CUDA on RTX 5050 Laptop: ≈ 40–70 FPS at 1280px.

---

### OPTION C — CPU-Optimized Inference (No GPU Required)

**Requirement:** None — works with current installation.  
**Expected outcome:** Better CPU throughput by reducing input resolution or using smaller model.

**Sub-option C1 — Reduce input resolution (640px instead of 1280px):**
```python
# In detection config, change imgsz from 1280 to 640:
model.predict(source=frame, imgsz=640, conf=0.25)
```
Expected CPU throughput at 640px: ≈ 22–28 FPS.  
Tradeoff: Small pedestrian recall drops (esp. at 1920×1080 inputs where 640px scaling loses detail).

**Sub-option C2 — Use quantized / lighter model:**
```powershell
# Export YOLOv8n to ONNX with INT8 quantization
yolo export model=yolov8n.pt format=onnx imgsz=1280 int8=True
```
Expected CPU throughput with INT8 ONNX: ≈ 15–25 FPS.

---

## 3. Validation Protocol After Upgrade

After any upgrade, run the full regression to confirm no behavioral change:

```powershell
cd "C:\Users\piyus\Downloads\CrowdDNA-M4"

# 1. Backend tests
ruff check .
python -m pytest tests/ -rs

# 2. Device probe test
python -c "from crowdflow_dna.device import get_safe_device, get_device_diagnostics; d = get_safe_device(); print('Active device:', d); diag = get_device_diagnostics(); print('CUDA probe ok:', diag.get('cuda_probe_ok'))"

# 3. Single-frame inference sanity check
python -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); import numpy as np; frame = np.zeros((720, 1280, 3), dtype='uint8'); r = m.predict(frame, imgsz=640, conf=0.25, verbose=False); print('Inference OK, detections:', len(r[0].boxes))"

# 4. PETS09 counting regression (must remain MAE ≤ 0.40, Bias ≤ +0.25)
python scripts/evaluate_m5_dense_perception.py --sequence PETS09-S2L1 --frames 401-795

# 5. Frontend
cd frontend && npx vitest run && npx tsc -b
```

---

## 4. Decision Recommendation

| Option | GPU Required | Setup Complexity | Expected FPS (1280px) | Recommended? |
| :--- | :---: | :---: | :---: | :---: |
| A — PyTorch Nightly cu128 | Yes (CUDA 12.8) | Medium | 60–160 FPS | ✅ Best long-term |
| B — ONNX Runtime GPU | Yes (cuDNN 9.x) | Low-Medium | 40–70 FPS | ✅ Good fallback |
| C1 — CPU 640px | No | Minimal | 22–28 FPS | ⚠️ Near real-time |
| C2 — CPU INT8 ONNX | No | Low | 15–25 FPS | ⚠️ Below target |

> [!WARNING]
> Do not upgrade the system Python environment without first creating a virtual environment.
> Do not modify the M3 or original CrowdDNA worktrees as part of an upgrade.
> Run the full regression test suite after any PyTorch version change before claiming correctness.
