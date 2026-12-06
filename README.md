# CrowdFlow DNA

**Graph-Based Crowd Interaction Modeling for Predictive Risk Classification**

CrowdFlow DNA is an independent portfolio project that analyzes uploaded crowd videos to produce risk-classified outputs. Moving beyond simple occupancy counting, the system detects individuals, constructs a dynamic interaction graph representing spatial and kinematic relationships, and applies a Graph Neural Network (GAT) combined with a temporal model (GRU) to classify localized crowd risk into discrete categories: **Safe**, **Congesting**, and **Critical**.

## Project Status

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Project scaffold & config | ✅ Complete |
| 2 | Video ingestion | ✅ Complete |
| 3 | Detection (YOLOv8) | ✅ Complete |
| 4 | Graph construction (GAT) | ✅ Complete |
| 5 | Synthetic data & training pipeline | ✅ Complete |
| 6 | ByteTrack tracking | ✅ Complete |
| 7 | Pipeline orchestration | ✅ Complete |
| 8 | Gradio UI | ✅ Complete |
| 9 | Final integration (real model) | ✅ Complete |

## Project Architecture (Pipe-and-Filter)
- **Ingestion**: Validates MP4/AVI uploads via FFmpeg (`crowdflow_dna/ingestion/`) and tracks exact 1-based source frame indices and timestamps across sampling rates.
- **Detection**: Uses `yolov8s.pt` (`imgsz=1600` on CUDA / `1280` on CPU, `conf=0.12`, with offline `yolov8n.pt` fallback) to identify pedestrians.
- **Tracking**: Uses `BoTSORTTracker` (with `TwoStageByteTracker` / `ByteTracker` + SciPy assignment compatibility fallback) for multi-object tracking.
- **Density Estimation & Hybrid Counting**: Integrates `CSRNet` `(1280, 720)` density estimation for dense occluded scenes (`hybrid` / `standalone_density`).
- **Measurement & Indicators**: Separates image-space proxies (`MODE A`) from verified metric calibration (`MODE B`), emitting 8 fail-closed experimental crowd-flow indicators (`UNVALIDATED_EXPERIMENTAL_HEURISTIC`).
- **Rendering, API & Frontend**: FastAPI backend serving a React/Vite dashboard, annotated MP4 playback, CSV/JSON telemetry, and MOTChallenge TXT exports.

## Development

AI-assisted development in this repository follows:

- AGENTS.md
- WORKFLOW.md
- CODING_STANDARDS.md

## Quickstart (Development)

### 1. Local Setup
```bash
# Clone the repository
git clone https://github.com/your-username/CrowdDNA.git
cd CrowdDNA

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install PyTorch according to your hardware (CPU or CUDA)
# Example for CPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies (includes torch-geometric)
pip install -r requirements.txt

# Optional: reproducible MOT benchmark suite dependencies (TrackEval, lapx)
# Recommended in an isolated Python/GPU environment:
pip install -r requirements-benchmark.txt
```

### 2. Running Tests
```bash
pytest tests/ -v
```

### 3. Running the App (Dummy Mode — no model required)
```bash
python app.py
```

### 4. Running the App with Inference (requires `deployment.pt`)
Generate or obtain `deployment.pt` per `docs/DEPLOYMENT_GUIDE.md`, then:

```bash
# Windows PowerShell
$env:CROWDDNA_MODEL_PATH = "C:\path\to\deployment.pt"
python app.py

# Linux / macOS
CROWDDNA_MODEL_PATH=/path/to/deployment.pt python app.py
```

The UI status bar will confirm the backend, format, and model version on success.

## Team Structure & Development
This project is developed jointly by **Piyush Gupta** (AI & Data Lead) and **Aayushi Gupta** (Pipeline & Frontend Lead).

Please refer to the `CrowdFlow_DNA_Team_Workflow_Guide_v5.docx` for complete repository integration workflows, Git branch strategies, and module interface contracts.
