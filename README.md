<div align="center">

# CrowdDNA

### Understand crowd movement. Investigate evidence. Explore what-if scenarios.

**A local-first crowd intelligence workstation combining computer vision, spatial analytics, temporal forecasting, pedestrian simulation, and evidence-grounded assistance.**

[![CI](https://github.com/Piyushh-Gupta/CrowdDNA/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/Piyushh-Gupta/CrowdDNA/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ML-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

[Architecture](#architecture) · [Repository structure](#repository-structure) · [In action](#crowddna-in-action) · [Quick start](#quick-start) · [Evaluation](#engineering-and-scientific-evaluation) · [Docs](docs/INDEX.md) · [Contribute](#contributing)

</div>

---

## Overview

CrowdDNA (originally CrowdFlow DNA) is a research and engineering project for analyzing pedestrian dynamics in uploaded videos and authorized live camera feeds. Rather than reducing crowd understanding to a single headcount, it combines detections, tracks, spatial relationships, temporal measurements and retained evidence in a single operator-oriented application.

The original graph-based research pipeline models pedestrians as nodes and their interactions as edges, using a Graph Attention Network (GAT) and a GRU to study spatial and temporal patterns. The current project extends that foundation into a complete, authenticated workstation.

**What you can do with CrowdDNA:**

- Turn a video or an authorized camera feed into annotated pedestrian trajectories, occupancy and movement measurements.
- Investigate crowd dynamics through time-linked analytics, spatial overlays, configured zones and gates, queue crossings and measured waits.
- Monitor configured cameras, triage threshold alerts, and review historical recordings with synchronized evidence, notes and reports.
- Explore hypothetical layouts and service conditions with independently seeded pedestrian simulations.
- Ask an evidence-grounded assistant about authorized records, and administer accounts, workers and system health.

> [!IMPORTANT]
> CrowdDNA is an experimental research/portfolio system, not a certified crowd-safety or emergency decision system. Forecasts and behavioural indicators have not been independently validated for real-world incident prediction. Synthetic simulation results do not constitute operational evidence.

### At a glance

| | |
|---|---|
| **Current development baseline** | M9 engineering complete on `develop`; M10 deployment and M11 scientific validation pending |
| **Primary interface** | React + TypeScript, served locally by FastAPI |
| **Inputs** | MP4/AVI uploads, authorized local replay and enrolled live camera sources |
| **Outputs** | Annotated media, trajectory/occupancy telemetry, alerts, evidence reports and supported exports |
| **Runtime** | Windows-first workstation; CPU fallback and compatible NVIDIA CUDA support |
| **Privacy** | Loopback service, authenticated access, role/owner-scoped data; optional external AI sharing disabled by default |

## Architecture

The operational and research paths share analysis concepts but keep observed and synthetic evidence separate.

```mermaid
flowchart TD
    A["Uploaded video / authorized live source"] --> B["FFmpeg ingestion and frame sampling"]
    B --> C["YOLOv8 pedestrian detection"]
    C --> D["BoT-SORT / ByteTrack tracking"]
    C --> E["Optional CSRNet density estimation"]
    D --> F["Spatial graph and motion features"]
    D --> G["Counting, zones, gates and measurement"]
    E --> G
    F --> H["GAT + GRU or configured baseline"]
    G --> I["Temporal analytics, queues and experimental indicators"]
    H --> I
    I --> J["Authorized jobs, recordings, incidents and evidence"]
    J --> K["FastAPI REST / WebSocket interface"]
    K --> L["React + TypeScript workstation"]
    J --> M["Read-only evidence assistant"]
    M --> L
    N["PySocialForce scenario inputs"] --> O["Seeded simulation runs"]
    O --> P["Separate synthetic inventory"]
    P --> L
    Q["Authentication, RBAC, ownership and audit"] -.-> K
    Q -.-> M
```

### Model and measurement layers

- **Perception:** YOLOv8 pedestrian detection, with configured detector fallback; BoT-SORT and ByteTrack-compatible multi-object tracking.
- **Counting:** discrete tracking, optional CSRNet density estimation, and hybrid counting. Density assistance depends on available compatible weights.
- **Spatial modelling:** tracked pedestrian relationships become graph nodes and edges for graph-based research and model inference.
- **Temporal modelling:** GAT + GRU research architecture; the runtime also supports configured heuristic/trained baselines. Short-horizon occupancy forecasting currently defaults to last-value persistence.
- **Measurement:** image-space proxies when calibration is absent; physical units only where valid metric calibration supports them.
- **Evidence:** retain source times, continuity boundaries, geometry revisions and measurement provenance. Camera-local evidence is not cross-camera identity tracking.

## Repository structure

This is a logical map of the current repository, **not a complete directory tree**. Large runtime artifacts and local data are intentionally omitted.

```text
CrowdDNA/
├── crowdflow_dna/
│   ├── api/                 # REST, jobs, authentication, operational services
│   ├── ingestion/           # Media input and frame sampling
│   ├── detection/           # Pedestrian detection
│   ├── tracking/            # Multi-object tracking
│   ├── density/             # CSRNet density estimation
│   ├── graph/               # Pedestrian interaction graphs
│   ├── inference/           # Runtime and deployment artifacts
│   ├── measurement/         # Spatial/metric measurement
│   ├── indicators/          # Experimental crowd-flow indicators
│   ├── live/                # Live sessions and inference admission
│   ├── alerts/              # Alert rules and incident management
│   ├── predictive/          # Forecasts, anomalies, evaluation
│   ├── simulation/          # Separate synthetic scenario engine
│   ├── assistant/           # Evidence retrieval and provider integration
│   └── pipeline.py          # Analysis orchestration
├── frontend/                 # React + TypeScript workstation
├── training/                 # Training and model export
├── scripts/                  # Runtime and evaluation utilities
├── tests/                    # Backend regressions
├── docs/
│   ├── INDEX.md              # Documentation entry point
│   ├── getting-started/      # Onboarding and development
│   ├── architecture/         # System design and decisions
│   ├── api/                  # API contracts and reference
│   ├── contributing/         # Engineering workflow and standards
│   ├── operations/           # M9 operations and historical guides
│   ├── research/             # Experiment and measurement methodology
│   ├── project/              # Current status and roadmap
│   ├── m2/ ... m9/            # Milestone reports and evidence
│   ├── archive/              # Superseded plans and reference documents
│   └── assets/readme/        # Actual product screenshots
├── experiments/             # Experiment records and artifacts
├── sdk/                     # SDK documentation and clients
├── models/                   # Model artifact location (user-supplied as needed)
├── data/                     # Local runtime data (gitignored)
├── requirements-ci.txt       # Base test/development dependencies
├── requirements-m9-api.txt   # Maintained API dependency overlay
├── start.ps1 / stop.ps1      # Windows workstation lifecycle
└── README.md                 # You are here
```

Read the [documentation index](docs/INDEX.md) for the complete map, including legacy engineering records, milestone archives and path-sensitive report templates.

## CrowdDNA in action

The workflow below follows a video from submission through analysis and investigation, then shows how the same workstation supports live monitoring, controlled measurements, synthetic what-if analysis, and administrative oversight.

### 01 · Start with the operational overview

The overview is the entry point for an operator. The populated dashboard brings active or retained evidence and system context together, with navigation to analysis, monitoring and investigation.

![CrowdDNA Overview command center showing active camera slot, peak completed upload count of 37, and workspace readiness](docs/assets/readme/01-overview-active.png)
*Command center in light mode with one active camera slot (`1/1` safe default), completed upload telemetry, operational activity, and quick-start links.*

### 02 · Upload a crowd video and run inference

Open **Video Analysis**, select a permitted MP4 or AVI clip, choose a supported counting mode, and submit the asynchronous job. A short clip is ideal for a first smoke test. The actual job progress and selected input remain visible while analysis is running.

![Video Analysis upload view with mot20_02_sample_150f.mp4 submitted in Density-Assisted Hybrid mode and running asynchronously](docs/assets/readme/02-upload-processing.png)
*Asynchronous `hybrid` analysis (`YOLOv8s + BoT-SORT + CSRNet`) running on public benchmark clip `mot20_02_sample_150f.mp4` with live status polling and cancellation control.*

The maintained local service caps a single upload at **200 MiB** and **5 minutes**. Start with discrete tracking; only enable density assistance when compatible CSRNet weights are available. Live and offline work share inference admission, so stop active live sessions if a new offline job is rejected for capacity.

### 03 · Inspect the completed, annotated output

After processing, inspect video playback with detected pedestrian boxes, track IDs and frame-linked measurements. Open the completed job to review its result and export supported artifacts, including the annotated video and telemetry.

![Completed Video Analysis playback of mot20_02_sample_150f.mp4 showing colored Track ID bounding boxes, HUD counters at 3.24 s, and artifact downloads](docs/assets/readme/03-annotated-result.png)
*Completed `mot20_02_sample_150f.mp4` output paused at frame `#82` (`3.24 s`) with `Track ID Colours`, HUD readouts (`OBS: 37 peds`, `CSRNET: 32.9 HEADS`), and `MP4` / `CSV` / `JSON` / `MOT` export buttons.*

### 04 · Turn observations into analytics and spatial evidence

Explore the same completed job through its populated occupancy and movement charts. Seek a specific observation, inspect supported spatial and trajectory views, and compare quantities using the displayed measurement provenance.

![Analytics Graphs and Trends view for mot20_02_sample_150f.mp4 showing Estimated Crowd Headcount, Occupancy Coverage, Movement Speed, and Counterflow charts](docs/assets/readme/04-analytics-output.png)
*Graphs & Trends for `mot20_02_sample_150f.mp4` comparing selected headcount, active tracks, CSRNet density integral, bounding-box union coverage, pixel speed, and directional disorder with uncalibrated Mode A context.*

![Spatial Concentration and Directional Flow Grid heatmap and Macroscopic Scene Flow Assessment showing CALIBRATION_REQUIRED gating](docs/assets/readme/05-spatial-output.png)
*Spatial Analysis (`4x6` uncalibrated image-space grid) highlighting peak zone density (`Middle-Center R2,C3`) alongside fail-closed `CALIBRATION_REQUIRED` scene classification gating.*

With no verified calibration, physical density and speed are unavailable; image-space proxies must not be interpreted as metres or people per square metre. Short-horizon forecasts and behavioural indicators are experimental.

### 05 · Investigate a retained recording

History links the selected observation or incident to verified media offsets and matching historical geometry. Inspect a real frame, add notes or bookmarks, and export bounded evidence packages.

![History investigation view for finalized Concourse North Replay recording showing synchronized H.264 crowd playback, frozen track overlays, timeline alignment, linked queue revision, and operator note](docs/assets/readme/06-history-investigation.png)
*History workspace inspecting a retained H.264 replay recording (`Concourse North (Replay)`) with verified media offset alignment at `2.80 s`, frozen overlays, linked queue revision `4`, saved operator note, and bounded exports.*

### 06 · Monitor authorized sources, queues and alerts

Enroll approved sources under the server's camera/network policy and start an authorized live stream or replay. Monitor fresh tracking observations and registered camera-local geometry; configured queue gates can record supported arrivals, service events and resolved waits. Threshold alerts enter a traceable investigation workflow.

![Monitoring workspace streaming local replay mot20_05_native_sample.mp4 with 126 tracked pedestrians at 8.0 processing FPS](docs/assets/readme/07-live-monitoring.png)
*Actual local replay stream (`mot20_05_native_sample.mp4` enrolled under `replay` policy) showing `126` active tracked pedestrians, `8.0` processing FPS, and live bounding-box preview.*

![Queues workspace on Concourse North Replay displaying Region, Entry, Service, and Exit overlays, 0 to 60 s occupancy chart, arrivals, exits, and gate crossing events](docs/assets/readme/08-queue-measurements.png)
*Actual local replay queue measurement (`Concourse Entry Queue`, revision 4) showing configured region/gate overlays, `30` observed queue occupancy, `15` directed arrivals, `16` exits, `15` censored waits across short looping epochs, and retained gate events.*

![Alerts and Incidents workspace displaying a triggered High Concourse Occupancy incident, status transitions, operator note, and audit trail](docs/assets/readme/09-incident-evidence.png)
*Controlled threshold alert triggered from actual replay observations (`estimated_count=123.0 >= 20.0`), showing `Validated measurement rule` classification, `Investigating` triage state, cross-workspace links, and investigation audit trail.*

The default live admission limit is one session (two experimentally). Stale or interrupted observations do not establish current conditions. Queue estimates are dependent on visibility and configured geometry, and controlled validation is not proof of field accuracy.

### 07 · Run a synthetic what-if experiment

Configure explicit assumed geometry, entrances/exits, obstacles and service points, then run a seeded PySocialForce scenario. Inspect actual playback and compare parameter sweeps while preserving synthetic provenance.

![Simulation workspace playing seeded PySocialForce 1.1.2 synthetic scenario Concourse Exit Flow What-If at 11.00 s with agent trail and occupancy timeline](docs/assets/readme/10-simulation-playback.png)
*Synthetic simulation (`PySocialForce 1.1.2`, seed `42`, explicit `12 x 8 m` assumed geometry) at `11.00 s` playback with agent trajectory trail, queue/exit metrics, and explicit non-operational assumptions.*

Current simulation limits are **80 agents**, **60 seconds**, and **2–4 sweep variants**. Results are separate from operational incident evidence and do not certify evacuation safety.

### 08 · Ask questions about the evidence

Choose an authorized job, recording, camera or scenario in **AI Assistant**, then ask a question such as "Summarize the measured and estimated occupancy of this video." Inspect the evidence references and limitations alongside the answer.

![AI Assistant workspace answering a question on mot20_02_sample_150f.mp4 with Grounded, Not attempted local synthesis badges, Measured vs Estimated sections, and evidence links](docs/assets/readme/11-assistant-grounded.png)
*Read-only **AI Assistant** in default deterministic local mode (`Grounded local synthesis`, `Not attempted`, and `disabled · Local only`) separating `Measured` tracking metrics from `Estimated` CSRNet counts and linking directly to the `mot20_02_sample_150f.mp4` job.*

The default assistant produces deterministic grounded synthesis without external LLM calls. A configured, authorized and verified provider is required for live generative inference. The assistant is read-only and refuses unsupported or unauthorized evidence rather than inventing it.

### 09 · Inspect the actual system health

Administrators can monitor database integrity, resources, cameras, worker state, retained errors and accounts. Unsupported telemetry is displayed as unavailable rather than fabricated.

![Administration Overview and Health dashboard displaying healthy SQLite integrity, 0.1 percent quota usage, NVIDIA RTX 5050 Laptop GPU telemetry, and Unavailable GPU utilization](docs/assets/readme/12-admin-health.png)
*Administrator-only System Health view showing `healthy` SQLite `quick_check: ok`, managed storage quota, `CUDA available` hardware stats with explicit `shared_process_and_system` scope, and `Unavailable` where host probes do not report utilization.*

## Workspaces

| Workspace | What it enables |
|---|---|
| **Overview** (`/`) | Operational entry point, current system context and navigation |
| **Video Analysis** (`/video-analysis`) | Submit asynchronous analysis jobs, inspect progress and annotated playback |
| **Monitoring & Wall** (`/monitoring`, `/wall`) | Live/replay observations, camera-local overlays, freshness and monitoring views |
| **Cameras & Venues** (`/cameras`, `/venues`) | Enrolled sources, venue/floorplan context and versioned spatial configuration |
| **Spatial Analytics** (`/spatial`) | Zones, gate/geometry evidence and spatial inspection |
| **Analytics & Models** (`/analytics`, `/models`) | Occupancy, density, motion features, model provenance, experimental forecasts and anomalies |
| **Queues** (`/queues`) | Camera-local queue regions, directed gate crossings, measured waits, rate estimates and historical comparisons |
| **Alerts & Incidents** (`/logs`) | Threshold rules, triage, acknowledgement, investigation, resolution, audit trail and notifications |
| **History** (`/history`) | Authorized uploads/recordings, verified evidence seeking, notes, bookmarks and bounded exports |
| **Simulation** (`/simulation`) | Seeded pedestrian scenarios, assumed geometry, playback, parameter sweeps and synthetic exports |
| **Reports** (`/reports`) | Operational evidence and supported reporting/export workflows |
| **AI Assistant** (`/assistant`) | Read-only, evidence-grounded answers with source links, role checks and explicit provenance |
| **Administration** (`/admin`) | Administrator-only accounts, roles, database/storage/worker health and safe maintenance actions |
| **Settings** (`/settings`) | Runtime information and supported application configuration |

## Technology stack

| Layer | Technologies |
|---|---|
| Computer vision & media | Ultralytics YOLOv8, OpenCV, BoT-SORT, ByteTrack, FFmpeg / FFprobe |
| Machine learning | PyTorch, PyTorch Geometric, GAT, GRU, scikit-learn, NetworkX |
| Dense crowd estimation | CSRNet |
| Pedestrian simulation | PySocialForce |
| Backend | Python, FastAPI, Uvicorn, Pydantic, REST, WebSockets |
| Frontend | React, TypeScript, Vite, TanStack Query, Zustand, Three.js |
| Persistence & security | SQLite, local media storage, sessions, CSRF, RBAC, audit logging |
| Optional assistant providers | Ollama, OpenAI-compatible APIs, Anthropic, Gemini |
| Testing & quality | pytest, Ruff, Vitest, Testing Library, Oxlint, GitHub Actions |

## Engineering and scientific evaluation

**Verification baseline:** M9.17 corrections at [`fb48c1a`](https://github.com/Piyushh-Gupta/CrowdDNA/commit/fb48c1a), December 2026.

| Check | Recorded result |
|---|---|
| Backend regression suite | **1,201 passed**, 0 failed, 0 skipped (with retained deployment artifact) |
| Frontend regression suite | **208 passed** across 39 test files |
| Quality checks | Ruff, TypeScript / Vite build and frontend lint passed (existing warnings documented) |
| Integration | CI Smoke Test, Dependency Scan, License Check and Security Audit passed |
| Browser QA | Authenticated Windows workflows for administrator, operator and viewer |

See the [latest acceptance report](docs/m9/CROWDNA_M9_17_CORRECTIONS_ACCEPTANCE.md) and [CI history](https://github.com/Piyushh-Gupta/CrowdDNA/actions) for scope and evidence. These are recorded results at the stated baseline, not a guarantee that every future revision or environment passes.

### Predictive benchmark (chronological ground-truth subset)

| Model | Scored windows | MAE (people) | RMSE (people) | sMAPE |
|---|---:|---:|---:|---:|
| Last-value persistence | 6,456 | **18.395** | **23.271** | **19.71%** |
| Damped Holt | 6,456 | 22.726 | 32.444 | 22.37% |
| Damped linear trend | 6,456 | 29.556 | 42.860 | 28.04% |

The paired benchmark covered 16,878 distinct windows across its input/sequence/split/horizon combinations. Holt's nominal 80%/95% prediction bands achieved only 12.9%/17.9% empirical coverage on the chronological ground-truth subset. Persistence is therefore the default; its interval calibration is still pending. Forecasts remain experimental. [Methodology and limitations](docs/m9/CROWDNA_M9_12_ACCEPTANCE.md).

### Other controlled evidence

| Subsystem | What was verified | What was not established |
|---|---|---|
| Queue measurement | 12 specified gate crossings matched; two completed waits had 0.0 s MAE | Real-world queue accuracy |
| Historical playback | Verified seeking across 105 retained upload and 27 recording observations | Universal recording alignment |
| Simulation | Seeded repeatability; 80-agent, 60-second run retained 121 frames | Real crowd behaviour, evacuation safety |
| Assistant | Provider contracts with mocked transport, RBAC and deterministic browser QA | Live generative inference or hallucination-free answers |

### Scientific boundaries

- **Measured** detections/tracks, **estimated** density outputs, **historical** records, **experimental** forecasts/indicators and **synthetic** simulated outcomes are distinct.
- Without verified calibration, physical density/speed must not be inferred from image-space proxies.
- Occlusion, tracking loss, sampling gaps and changes of counting basis can limit measurements.
- Camera correlations do not imply shared pedestrian identities or reliable cross-camera occupancy aggregation.
- Independent human annotation and broad field validation remain pending under M11. Do not use this project as the sole basis for operational crowd-safety decisions.

## Quick start

The current workstation lives on the `develop` branch. `main` is reserved for verified stable milestones; do not assume it contains the latest M9 interface. The old `app.py` Gradio launcher is a legacy interface, not the maintained full application.

### Prerequisites

| Requirement | Recommendation |
|---|---|
| Git | Installed and available on PATH |
| Python | **3.11** (same version as CI) |
| Node.js and npm | A current supported Node 22 LTS installation; CI uses Node 20 |
| FFmpeg and FFprobe | Both commands must be available on PATH |
| Hardware | CPU works; compatible NVIDIA GPU recommended for heavier workloads |
| Browser | Recent Chromium/Edge/Firefox |

The following setup uses the repository's CI dependency set for the base environment plus the separately maintained API overlay. This avoids mixing the current FastAPI server with its legacy Gradio-era dependency constraints. Install only trusted dependencies and model artifacts.

### 1. Clone and create an isolated Python environment (Windows PowerShell)

```powershell
git clone --branch develop https://github.com/Piyushh-Gupta/CrowdDNA.git
cd CrowdDNA

py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install --upgrade pip
```

### 2. Install Python dependencies

For a CPU-first installation using the pinned CI Torch version:

```powershell
& $python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements-ci.txt
& $python -m pip install --target data/m9/runtime-api -r requirements-m9-api.txt
```

For CUDA, use a hardware-compatible, separately tested PyTorch environment. The pinned CI Torch build is not a universal GPU installation; newer architectures such as NVIDIA Blackwell (sm_120) need a compatible build. The safe-device probe can fall back to CPU instead of treating CUDA availability alone as proof of compatibility.

### 3. Build the frontend

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
ffmpeg -version
ffprobe -version
```

### 4. Launch and sign in

```powershell
.\start.ps1
```

The launcher validates the interpreter, API overlay, FFmpeg, frontend bundle and port. On a fresh database, follow the interactive prompt to create the first administrator account with your own unique password.

Open **http://127.0.0.1:8000** and sign in. There are no shared demo credentials. The launcher uses one loopback server; do not expose it directly to the public internet.

If you want to use a specific interpreter instead of the launcher's automatic environment discovery:

```powershell
$env:PYTHONPATH = "$PWD\data\m9\runtime-api;$PWD"
$env:CROWDDNA_SERVE_STATIC = "1"

# First run only, if no administrator exists:
& $python -m crowdflow_dna.api.security_cli bootstrap admin

# Start the maintained server:
& $python -m scripts.run_m9_local --port 8000
```

```powershell
# Stop the normal launcher-managed server:
.\stop.ps1

# Rebuild the frontend after source changes:
.\start.ps1 -ForceRebuildFrontend
```

<details>
<summary><strong>Linux / macOS manual local-development launch</strong></summary>

The shell launcher is Windows-specific. These are the corresponding manual commands for a compatible POSIX environment; full workstation browser acceptance has been performed on Windows, not independently reproduced on every POSIX platform.

```bash
git clone --branch develop https://github.com/Piyushh-Gupta/CrowdDNA.git
cd CrowdDNA
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ci.txt
python -m pip install --target data/m9/runtime-api -r requirements-m9-api.txt
npm --prefix frontend ci
npm --prefix frontend run build

export PYTHONPATH="$PWD/data/m9/runtime-api:$PWD"
export CROWDDNA_SERVE_STATIC=1
# First run only:
python -m crowdflow_dna.api.security_cli bootstrap admin
python -m scripts.run_m9_local --port 8000
```

Install compatible PyTorch and FFmpeg/FFprobe for your OS and architecture before launching. In particular, the pinned CI dependencies may require adaptation on platforms without matching wheels. Stop a foreground server with Ctrl+C.

</details>

## Models and data

You can start the application without a custom CrowdDNA checkpoint. For offline analysis, the service uses the local M2 baseline if available, otherwise the rule-based baseline; these are not independently validated incident predictors. A usable pedestrian detector is still required to process real footage.

| Artifact | How it is used |
|---|---|
| `yolov8s.pt` / `yolov8n.pt` | Pedestrian detection; Ultralytics may download missing supported weights on first use when network access is available |
| `models/density/csrnet_shanghaitech.pth` | Optional compatible CSRNet weights for standalone density / hybrid modes |
| `models/crowddna_rf_v1.joblib` | Optional local M2 baseline |
| `deployment.pt` | Optional exported custom TorchScript risk-model artifact |

Model binaries, datasets, raw recordings and generated artifacts are not generally bundled in Git. Supply lawfully obtained weights/data and verify their provenance. For an existing trained CrowdDNA checkpoint:

```powershell
& $python -m training.validate_deployment --checkpoint "experiments/runs/<experiment>/checkpoints/best.pt"
$env:CROWDDNA_MODEL_PATH = "C:\path\to\deployment.pt"
.\start.ps1
```

See the [model export guide](docs/operations/DEPLOYMENT_GUIDE.md) for artifact generation. This is a model-export guide, not a claim that the current service has completed public deployment.

## Configuration

Set environment variables in the shell **before** starting the workstation. Restart after changing server configuration.

| Variable | Purpose / default |
|---|---|
| `CROWDDNA_MODEL_PATH` | Optional deployment/baseline artifact; offline service chooses its supported fallback when unset |
| `CROWDDNA_DEVICE` | Device selection hint; incompatible CUDA may fall back to CPU |
| `CROWDDNA_SECURITY_DB` | `data/security/state.sqlite3` |
| `CROWDDNA_JOBS_DIR` | `data/jobs` |
| `CROWDDNA_LIVE_RECORDING_ROOT` | `data/live` |
| `CROWDDNA_LIVE_REPLAY_ROOT` | `data/raw` |
| `CROWDDNA_STORAGE_QUOTA_MIB` | `20480` |
| `CROWDDNA_STORAGE_MIN_FREE_MIB` | `512` |
| `CROWDDNA_RETENTION_DAYS` | `0` (retention inventory disabled) |
| `CROWDDNA_LIVE_SOURCES` / `CROWDDNA_LIVE_NETWORKS` | Server-owned source aliases / approved CIDRs |
| `CROWDDNA_ASSISTANT_PROVIDER` | `disabled` by default; optionally `ollama`, `openai_compatible`, `anthropic` or `gemini` |
| `CROWDDNA_ASSISTANT_MODEL` / `CROWDDNA_ASSISTANT_BASE_URL` | Optional provider model and endpoint |
| `CROWDDNA_ASSISTANT_API_KEY` | Authorized cloud-provider credential (never commit or expose it) |
| `CROWDDNA_ASSISTANT_ALLOW_EXTERNAL` | Server-side external AI opt-in; external per-query opt-in is also required |

See the [M9 operations guide](docs/operations/CROWDNA_M9_OPERATIONS_GUIDE.md) for camera enrollment, storage, backup/restore, account bootstrap and optional provider setup. Local Ollama is restricted to loopback; cloud integrations require explicit consent and remain unverified with a live provider.

## API and developer workflow

The API is served by the same local process as the built frontend.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service connectivity |
| `GET /health/live` | Process liveness |
| `GET /health/ready` | Runtime readiness and model/device status |
| `POST /api/auth/login` | Establish an authenticated session |
| `POST /inference` | Submit a video-analysis job |
| `GET /jobs` | Authorized job inventory |
| `/api/assistant/*` | Authorized assistant queries and conversations |
| `/api/admin/*` | Administrator-only governance and diagnostics |
| `/docs` | Interactive OpenAPI documentation |

Operational routes and protected media are subject to authentication, ownership and role checks; sensitive browser mutations require CSRF protection. The public health response is not proof that a model has loaded or that processing is scientifically valid.

### Run tests and quality checks

From the base Python environment (the dependency set used by CI):

```powershell
& $python -m ruff check crowdflow_dna/ tests/ training/
& $python -m pytest tests/ -q
```

If you configured `PYTHONPATH` for the maintained overlay, clear that session-specific variable or use a fresh shell for the base CI-equivalent run. Optional model-dependent tests may be skipped when their required checkpoints are absent. The reported full M9 verification used a retained deployment artifact and the maintained runtime.

```powershell
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
```

The production frontend is served from `frontend/dist`. During frontend-only development, `npm --prefix frontend run dev` starts Vite; use the maintained local server for authenticated, same-origin integration QA.

## Troubleshooting

| Problem | First check |
|---|---|
| `ffmpeg` or `ffprobe` not found | Install both and verify they are on PATH in a new terminal |
| Launcher reports missing API overlay | Re-run the `requirements-m9-api.txt` target installation with the intended Python interpreter |
| Frontend missing or blank | Run `npm --prefix frontend ci`, then `npm --prefix frontend run build` |
| Port already in use | Use `.\stop.ps1` for a verified CrowdDNA process, or `.\start.ps1 -Port 8001` and the matching stop port |
| CUDA unavailable / unsupported GPU | Inspect device status; use a compatible PyTorch build or CPU fallback |
| Detector weights missing on first analysis | Provide supported local YOLO weights; initial download needs network access |
| Density mode unavailable | Check compatible CSRNet weight availability and the model status |
| Cannot sign in | Complete interactive administrator bootstrap using the same database configuration |
| History appears empty | Check that the current account owns or is authorized to access the retained artifacts |
| Assistant says local synthesis | Expected with provider disabled; configure and verify an authorized real provider only if needed |

Check `http://127.0.0.1:8000/health` and `/admin` (administrator) to distinguish connectivity from model, storage or worker problems. Launcher-managed logs are stored locally under `data/run/`.

## Project roadmap

| Phase | Focus | Status at the M9 baseline |
|---|---|---|
| Foundation | Ingestion, detection, tracking, graph model and training pipeline | Implemented |
| M1–M6 | API/dashboard foundation, perception, measurement, benchmarks and runtime improvements | Implemented with documented scientific limits |
| M7–M8 | Operational integration and local live monitoring | Implemented |
| M9 | Product workflows, security, alerts, predictive/queue intelligence, investigation, simulation, administration and assistant | Engineering complete; live LLM verification pending |
| M10 | Deployment and operational acceptance | Pending |
| M11 | Independent scientific validation and release | Pending |

See the [current project status](docs/project/PROJECT_STATUS.md), [roadmap](docs/project/ROADMAP.md), and [M9 progress](docs/m9/M9_PROGRESS.md). Earlier milestone reports are historical records rather than the current deployment/scientific status.

## Documentation

**[Browse all documentation](docs/INDEX.md)** · [M9 evidence index](docs/m9/README.md) · [Historical archive](docs/archive/)

The repository organizes current documentation by purpose and acceptance evidence by milestone. Older plans and superseded status documents are preserved in the archive; use the latest status and acceptance report for current claims.

| Start here | Document |
|---|---|
| Installed service, security, backups and provider configuration | [M9 operations guide](docs/operations/CROWDNA_M9_OPERATIONS_GUIDE.md) |
| Engineering progress | [Project status](docs/project/PROJECT_STATUS.md) · [Roadmap](docs/project/ROADMAP.md) · [M9 progress](docs/m9/M9_PROGRESS.md) |
| Foundational model architecture | [Architecture](docs/architecture/ARCHITECTURE.md) · [Decision log](docs/architecture/DECISIONS.md) |
| Trained model export | [Model export guide](docs/operations/DEPLOYMENT_GUIDE.md) |
| Alert and incident management | [M9.11 acceptance](docs/m9/CROWDNA_M9_11_ACCEPTANCE.md) |
| Predictive analytics and evaluation | [M9.12 acceptance](docs/m9/CROWDNA_M9_12_ACCEPTANCE.md) |
| Queue measurement | [M9.13 acceptance](docs/m9/CROWDNA_M9_13_QUEUE_ACCEPTANCE.md) |
| Investigation | [M9.14 acceptance](docs/m9/CROWDNA_M9_14_INVESTIGATION_ACCEPTANCE.md) |
| Simulation | [M9.15 acceptance](docs/m9/CROWDNA_M9_15_SIMULATION_ACCEPTANCE.md) |
| Predictive and investigation corrections | [Consolidated M9 corrections](docs/m9/CROWDNA_M9_CORRECTIONS_ACCEPTANCE.md) |
| Administration | [M9.16 acceptance](docs/m9/CROWDNA_M9_16_ADMIN_ACCEPTANCE.md) |
| Assistant and provider limitations | [M9.17 acceptance](docs/m9/CROWDNA_M9_17_AI_ASSISTANT_ACCEPTANCE.md) · [Security and grounding corrections](docs/m9/CROWDNA_M9_17_CORRECTIONS_ACCEPTANCE.md) |

## Contributing

- Read [CONTRIBUTING.md](CONTRIBUTING.md), [WORKFLOW.md](docs/contributing/WORKFLOW.md), [CODING_STANDARDS.md](docs/contributing/CODING_STANDARDS.md) and [AGENTS.md](AGENTS.md).
- Create a feature/fix/docs branch from `develop`; never commit directly to `develop` or `main`.
- Keep changes scoped, test them locally, use Conventional Commits and open a PR against `develop`.
- Merge only after review and required checks pass. Promote to `main` only at the verified milestone/release boundary.
- Report security issues privately through the process in [SECURITY.md](SECURITY.md). Never include credentials, private footage, model binary dumps or personal data in a public issue.

## Team and license

CrowdDNA is developed by **Piyush Gupta** (AI & Data Lead) and **Aayushi Gupta** (Pipeline & Frontend Lead), with the repository contributors.

The project's own source code is distributed under the [MIT License](LICENSE). Third-party libraries, detector/density weights, datasets and recordings have their own licenses and usage restrictions; obtain and use them with appropriate permissions.

<div align="center">

**CrowdDNA — evidence first, automation second.**

[Repository](https://github.com/Piyushh-Gupta/CrowdDNA) · [Issues](https://github.com/Piyushh-Gupta/CrowdDNA/issues) · [Pull requests](https://github.com/Piyushh-Gupta/CrowdDNA/pulls)

</div>
