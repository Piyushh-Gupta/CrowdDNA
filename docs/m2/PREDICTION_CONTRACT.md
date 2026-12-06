# M2 Prediction Contract & Semantic Specification

## Document Metadata
- **Specification Version**: 1.0.0
- **Milestone**: M2 — Real Risk Intelligence & Model Validation
- **Status**: FROZEN CONTRACT
- **Scope**: Canonical shared interfaces across Backend, Pipeline, Models, API, and Frontend

---

## 1. Prediction Problem Definition & Task Scope

### 1.1 Target Problem: Macroscopic Crowd Congestion State (Level of Service)
The primary prediction target for Milestone M2 is **Macroscopic Crowd Flow Regime and Congestion State** evaluated over temporal sliding windows of pedestrian tracking data.

CrowdDNA categorizes crowd state into three standardized physical regimes grounded in Fruin's Level of Service (LOS) pedestrian dynamics standards:

| Class Index | Class Name | Level of Service (Fruin) | Physical Density Range ($\rho$) | Mean Flow Speed ($v$) | Qualitative Description |
|:---:|:---:|:---:|:---:|:---:|:---|
| `0` | **`Safe`** | LOS A–C (Free Flow) | $\rho < 0.7\text{ ped}/m^2$ | $v > 1.2\text{ m/s}$ | Unconstrained walking speed; pedestrians maneuver freely without slowing down. |
| `1` | **`Congesting`** | LOS D–E (Impeded Flow) | $0.7 \le \rho < 2.0\text{ ped}/m^2$ | $0.4 \le v \le 1.2\text{ m/s}$ | Flow visibly restricted; passing requires deceleration; noticeable velocity turbulence. |
| `2` | **`Severe Gridlock`** | LOS F (Flow Breakdown) | $\rho \ge 2.0\text{ ped}/m^2$ | $v < 0.4\text{ m/s}$ | Stop-and-go walking; flow breakdown; localized stationary compression. |

### 1.2 Explicit Non-Goals & Disclaimers
- **Synthetic Heuristic-Distillation Baseline**: Milestone M2 models and baseline rules are trained and evaluated strictly on synthetic multi-agent simulations (PySocialForce) labeled via Fruin Level of Service heuristics. There is **no independently validated real-world risk prediction** in M2.
- **No Validated Crowd-Crush or Stampede Forecasting**: Monocular 2D video tracking **cannot** measure internal biomechanical compressive forces ($> 1\text{--}4\text{ kN/m}$) or asphyxiation risk. The system shall **never** use the term "Crush Hazard" or "Fatal Stampede Precursor" in its outputs or user interfaces.
- **Calibration-Dependent Physical Measurements**: Metric crowd density ($\text{ped}/m^2$) and flow speed ($m/s$) are strictly calibration-dependent. Uncalibrated video streams cannot measure physical metric values and will report `PredictionStatus.CALIBRATION_REQUIRED`.
- **Microscopic Intent**: The system classifies macroscopic kinematic states, not individual psychological intent, fear, or panic emotions.

---

## 2. Prediction Status & Scope Semantics

### 2.1 Prediction Status (`PredictionStatus`)
To prevent the catastrophic assumption where missing, uncalibrated, or failed predictions default to `Safe`, the API and pipeline must explicitly emit a machine-readable status:

```python
from enum import Enum

class PredictionStatus(str, Enum):
    AVAILABLE = "AVAILABLE"                       # Prediction successfully produced by model/engine
    UNAVAILABLE = "UNAVAILABLE"                   # No model configured or feature extraction skipped
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"       # Sliding window warming up (< window_size frames)
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED" # Physical metric estimation requested but uncalibrated
    MODEL_ERROR = "MODEL_ERROR"                   # Runtime inference exception occurred
```

### 2.2 Prediction Scope (`PredictionScope`)
The existing model produces a **global scene classification** for the camera's field of view. To prevent misleading users into believing individual pedestrians have been individually risk-assessed, the prediction scope must be explicitly declared:

```python
class PredictionScope(str, Enum):
    SCENE = "SCENE"     # Global classification for the entire field of view
    REGION = "REGION"   # Localized spatial zone / sub-graph classification
    TRACK = "TRACK"     # Individual pedestrian classification
```
*In M2, all predictions emitted at the scene level carry `scope = PredictionScope.SCENE`. When bounding boxes are rendered, annotations clearly denote that the label represents the scene flow state.*

---

## 3. Data Tensor & Feature Contracts

### 3.1 Temporal Window Contract
- **Window Size ($W$)**: Exactly 10 frames (`_WINDOW_SIZE = 10`).
- **Temporal Stride**: 1 frame (sliding window with stride 1 after initial warm-up).
- **Sampling Rate**: Sampled at `frame_sample_rate` (default 5, yielding $\approx 1.0\text{ s}$ to $2.0\text{ s}$ physical duration).
- **Warm-Up Behavior**: For frames $0 \le t < W-1$, the system emits `PredictionStatus.INSUFFICIENT_DATA` with empty predictions.

### 3.2 Graph Tensor Dimensions (Tier 3 GNN Input)
- **Node Features ($x$)**: Tensor of shape `(total_nodes, 5)` float32:
  `[x, y, vx, vy, speed]`
  - Calibrated mode: $x, y$ in meters from ground plane origin; $vx, vy, \text{speed}$ in meters/second.
  - Uncalibrated mode: $x, y$ normalized to $[0, 1]$ by $(W, H)$; $vx, vy, \text{speed}$ in normalized units.
- **Edge Indices (`edge_index`)**: COO tensor of shape `(2, total_edges)` int64.
  - Undirected edges connect all agent pairs within physical proximity radius $r \le 2.0\text{ m}$ (or normalized equivalent).
- **Edge Features (`edge_attr`)**: Tensor of shape `(total_edges, 4)` float32:
  `[dx, dy, distance, relative_speed]`
- **Batch Mapping (`batch`)**: 1D tensor of shape `(total_nodes,)` int64 mapping each node to its frame index $0 \le i < W$ in the window.
- **Empty Frame Representation**: If frame $i$ has 0 detections, a single dummy zero-node is inserted with `batch[node] = i` and zero edges to preserve index continuity for TorchScript and ONNX.

### 3.3 Engineered Summary Feature Contract (Tier 2 Conventional ML Input)
A flat 12-dimensional feature vector $\vec{f} \in \mathbb{R}^{12}$ is extracted for each 10-frame window:

| Feature Index | Feature Name | Description & Formulation | Physical Unit |
|:---:|:---|:---|:---:|
| `0` | `mean_pedestrian_count` | Average active tracks per frame across window | scalar |
| `1` | `max_pedestrian_count` | Maximum active tracks in any frame in window | scalar |
| `2` | `estimated_density_m2` | Mean pedestrian density: count divided by calibrated area | $\text{ped}/m^2$ |
| `3` | `mean_speed` | Mean pedestrian velocity magnitude | $m/s$ (or px/frame) |
| `4` | `min_speed` | 5th percentile speed (identifies stationary jamming) | $m/s$ (or px/frame) |
| `5` | `speed_variance` | Variance of speeds across all window pedestrians | $(m/s)^2$ |
| `6` | `flow_order_parameter` | Global velocity polarization: $\Phi = \frac{1}{N} \|\sum \hat{v}_i\|$ | $[0, 1]$ ($1=\text{laminar}, 0=\text{turbulent}$) |
| `7` | `velocity_divergence` | Mean pairwise cosine dissimilarity $1 - \cos(\theta)$ | $[0, 1]$ |
| `8` | `mean_nearest_neighbor_dist`| Average distance to closest pedestrian | meters |
| `9` | `edge_density` | Actual edges divided by maximum possible edges | $[0, 1]$ |
| `10` | `delta_density_dt` | Linear density slope over the window $(\rho_W - \rho_0) / \Delta t$ | $\text{ped}/(m^2\cdot s)$ |
| `11` | `delta_speed_dt` | Linear velocity slope over the window $(v_W - v_0) / \Delta t$ | $m/s^2$ |

---

## 4. Output Schemas & DTO Serialization

### 4.1 Frame Risk Prediction Object (`RiskPrediction`)
```python
@dataclass
class RiskPrediction:
    region_id: int                    # Track ID or 0 for scene-level
    label: str                        # "Safe" | "Congesting" | "Severe Gridlock"
    confidence: float                 # Calibrated probability [0.0, 1.0]
    status: PredictionStatus = PredictionStatus.AVAILABLE
    scope: PredictionScope = PredictionScope.SCENE
    estimated_density: float | None = None  # ped/m^2 (or None if uncalibrated)
    mean_speed: float | None = None         # m/s (or None if uncalibrated)
```

### 4.2 Timeline Entry DTO (`TimelineEntryDTO`)
```python
class TimelineEntryDTO(BaseModel):
    frame_index: int
    predictions: list[RiskPredictionDTO] = Field(default_factory=list)
    status: str = "AVAILABLE"               # PredictionStatus enum value
    scope: str = "SCENE"                   # PredictionScope enum value
    density_ped_m2: float | None = None     # Continuous physical density
    mean_speed_mps: float | None = None     # Continuous physical speed
```

---

## 5. Decision Rules for Model Execution

```mermaid
flowchart TD
    Window["Incoming 10-Frame Window"] --> Detections{"Any Pedestrians Detected?"}
    Detections -- "No (Empty Scene)" --> EmptyState["Emit: status=AVAILABLE, label='Safe', confidence=1.0, density=0.0"]
    Detections -- "Yes" --> Buffer{"Buffer Full (10 Frames)?"}
    Buffer -- "No" --> Warming["Emit: status=INSUFFICIENT_DATA, predictions=[]"]
    Buffer -- "Yes" --> EngineSelect{"Model Engine Configured?"}
    EngineSelect -- "Fruin LOS Rules (Tier 1)" --> Rules["Run FruinBaselineClassifier"]
    EngineSelect -- "Conventional ML (Tier 2)" --> ML["Run ConventionalCrowdClassifier"]
    EngineSelect -- "GATv2+GRU (Tier 3)" --> GNN["Run GNN InferenceRuntime"]
    EngineSelect -- "None" --> Unavail["Emit: status=UNAVAILABLE, predictions=[]"]
    Rules --> Output["Assemble TimelineEntryDTO with Physical Metrics"]
    ML --> Output
    GNN --> Output
```
