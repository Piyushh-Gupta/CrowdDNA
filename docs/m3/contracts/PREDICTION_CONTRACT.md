# Milestone M3 — Frozen Shared Prediction Contract

## 1. Document Metadata
- **Status**: **FROZEN CANONICAL CONTRACT**
- **Milestone**: Milestone M3 — Real-World Data Foundation & Validation
- **Scope**: Universal contract shared across Backend, Ingestion, Calibration, Models, Evaluation, and Frontend.

---

## 2. Target Tasks & Scientific Boundaries

CrowdDNA M3 explicitly disaggregates crowd analytics into distinct, measurable prediction targets:

| Task Index | Target Capability | Prediction Target | Ground Truth Unit | Scientific Confidence |
|:---:|:---|:---|:---:|:---:|
| **T1** | Pedestrian Detection & Tracking | Bounding boxes + persistent track IDs | 2D Pixel BBox | High (Standard Computer Vision) |
| **T2** | Crowd Headcount | Total active pedestrian entities ($N$) | Scalar Integer | High (Direct Counting) |
| **T3** | Calibrated Physical Density | Pedestrians per square meter ($\rho$) | $\text{ped}/m^2$ | Calibration-Dependent |
| **T4** | Calibrated Flow Speed | Mean pedestrian ground speed ($v$) | $m/s$ | Calibration-Dependent |
| **T5** | Macroscopic Flow Regime | Fruin Level of Service (LOS A–F) | 3-Class Categorical | Empirical Observable Ground Truth |
| **T6** | Congestion Forecasting | Predicted flow breakdown at $t + \Delta t$ | Lead-time Horizon | Conditional / Experimental |
| **T7** | Dangerous Crowd Compression | Biomechanical compressive force | $kN/m$ | **RESTRICTED / EXPLICIT NON-GOAL** |

> [!CAUTION]
> **Explicit Non-Goals & Monocular Boundaries**:
> - CrowdDNA does **not** predict crowd-crush, lethal stampedes, or biomechanical compressive forces ($> 1\text{--}4\text{ kN/m}$) from monocular cameras.
> - Terminology such as "Crush Hazard" or "Stampede Precursor" is strictly barred across all API schemas and user interfaces.
> - Monocular video models classify macroscopic kinematic flow states, not individual psychological panic.

---

## 3. Prediction Scope Specification (`PredictionScope`)

Every prediction output emitted by the pipeline carries an explicit spatial scope:

```python
from enum import Enum

class PredictionScope(str, Enum):
    SCENE = "SCENE"     # Macroscopic assessment across the active camera field of view
    REGION = "REGION"   # Localized spatial zone / sub-concourse polygon
    TRACK = "TRACK"     # Individual pedestrian trajectory level
```

*In Milestone M3, single-camera models produce macroscopic predictions at `scope = PredictionScope.SCENE` with `region_id = 0`. Track bounding boxes preserve individual track IDs while visually reflecting the macroscopic scene risk state.*

---

## 4. Prediction Status Machine (`PredictionStatus`)

To prevent ambiguous silent failures or defaulting missing data to `Safe`, predictions carry explicit status indicators:

```python
class PredictionStatus(str, Enum):
    AVAILABLE = "AVAILABLE"                                 # Model successfully executed
    UNAVAILABLE = "UNAVAILABLE"                             # Model unconfigured or missing
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"                 # Sequence buffer warming up (< 10 frames)
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"           # Metric requested but homography uncalibrated
    MODEL_ERROR = "MODEL_ERROR"                             # Runtime inference exception
    MODEL_NOT_TRAINED = "MODEL_NOT_TRAINED"                 # Candidate architecture unweighted
    DATA_QUALITY_INSUFFICIENT = "DATA_QUALITY_INSUFFICIENT" # Extreme visual glare, darkness, or distortion
    LOW_CONFIDENCE = "LOW_CONFIDENCE"                       # High model entropy / uncalibrated uncertainty
```

---

## 5. Flow State Classification Taxonomy

For multi-class flow state classification, M3 recognizes three standard operational classes grounded in Fruin Level of Service:

| Class Index | Standard Label | Fruin Range | Physical Density Range | Mean Flow Speed | Behavioral State |
|:---:|:---:|:---:|:---:|:---:|:---|
| `0` | **`Safe`** | LOS A–C | $\rho < 0.7\text{ ped}/m^2$ | $v > 1.2\text{ m/s}$ | Free flow; natural overtaking; open interpersonal distance. |
| `1` | **`Congesting`** | LOS D–E | $0.7 \le \rho < 2.0\text{ ped}/m^2$ | $0.4 \le v \le 1.2\text{ m/s}$ | Impeded flow; locked platoon walking; lateral shuffling. |
| `2` | **`Severe Gridlock`** | LOS F | $\rho \ge 2.0\text{ ped}/m^2$ | $v < 0.4\text{ m/s}$ | Flow breakdown; stop-and-go shockwaves; involuntary halts. |

### Empty-Scene Specification
When an observed frame contains zero active pedestrian tracks in a warm buffer:
- `label = "Safe"`
- `confidence = 1.0`
- `estimated_density = 0.0` (if calibrated, else `None`)
- `mean_speed = 0.0` (if calibrated, else `None`)
- `status = PredictionStatus.AVAILABLE` (if calibrated, else `CALIBRATION_REQUIRED`)
