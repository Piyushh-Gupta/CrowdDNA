# Milestone M3 — Dataset Ingestion Subsystem Architecture & Specification

## 1. Executive Summary & Purpose

Milestone M3 shifts the CrowdDNA validation paradigm from synthetic multi-agent simulations (PySocialForce) to empirical, real-world pedestrian surveillance benchmarks. In real-world surveillance video, crowds exhibit complex optical occlusions, variable lighting, camera perspective distortions, non-planar locomotion, and diverse behavioral interactions that rule-based synthetic engines cannot replicate.

The Dataset Ingestion Subsystem provides the foundational, standardized data abstraction layer for Milestone M3. It decouples raw proprietary/academic video dataset formats from downstream feature extraction, spatial graph construction, temporal sliding-window buffering, and model inference.

```mermaid
flowchart LR
    subgraph Raw_Datasets["Raw Dataset Archives"]
        D1["MOT20 (gt.txt)"]
        D2["PETS 2009 (CVML XML / CSV)"]
        D3["NYGC Grand Central (Trajectories)"]
    end

    subgraph Adapters["Subsystem Adapters (crowdflow_dna/dataset/adapters/)"]
        A1["MOT20Adapter"]
        A2["PETS2009Adapter"]
        A3["NYGCAdapter"]
    end

    subgraph DTO["Unified Canonical Schema"]
        Schema["FrameAnnotationDTO
        - sequence_id, camera_id
        - frame_index, timestamp_s
        - tracks: List[TrackAnnotation]
          - bbox: BoundingBox
          - feet_point: (u, v)
          - ground_coord_m: (X_w, Y_w)
          - velocity_mps: (vx, vy)"]
    end

    subgraph Downstream["M3 Downstream Pipelines"]
        P1["Homography Metric Calibration"]
        P2["Spatial Proximity Graphs"]
        P3["Sliding Window Buffers (W=10)"]
        P4["Baseline ML & Tournament Models"]
    end

    D1 --> A1 --> Schema
    D2 --> A2 --> Schema
    D3 --> A3 --> Schema
    Schema --> P1
    Schema --> P2
    Schema --> P3
    Schema --> P4
```

---

## 2. Core Architectural Principles

1. **Zero Raw Media in Git**: In accordance with repository standards and academic copyright compliance, raw video sequences, images, and archives are **never** committed to version control.
2. **Cryptographic Provenance**: Every external dataset is paired with an authoritative `DatasetManifest` containing its official download URL, academic license terms, and canonical SHA-256 archive checksum.
3. **Strict Separation of Concerns**:
   - `DatasetManifest`: Legal, provenance, and archive metadata.
   - `DatasetRegistry`: Ingestion catalog and SHA-256 verification engine.
   - `DatasetAdapter`: Format-specific normalization into canonical DTOs.
   - `FrameAnnotationDTO`: Standardized, serializable transfer object.
4. **Bottom-Center Contact Geometry**: Ground-plane metric projection requires pedestrian feet points rather than bounding box centroids. All adapters automatically extract $(u, v) = ((x_1 + x_2) / 2.0, y_2)$.

---

## 3. Standardized Data Schemas

The ingestion subsystem implements the frozen contracts defined in `docs/m3/contracts/DATASET_SCHEMA.md`:

### 3.1 `BoundingBox`
Represents 2D pedestrian bounds in image coordinates:
- `x1, y1`: Top-left corner in pixels.
- `x2, y2`: Bottom-right corner in pixels.
- Properties: `width`, `height`, `area`, `center`, `bottom_center`.

### 3.2 `TrackAnnotation`
Represents an individual pedestrian track within a single video frame:
- `track_id`: Integer identifier persisting across frames.
- `bbox`: `BoundingBox` instance.
- `feet_point`: `(u, v)` bottom-center ground contact coordinates.
- `ground_coord_m`: Optional `(X_w, Y_w)` surveyed ground-plane coordinates in meters (populated when camera calibration is available, e.g. PETS 2009).
- `velocity_mps`: Optional `(vx, vy)` instantaneous ground velocity in m/s.
- `confidence`: Detection or visibility score $\in [0.0, 1.0]$.

### 3.3 `FrameAnnotationDTO`
Represents the macroscopic state and track list of a video frame:
- `dataset_name`: Origin dataset (`'mot20'`, `'pets2009'`, `'nygc'`).
- `sequence_id`: Sequence identifier (e.g. `'MOT20-01'`, `'S2_L1'`).
- `camera_id`: Camera viewpoint identifier.
- `frame_index`: Integer frame sequence number.
- `timestamp_s`: Elapsed time in seconds from sequence start.
- `tracks`: List of active `TrackAnnotation` records.
- `total_count`: Total active pedestrian count.
- `consensus_flow_class`: Optional macroscopic flow state class index.
- `label_confidence`: Inter-annotator consensus confidence score.

### 3.4 `DatasetManifest`
Encapsulates archive verification and legal parameters:
- `dataset_name`: Identifier string.
- `official_source_url`: Authoritative repository endpoint.
- `license_type`: Legal license string.
- `archive_sha256`: Expected SHA-256 cryptographic digest.
- `total_sequences`: Number of distinct sequences.
- `total_frames`: Aggregate frame count.
- `fps`: Native frame recording rate.
- `resolution`: `(width, height)` in pixels.
- `is_calibrated`: Boolean indicating whether official calibration is provided.
- `annotation_types`: List of supported annotations (`['bbox', 'track_id', '3d_world']`).

---

## 4. Dataset Adapters

### 4.1 `MOT20Adapter`
- **Benchmark**: Multi-Object Tracking Benchmark 2020 (Dendorfer et al., 2020).
- **Target Role**: Extreme density tracking and visual occlusion stress test.
- **Parsing Logic**:
  Parses native `gt.txt` format (`frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility`).
  - Filters active pedestrian entries: `class == 1` and `conf == 1.0`.
  - Computes bounding box $[bb\_left, bb\_top, bb\_left + bb\_width, bb\_top + bb\_height]$.
  - Calculates contact point $[bb\_left + bb\_width / 2.0, bb\_top + bb\_height]$.
  - Groups records by frame index and calculates relative timestamps $t = (f - f_0) / \text{fps}$.

### 4.2 `PETS2009Adapter`
- **Benchmark**: University of Reading Performance Evaluation of Tracking and Surveillance (Ferryman & Shahrokni, 2009).
- **Target Role**: Metric calibration and ground-plane velocity validation.
- **Parsing Logic**:
  - **XML Ingestion**: Parses CVML XML nodes `<frame number="..."> <objectlist> <object id="..."> <box h="..." w="..." xc="..." yc="..."/> <hypothesis><movement><point x="..." y="..."/></hypothesis>`.
  - **CSV Ingestion**: Parses tabular format `[frame, track_id, x1, y1, x2, y2, X_w, Y_w]`.
  - Extracts surveyed 3D world coordinates $(X_w, Y_w)$ in meters directly into `ground_coord_m`.

### 4.3 `NYGCAdapter`
- **Benchmark**: Grand Central Station Pedestrian Dataset (CUHK MMLab, Zhou et al., 2012 / Yi et al., 2015).
- **Target Role**: Long-horizon macroscopic flow dynamics, velocity divergence, and sliding window buffering.
- **Parsing Logic**:
  - Parses continuous concourse trajectories from CSV or whitespace-delimited files.
  - Automatically synthesizes bounding boxes around floor contact points $(x, y)$ using default pedestrian aspect dimensions $(20\text{ px} \times 40\text{ px})$ when explicit boxes are omitted.
  - Supports full bounding box records $[frame, track\_id, x_1, y_1, x_2, y_2]$.

---

## 5. Dataset Registry & Verification CLI

The `DatasetRegistry` class maintains canonical manifests and verifies file integrity using SHA-256 digests.

### 5.1 CLI Verification Tool (`scripts/datasets/download_datasets.py`)

Inspect registered datasets:
```bash
python scripts/datasets/download_datasets.py --list
```

Export frozen manifest JSON files:
```bash
python scripts/datasets/download_datasets.py --generate-manifest --output-dir docs/m3/manifests
```

Cryptographically verify a downloaded archive:
```bash
python scripts/datasets/download_datasets.py --dataset mot20 --verify ~/.crowddna/datasets/MOT20.zip
```

### 5.2 Python API Usage

```python
from pathlib import Path
from crowdflow_dna.dataset.registry import DatasetRegistry
from crowdflow_dna.dataset.adapters.mot20 import MOT20Adapter

# 1. Verify archive
registry = DatasetRegistry()
is_valid = registry.verify_archive("mot20", Path("~/.crowddna/datasets/MOT20.zip").expanduser())

# 2. Ingest annotations
adapter = MOT20Adapter(fps=25.0)
frames = adapter.parse_annotations("~/.crowddna/datasets/MOT20/train/MOT20-01", sequence_id="MOT20-01")

for frame in frames[:5]:
    print(f"Frame {frame.frame_index} ({frame.timestamp_s}s): {frame.total_count} pedestrians")
```
