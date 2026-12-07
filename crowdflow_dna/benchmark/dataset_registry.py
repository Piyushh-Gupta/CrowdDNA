"""M6 Dataset Registry, Sequence-Level Partitioning, and Unified Trajectory Loader.

Inventories local verified benchmarks and external research corpora with explicit
provenance, licensing, viewpoint/calibration suitability, and sequence-level
development/validation/held-out partition enforcement (zero frame shuffling leakage).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class TrajectoryFrameRecord:
    """Unified pedestrian trajectory ground-truth record supporting 2D and 3D datasets."""

    frame_index: int  # 1-based source frame index
    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) pixels
    visibility: float = 1.0
    world_xy_m: Optional[Tuple[float, float]] = None  # Calibrated ground coords if supplied
    ignore: bool = False


@dataclass(frozen=True)
class DatasetEntry:
    """Structured scientific metadata entry for a local or external crowd dataset."""

    dataset_id: str
    name: str
    partition: str  # "dev", "val", "held_out", "calibration_ref", "external_reference"
    citation: str
    doi_or_url: str
    license: str
    availability: str  # "LOCAL_VERIFIED", "LOCAL_RAW_FRAMES_NO_GT", "EXTERNAL_NOT_DOWNLOADED"
    format_type: str
    viewpoint: str
    scene_type: str
    annotation_type: List[str]
    calibration_available: bool
    calibration_details: str
    suitable_indicators: List[str]
    unsupported_indicators: List[str]
    size_estimate: str
    local_path: Optional[str] = None
    notes: str = ""


M6_DATASET_CATALOG: List[DatasetEntry] = [
    DatasetEntry(
        dataset_id="MOT20-01",
        name="MOT20 Sequence 01 (Indoor Transit Station)",
        partition="dev",
        citation="Dendorfer et al. (2020), MOT20: A benchmark for multi object tracking in crowded scenes, arXiv:2003.09003",
        doi_or_url="https://motchallenge.net/data/MOT20/",
        license="CC BY-NC-SA 3.0 (Non-commercial research)",
        availability="LOCAL_VERIFIED",
        format_type="JPEG frames + MP4 (1920x1080, 25 FPS, 429f) + 9-col MOT GT",
        viewpoint="Elevated oblique indoor concourse",
        scene_type="Indoor crowded bidirectional transit corridor",
        annotation_type=["2D bounding box", "persistent track_id", "visibility", "distractor classes"],
        calibration_available=False,
        calibration_details="Uncalibrated monocular Mode A (pixel space only; no surveyed world GCPs)",
        suitable_indicators=["IND_OCCUPANCY", "IND_ACCUMULATION", "IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW", "IND_DIVERGENCE"],
        unsupported_indicators=["Physical ped/m^2 risk", "Physical m/s stagnation", "IND_BOTTLENECK (no labeled constriction)"],
        size_estimate="429 frames (~195 MB images + MP4)",
        local_path=r"C:\Users\piyus\Downloads\MOT20\MOT20\train\MOT20-01",
        notes="Development sequence used exclusively for perception parameter freeze and measurement inspection.",
    ),
    DatasetEntry(
        dataset_id="MOT20-02",
        name="MOT20 Sequence 02 (Outdoor Plaza Ingress)",
        partition="val",
        citation="Dendorfer et al. (2020), arXiv:2003.09003",
        doi_or_url="https://motchallenge.net/data/MOT20/",
        license="CC BY-NC-SA 3.0",
        availability="LOCAL_VERIFIED",
        format_type="JPEG frames + MP4 (1920x1080, 25 FPS, 2782f) + 9-col MOT GT",
        viewpoint="Elevated oblique outdoor square",
        scene_type="Outdoor ingress / dense plaza traversal",
        annotation_type=["2D bounding box", "persistent track_id", "visibility"],
        calibration_available=False,
        calibration_details="Uncalibrated Mode A",
        suitable_indicators=["IND_OCCUPANCY", "IND_ACCUMULATION", "IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW", "IND_DIVERGENCE"],
        unsupported_indicators=["Physical ped/m^2 risk", "Verified human panic/bottleneck onset"],
        size_estimate="2,782 frames (~1.2 GB)",
        local_path=r"C:\Users\piyus\Downloads\MOT20\MOT20\train\MOT20-02",
        notes="Validation sequence (scene-disjoint from MOT20-01).",
    ),
    DatasetEntry(
        dataset_id="MOT20-03",
        name="MOT20 Sequence 03 (Nighttime Steep Oblique Square)",
        partition="held_out",
        citation="Dendorfer et al. (2020), arXiv:2003.09003",
        doi_or_url="https://motchallenge.net/data/MOT20/",
        license="CC BY-NC-SA 3.0",
        availability="LOCAL_VERIFIED",
        format_type="JPEG frames + MP4 (1173x880, 25 FPS, 2405f) + 9-col MOT GT",
        viewpoint="Steep oblique wide-area nighttime surveillance",
        scene_type="Extreme density (~130 peds/f), low illumination",
        annotation_type=["2D bounding box", "persistent track_id", "visibility"],
        calibration_available=False,
        calibration_details="Uncalibrated Mode A; severe distance foreshortening across scene depth",
        suitable_indicators=["IND_OCCUPANCY", "IND_ACCUMULATION", "IND_MOVEMENT_REDUCTION"],
        unsupported_indicators=["Physical density/speed", "Close-up behavioural nuance under extreme occlusion"],
        size_estimate="2,405 frames (~850 MB)",
        local_path=r"C:\Users\piyus\Downloads\MOT20\MOT20\train\MOT20-03",
        notes="Held-out nighttime extreme-occlusion generalization stress test.",
    ),
    DatasetEntry(
        dataset_id="MOT20-05",
        name="MOT20 Sequence 05 (Busy Bidirectional Pedestrian Street)",
        partition="held_out",
        citation="Dendorfer et al. (2020), arXiv:2003.09003",
        doi_or_url="https://motchallenge.net/data/MOT20/",
        license="CC BY-NC-SA 3.0",
        availability="LOCAL_VERIFIED",
        format_type="JPEG frames + MP4 (1654x1080, 25 FPS, 3315f) + 9-col MOT GT",
        viewpoint="Elevated street corridor",
        scene_type="Extreme crowd density (~193 peds/f first 30s) with calm bidirectional flow",
        annotation_type=["2D bounding box", "persistent track_id", "visibility"],
        calibration_available=False,
        calibration_details="Uncalibrated Mode A",
        suitable_indicators=["IND_OCCUPANCY", "IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW", "IND_DIVERGENCE"],
        unsupported_indicators=["Physical ped/m^2 risk", "Human crowd-crush labels"],
        size_estimate="3,315 frames (~1.4 GB)",
        local_path=r"C:\Users\piyus\Downloads\MOT20\MOT20\train\MOT20-05",
        notes="Held-out primary stress test exposing bbox sum vs union inflation and polar disorder bidirectional alerts.",
    ),
    DatasetEntry(
        dataset_id="PETS2009-S2L1",
        name="PETS2009 S2.L1 View_001 (Sparse Outdoor Courtyard)",
        partition="calibration_ref",
        citation="Ferryman & Shahrokni (2009), PETS2009: Dataset and challenge, IEEE PETS-Winter, DOI: 10.1109/PETS-WINTER.2009.5399556",
        doi_or_url="10.1109/PETS-WINTER.2009.5399556",
        license="University of Reading Academic Research License",
        availability="LOCAL_VERIFIED",
        format_type="JPEG frames (768x576, 7 FPS, 795f) + 10-col 3D GT + Tsai View_001.xml",
        viewpoint="Elevated fixed outdoor campus camera",
        scene_type="Sparse pedestrian traversal (~5.6 peds/f)",
        annotation_type=["2D bbox", "track_id", "3D ground-plane world coords (X,Y,Z meters)", "Tsai XML"],
        calibration_available=True,
        calibration_details="Genuine 3D world ground coordinates in gt.txt + Tsai pinhole/extrinsics in View_001.xml",
        suitable_indicators=["IND_OCCUPANCY", "IND_MOVEMENT_REDUCTION", "IND_DIVERGENCE", "Mode B calibration accuracy"],
        unsupported_indicators=["IND_BOTTLENECK", "Dense crowd instability", "Crush/danger labels"],
        size_estimate="795 frames (~95 MB)",
        local_path="data/raw/pets2009/S2_L1_View_001",
        notes="Sparse control benchmark and primary empirical ground-plane Mode B spatial calibration validation set.",
    ),
    DatasetEntry(
        dataset_id="PETS2009-S2L2",
        name="PETS2009 S2.L2 View_001 (Moderate Crossing Crowd)",
        partition="val",
        citation="Ferryman & Shahrokni (2009), DOI: 10.1109/PETS-WINTER.2009.5399556",
        doi_or_url="10.1109/PETS-WINTER.2009.5399556",
        license="University of Reading Academic Research License",
        availability="LOCAL_RAW_FRAMES_NO_GT",
        format_type="JPEG frames (768x576, 7 FPS, 436f) + det.txt (no local gt.txt)",
        viewpoint="Same calibrated campus courtyard (View_001.xml)",
        scene_type="Moderate-density crossing/milling pedestrian flow",
        annotation_type=["Frames", "detector detections (no local gt.txt)"],
        calibration_available=True,
        calibration_details="Shares PETS2009 View_001.xml camera geometry",
        suitable_indicators=["Qualitative moderate-density inference acceptance"],
        unsupported_indicators=["GT trajectory scoring locally (gt.txt absent)"],
        size_estimate="436 frames (~52 MB)",
        local_path="data/raw/pets2009/S2_L2_View_001",
        notes="Available locally as image sequence + det.txt; usable for calibrated qualitative walkthroughs.",
    ),
    DatasetEntry(
        dataset_id="MALL-CUHK",
        name="Mall Crowd Counting Dataset (Chen et al.)",
        partition="held_out",
        citation="Chen, Loy, Gong & Xiang (2012), Feature Mining for Localised Crowd Counting, BMVC 2012",
        doi_or_url="https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html",
        license="Academic Research Use Only (CUHK / QMUL)",
        availability="LOCAL_VERIFIED",
        format_type="2000 JPEG frames (640x480, ~2 FPS) + mall_gt.mat head points + perspective_roi.mat",
        viewpoint="Fixed indoor shopping mall surveillance camera",
        scene_type="Indoor walkway with occluding pillars and varying lighting (13-53 heads, mean 31.16)",
        annotation_type=["Head point coordinates", "Per-frame head counts", "Perspective map & ROI mask"],
        calibration_available=False,
        calibration_details="Perspective normalization mask only (no metric 3D meters)",
        suitable_indicators=["Frame headcount WAPE", "Region count checks"],
        unsupported_indicators=["Trajectory velocity/order/counterflow (no track IDs in GT)"],
        size_estimate="2000 frames (~91 MB zip + extracted)",
        local_path="data/raw/mall/mall_dataset",
        notes="Strictly static head-point annotations; cannot evaluate velocity or track-ID indicators.",
    ),
    DatasetEntry(
        dataset_id="CROWDDNA-M6-SCENARIOS",
        name="CrowdDNA Controlled Physics Behavioural Scenarios",
        partition="dev/val/held_out",
        citation="CrowdDNA M6 Deterministic Kinematic Scenarios (Helbing social/kinematic patterns; non-real-world synthetic reference)",
        doi_or_url="crowdflow_dna/benchmark/scenarios.py",
        license="Internal Repository (MIT)",
        availability="LOCAL_VERIFIED",
        format_type="Deterministic Python trajectory generators across 9 scenarios x 3 split seeds",
        viewpoint="2D planar / image-mapped synthetic corridor and junction scenes",
        scene_type="Free-flow, ramp inflow, signal stopping, laminar/chaotic counterflow, crossing, constriction bottleneck, stop-and-go waves, radial expansion/contraction",
        annotation_type=["Exact agent positions", "exact velocities", "independent scenario condition intervals"],
        calibration_available=True,
        calibration_details="Known synthetic scale (px/m) by construction",
        suitable_indicators=list(("IND_OCCUPANCY", "IND_ACCUMULATION", "IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW", "IND_DIVERGENCE", "IND_BOTTLENECK", "IND_FLOW_INSTABILITY", "IND_COMBINED_CONGESTION")),
        unsupported_indicators=["Real-world optical occlusion", "Human psychological panic"],
        size_estimate="Generated in memory (~2 MB)",
        local_path="crowdflow_dna/benchmark/scenarios.py",
        notes="Verifies indicator formulas, threshold sensitivity, and controlled scenario separation without circular self-labeling.",
    ),
    # External research datasets (inventoried with verified citations & access constraints)
    DatasetEntry(
        dataset_id="MOT17",
        name="MOT17 Pedestrian Tracking Benchmark",
        partition="external_reference",
        citation="Milan et al. (2016), MOT16: A Benchmark for Multi-Object Tracking, arXiv:1603.00831",
        doi_or_url="https://motchallenge.net/data/MOT17/",
        license="CC BY-NC-SA 3.0",
        availability="EXTERNAL_NOT_DOWNLOADED",
        format_type="Video sequences (14 total) + MOT GT",
        viewpoint="Mixed static & moving street cameras",
        scene_type="Urban low-to-moderate pedestrian streets",
        annotation_type=["2D bbox", "track_id", "visibility"],
        calibration_available=False,
        calibration_details="Uncalibrated; mixed moving cameras require GMC",
        suitable_indicators=["IND_OCCUPANCY", "IND_ACCUMULATION", "IND_COUNTER_FLOW", "IND_DIVERGENCE"],
        unsupported_indicators=["Static-camera assumptions on moving sequences (e.g. MOT17-05/10/11/13)"],
        size_estimate="~5.5 GB",
    ),
    DatasetEntry(
        dataset_id="ETH-UCY",
        name="ETH BIWI Walking Pedestrians & UCY Crowds-by-Example",
        partition="external_reference",
        citation="Pellegrini et al. (ICCV 2009, DOI: 10.1109/ICCV.2009.5459260); Lerner et al. (CGF 2007, DOI: 10.1111/j.1467-8659.2007.01089.x)",
        doi_or_url="10.1109/ICCV.2009.5459260",
        license="Academic Research Use",
        availability="EXTERNAL_NOT_DOWNLOADED",
        format_type="World meter trajectory tables (obsmat.txt) + H.txt homographies + top-down AVI",
        viewpoint="Top-down / near-nadir building elevation",
        scene_type="Outdoor walkways, campus, hotel entrance, Zaragosa street (low-moderate density)",
        annotation_type=["World meter trajectories", "3x3 homography H"],
        calibration_available=True,
        calibration_details="Author-supplied H_pixel_to_world matrices (meters)",
        suitable_indicators=["IND_MOVEMENT_REDUCTION", "IND_COUNTER_FLOW", "IND_DIVERGENCE", "Mode B calibration"],
        unsupported_indicators=["Severe crush/bottlenecks", "Full body bboxes (point-annotated trajectories)"],
        size_estimate="~500 MB",
    ),
    DatasetEntry(
        dataset_id="JUELICH-PED-ARCHIVE",
        name="Forschungszentrum Jülich Pedestrian Dynamics Data Archive",
        partition="external_reference",
        citation="Boltes, Holl & Seyfried (FZ Jülich IAS-7), Pedestrian Dynamics Data Archive, DOI: 10.34735/ped.da",
        doi_or_url="https://ped.fz-juelich.de/da/",
        license="CC BY 4.0 (varies slightly per individual experiment record)",
        availability="EXTERNAL_NOT_DOWNLOADED",
        format_type="High-precision overhead PeTrack 3D trajectory TXT + overhead experiment video",
        viewpoint="Orthogonal overhead laboratory camera (minimum occlusion)",
        scene_type="Controlled corridor, unidirectional, bidirectional counterflow, T-junction, and bottleneck constriction experiments",
        annotation_type=["Precision metric head trajectories (x, y, z, frame) in meters"],
        calibration_available=True,
        calibration_details="Sub-centimeter photogrammetric laboratory calibration",
        suitable_indicators=["All kinematic & fundamental-diagram indicators, real bottleneck constrictions, bidirectional lane formation"],
        unsupported_indicators=["Side-angle CCTV appearance invariance (overhead laboratory hats)"],
        size_estimate="~100 MB - 2 GB per experiment",
    ),
    DatasetEntry(
        dataset_id="UMN-UNUSUAL",
        name="UMN Unusual Crowd Activity Dataset",
        partition="external_reference",
        citation="Mehran, Oyama & Shah (CVPR 2009), Abnormal Crowd Behavior Detection using Social Force Model, DOI: 10.1109/CVPR.2009.5206641",
        doi_or_url="http://mha.cs.umn.edu/proj_events.shtml",
        license="University of Minnesota Academic Research",
        availability="EXTERNAL_NOT_DOWNLOADED",
        format_type="AVI video clips across 3 scenes (11 staged normal-to-dispersion videos)",
        viewpoint="Elevated outdoor/indoor surveillance",
        scene_type="Staged sudden crowd scatter / radial dispersion events (acted)",
        annotation_type=["Frame-level Normal/Abnormal binary labels"],
        calibration_available=False,
        calibration_details="Uncalibrated",
        suitable_indicators=["IND_FLOW_INSTABILITY", "IND_ACCUMULATION", "Radial dispersal sensitivity"],
        unsupported_indicators=["Authentic unscripted panic/injuries", "Individual bbox tracking GT"],
        size_estimate="~150 MB",
    ),
    DatasetEntry(
        dataset_id="SHANGHAITECH-COUNTING",
        name="ShanghaiTech Part A & B + WorldExpo'10 + NWPU-Crowd + UCSD/UCF",
        partition="external_reference",
        citation="Zhang et al. (CVPR 2016, DOI: 10.1109/CVPR.2016.70); Chan et al. (UCSD CVPR 2008); Idrees et al. (UCF); Wang et al. (NWPU-Crowd TPAMI 2020)",
        doi_or_url="10.1109/CVPR.2016.70",
        license="Academic Research Use Only",
        availability="EXTERNAL_NOT_DOWNLOADED",
        format_type="Still images (ShanghaiTech/NWPU) or low-FPS ROI head points (WorldExpo'10) / optical flow anomaly (UCSD/UCF)",
        viewpoint="Heterogeneous internet / CCTV cameras",
        scene_type="Static crowd counting (ShanghaiTech/NWPU), plaza (WorldExpo'10), walkway anomaly (UCSD)",
        annotation_type=["Head point maps (still images) or anomaly clips"],
        calibration_available=False,
        calibration_details="Perspective map in WorldExpo'10 only; none for trajectories in still datasets",
        suitable_indicators=["CSRNet spatial headcount benchmarks only (still datasets)"],
        unsupported_indicators=["All temporal/velocity/counterflow/bottleneck indicators on still-image corpora"],
        size_estimate="1-16 GB",
    ),
]


def enforce_sequence_partition(sequence_ids: Sequence[str], split_name: str) -> None:
    """Verify evaluated sequences belong strictly to the declared sequence partition (anti-leakage)."""
    allowed_by_split = {
        "dev": {"MOT20-01", "PETS2009-S2L1"},
        "val": {"MOT20-02", "PETS2009-S2L1", "PETS2009-S2L2"},
        "held_out": {"MOT20-03", "MOT20-05", "MALL-CUHK"},
    }
    allowed = allowed_by_split.get(split_name)
    if allowed is None:
        return
    for sid in sequence_ids:
        if sid not in allowed:
            raise ValueError(
                f"Partition leakage violation: sequence '{sid}' is not permitted in split '{split_name}' (allowed={sorted(allowed)})."
            )


def load_gt_trajectories_unified(
    gt_path: Path,
    dataset_format: str = "auto",
    min_visibility: float = 0.0,
) -> List[TrajectoryFrameRecord]:
    """Load MOTChallenge 9-column OR PETS2009 10-column 3D world ground truth trajectories."""
    if not gt_path.is_file():
        raise FileNotFoundError(f"Trajectory GT file not found: {gt_path}")

    records: List[TrajectoryFrameRecord] = []
    with open(gt_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            clean = raw_line.split("#")[0].strip()
            if not clean:
                continue
            cols = [c.strip() for c in clean.split(",")]
            if len(cols) < 6:
                continue

            frame_idx = int(float(cols[0]))
            track_id = int(float(cols[1]))
            x, y, w, h = float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])
            if w <= 0.0 or h <= 0.0:
                continue

            conf = float(cols[6]) if len(cols) > 6 else 1.0
            fmt = dataset_format
            if fmt == "auto":
                if len(cols) >= 10 and "." in cols[7]:
                    fmt = "pets3d"
                elif len(cols) == 10 and float(cols[9]) == 0.0 and float(cols[7]) < 0.0:
                    fmt = "pets3d"
                else:
                    fmt = "mot20"

            if fmt == "pets3d" and len(cols) >= 9:
                wx = float(cols[7])
                wy = float(cols[8])
                records.append(
                    TrajectoryFrameRecord(
                        frame_index=frame_idx,
                        track_id=track_id,
                        bbox=(x, y, x + w, y + h),
                        visibility=1.0,
                        world_xy_m=(wx, wy),
                        ignore=(conf <= 0.0),
                    )
                )
            else:
                class_id = int(float(cols[7])) if len(cols) > 7 else 1
                vis = float(cols[8]) if len(cols) > 8 else 1.0
                if class_id == 1:
                    is_ignored = (conf <= 0.0) or (vis < min_visibility)
                elif class_id in {2, 7, 8, 12}:
                    is_ignored = True
                else:
                    continue
                records.append(
                    TrajectoryFrameRecord(
                        frame_index=frame_idx,
                        track_id=track_id,
                        bbox=(x, y, x + w, y + h),
                        visibility=vis,
                        world_xy_m=None,
                        ignore=is_ignored,
                    )
                )
    return records


def export_dataset_registry_json(out_path: str | Path) -> Path:
    """Serialize M6 dataset registry with live local disk availability verification."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    serialized: List[Dict[str, Any]] = []
    for entry in M6_DATASET_CATALOG:
        row = asdict(entry)
        row["local_exists"] = bool(entry.local_path and Path(entry.local_path).exists())
        serialized.append(row)
    payload = {
        "schema_version": "m6.dataset_registry.v1",
        "partition_policy": "Strict sequence/scenario-disjoint split (no frame shuffling between dev, val, held_out).",
        "total_entries": len(serialized),
        "datasets": serialized,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
