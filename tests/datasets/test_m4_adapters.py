"""Unit, integrity, malformed-input, and real-data smoke tests for M4.1 dataset adapters."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import pytest
from scipy.io import savemat

from crowdflow_dna.dataset.adapters import (
    MallDatasetAdapter,
    MOT17Adapter,
    MOT20Adapter,
    PETS2009Adapter,
    ShanghaiTechAdapter,
    TownCentreAdapter,
)
from crowdflow_dna.dataset.registry import DatasetRegistry
from crowdflow_dna.dataset.schemas import DatasetAvailabilityStatus


def test_registry_m4_statuses_and_unverified_hashes() -> None:
    """Verify M4 dataset registry statuses and strict rejection of unverified archive hashes."""
    reg = DatasetRegistry(include_defaults=True)
    for name in (
        "mot20",
        "pets2009",
        "mot17",
        "town_centre",
        "mall",
        "shanghaitech_part_b",
        "nygc",
    ):
        assert reg.has_dataset(name)

    assert reg.get("mot20").availability_status == DatasetAvailabilityStatus.PARTIALLY_AVAILABLE
    assert reg.get("pets2009").availability_status == DatasetAvailabilityStatus.PARTIALLY_AVAILABLE
    assert reg.get("mot17").availability_status == DatasetAvailabilityStatus.UNVERIFIED_PENDING_DOWNLOAD
    assert reg.get("mall").calibration_level == "perspective_map"
    assert reg.get("town_centre").calibration_level == "metric_3d_metadata"

    with tempfile.NamedTemporaryFile("wb", delete=False) as tf:
        tf.write(b"dummy archive bytes")
        p = Path(tf.name)
    try:
        # Unverified archives must fail checksum verification
        assert reg.verify_archive("pets2009", p) is False
        assert reg.verify_archive("mot17", p) is False
        assert reg.verify_archive("mall", p) is False
    finally:
        if p.exists():
            p.unlink()


def test_mot17_adapter_parsing_and_seqinfo() -> None:
    """Test MOT17 adapter with seqinfo.ini FPS parsing and invalid row handling."""
    with tempfile.TemporaryDirectory() as tmp:
        seq_dir = Path(tmp) / "MOT17-09"
        gt_dir = seq_dir / "gt"
        gt_dir.mkdir(parents=True)
        (seq_dir / "seqinfo.ini").write_text(
            "[Sequence]\nname=MOT17-09\nframeRate=30\nseqLength=2\nimWidth=1920\nimHeight=1080\nimDir=img1\n",
            encoding="utf-8",
        )
        (gt_dir / "gt.txt").write_text(
            "1,1,100,200,50,120,1,1,0.95\n"
            "1,2,300,250,45,110,1,2,0.90\n"  # non-pedestrian class 2 ignored
            "2,1,105,202,50,120,1,1,0.92\n",
            encoding="utf-8",
        )
        adapter = MOT17Adapter()
        frames = adapter.parse_annotations(seq_dir, sequence_id="MOT17-09")
        assert len(frames) == 2
        assert frames[0].dataset_name == "mot17"
        assert frames[0].total_count == 1
        assert frames[0].timestamp_s == 0.0
        assert abs(frames[1].timestamp_s - (1.0 / 30.0)) < 1e-3

        bad_gt = gt_dir / "bad.txt"
        bad_gt.write_text("1,2,bad_col\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Malformed row"):
            adapter.parse_annotations(bad_gt, sequence_id="MOT17-09")


def test_town_centre_adapter_parsing_and_malformed() -> None:
    """Test Oxford Town Centre 12-column CSV parser, bodyValid filter, and malformed rows."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gt_file = root / "TownCentre-groundtruth.csv"
        gt_file.write_text(
            "0,0,1,1,100,50,120,75,90,45,140,210\n"
            "1,0,1,0,200,60,220,85,0,0,0,0\n"  # bodyValid=0 -> skipped
            "0,1,1,1,104,50,124,75,94,45,144,210\n",
            encoding="utf-8",
        )
        adapter = TownCentreAdapter(fps=25.0)
        frames = adapter.parse_annotations(gt_file)
        assert len(frames) == 2
        assert frames[0].dataset_name == "town_centre"
        assert frames[0].total_count == 1
        assert frames[0].tracks[0].track_id == 0
        assert frames[0].tracks[0].feet_point == (115.0, 210.0)
        assert frames[1].timestamp_s == pytest.approx(0.04, abs=1e-4)

        bad_file = root / "bad_tc.csv"
        bad_file.write_text("0,1,2,3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="expected 12 columns"):
            adapter.parse_annotations(bad_file)


def test_mall_dataset_adapter_mat_and_json_no_fake_bboxes() -> None:
    """Verify Mall point annotations preserve head_point modality and emit zero fake boxes."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mat_path = root / "mall_gt.mat"
        frame_dt = np.dtype([("loc", "O")])
        frames_arr = np.empty((1, 2), dtype=frame_dt)
        frames_arr[0, 0] = (np.array([[120.5, 220.0], [340.0, 180.5]], dtype=np.float64),)
        frames_arr[0, 1] = (np.array([[125.0, 222.0]], dtype=np.float64),)
        savemat(str(mat_path), {"frame": frames_arr})

        adapter = MallDatasetAdapter(fps=2.0)
        dtos = adapter.parse_annotations(mat_path)
        assert len(dtos) == 2
        assert dtos[0].annotation_modality == "head_point"
        assert dtos[0].tracks == []
        assert dtos[0].total_count == 2
        assert dtos[0].head_points[0].x == pytest.approx(120.5)
        assert dtos[1].total_count == 1

        json_path = root / "mall_gt.json"
        json_path.write_text(
            json.dumps({"frames": [{"frame_index": 5, "points": [[10, 20], [30, 40], [50, 60]]}]}),
            encoding="utf-8",
        )
        dtos_json = adapter.parse_annotations(json_path)
        assert len(dtos_json) == 1
        assert dtos_json[0].total_count == 3
        assert dtos_json[0].tracks == []


def test_shanghaitech_adapter_mat_and_integrity() -> None:
    """Verify ShanghaiTech Part B point parsing and paired image/gt integrity validation."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        img_dir = root / "images"
        gt_dir = root / "ground-truth"
        img_dir.mkdir()
        gt_dir.mkdir()

        (img_dir / "IMG_1.jpg").write_bytes(b"fakejpg")
        info = np.empty((1, 1), dtype=object)
        inner = np.empty((1, 1), dtype=object)
        inner[0, 0] = np.array([[50.0, 60.0], [110.0, 120.0], [200.0, 300.0]], dtype=np.float64)
        info[0, 0] = inner
        savemat(str(gt_dir / "GT_IMG_1.mat"), {"image_info": info})

        adapter = ShanghaiTechAdapter()
        assert adapter.validate_integrity(root) is True
        dtos = adapter.parse_annotations(gt_dir)
        assert len(dtos) == 1
        assert dtos[0].annotation_modality == "head_point"
        assert dtos[0].timestamp_s == 0.0
        assert dtos[0].tracks == []
        assert dtos[0].total_count == 3


def test_real_local_datasets_smoke() -> None:
    """Smoke-test adapters against genuine locally available PETS09 and MOT20 files if present."""
    pets_dir = Path("data/raw/pets2009")
    if (pets_dir / "gt" / "gt.txt").is_file() and (pets_dir / "S2_L1_View_001").is_dir():
        pets_adapter = PETS2009Adapter(fps=7.0)
        assert pets_adapter.validate_integrity(pets_dir) is True
        frames = pets_adapter.parse_annotations(pets_dir / "gt" / "gt.txt", sequence_id="S2_L1")
        assert len(frames) == 795

    mot20_01 = Path("data/raw/mot20/train/MOT20-01")
    if (mot20_01 / "gt" / "gt.txt").is_file():
        mot_adapter = MOT20Adapter()
        assert mot_adapter.validate_integrity(mot20_01) is True
        frames = mot_adapter.parse_annotations(mot20_01, sequence_id="MOT20-01")
        assert len(frames) == 429
