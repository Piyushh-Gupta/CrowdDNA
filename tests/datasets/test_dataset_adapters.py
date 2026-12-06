"""Unit tests for dataset adapters (MOT20, PETS 2009, NYGC) using synthetic fixtures."""

from __future__ import annotations

from pathlib import Path
import tempfile
import pytest

from crowdflow_dna.dataset.adapters.mot20 import MOT20Adapter
from crowdflow_dna.dataset.adapters.nygc import NYGCAdapter
from crowdflow_dna.dataset.adapters.pets2009 import PETS2009Adapter


def test_mot20_adapter_parsing() -> None:
    """Test parsing MOT20 gt.txt ground-truth annotations."""
    adapter = MOT20Adapter(fps=25.0)

    # Line format: frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility
    gt_content = """# MOT20 synthetic ground truth
1, 1, 100.0, 200.0, 50.0, 100.0, 1, 1, 0.95
1, 2, 300.0, 250.0, 40.0, 90.0, 1, 1, 0.80
1, 3, 500.0, 300.0, 60.0, 120.0, 0, 1, 0.50 # Inactive (conf=0), should be skipped
1, 4, 600.0, 350.0, 45.0, 85.0, 1, 2, 0.90 # Class 2 (vehicle), should be skipped
2, 1, 105.0, 202.0, 50.0, 100.0, 1, 1, 0.95
2, 2, 302.0, 252.0, 40.0, 90.0, 1, 1, 0.85
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        gt_path = Path(tmp_dir) / "gt.txt"
        gt_path.write_text(gt_content, encoding="utf-8")

        dtos = adapter.parse_annotations(gt_path, sequence_id="MOT20-01", camera_id="cam_main")

        assert len(dtos) == 2  # Frames 1 and 2
        f1 = dtos[0]
        assert f1.frame_index == 1
        assert f1.timestamp_s == 0.0
        assert f1.total_count == 2  # Only active pedestrians (ID 1, 2)
        assert len(f1.tracks) == 2

        track1 = next(t for t in f1.tracks if t.track_id == 1)
        assert track1.bbox.x1 == 100.0
        assert track1.bbox.y1 == 200.0
        assert track1.bbox.x2 == 150.0
        assert track1.bbox.y2 == 300.0
        assert track1.feet_point == (125.0, 300.0)
        assert track1.confidence == 0.95

        f2 = dtos[1]
        assert f2.frame_index == 2
        assert f2.timestamp_s == round(1.0 / 25.0, 4)
        assert f2.total_count == 2


def test_mot20_adapter_integrity_and_stream() -> None:
    """Test MOT20 sequence directory validation and frame streamer."""
    adapter = MOT20Adapter()

    with tempfile.TemporaryDirectory() as tmp_dir:
        seq_dir = Path(tmp_dir) / "MOT20-02"
        img_dir = seq_dir / "img1"
        gt_dir = seq_dir / "gt"
        img_dir.mkdir(parents=True)
        gt_dir.mkdir(parents=True)

        (gt_dir / "gt.txt").write_text("1, 1, 10, 10, 20, 20, 1, 1, 1.0\n", encoding="utf-8")
        (img_dir / "000001.jpg").touch()
        (img_dir / "000002.jpg").touch()

        assert adapter.validate_integrity(seq_dir) is True

        frames = list(adapter.get_video_stream(seq_dir))
        assert len(frames) == 2
        assert frames[0].name == "000001.jpg"


def test_pets2009_adapter_xml_parsing() -> None:
    """Test parsing PETS 2009 CVML-style XML ground truth."""
    adapter = PETS2009Adapter(fps=7.0)

    xml_content = """<?xml version="1.0" encoding="utf-8"?>
<dataset>
    <frame number="0">
        <objectlist>
            <object id="101">
                <box h="100.0" w="40.0" xc="200.0" yc="300.0"/>
                <hypothesis>
                    <movement>
                        <point x="4.5" y="-2.1"/>
                    </movement>
                </hypothesis>
            </object>
        </objectlist>
    </frame>
    <frame number="1">
        <objectlist>
            <object id="101">
                <box h="100.0" w="40.0" xc="205.0" yc="302.0"/>
                <hypothesis>
                    <movement>
                        <point x="4.8" y="-2.0"/>
                    </movement>
                </hypothesis>
            </object>
        </objectlist>
    </frame>
</dataset>
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        xml_path = Path(tmp_dir) / "pets_gt.xml"
        xml_path.write_text(xml_content, encoding="utf-8")

        dtos = adapter.parse_annotations(xml_path, sequence_id="S2_L1", camera_id="View_001")
        assert len(dtos) == 2

        f0 = dtos[0]
        assert f0.frame_index == 0
        assert f0.total_count == 1
        t = f0.tracks[0]
        assert t.track_id == 101
        assert t.bbox.x1 == 180.0
        assert t.bbox.y1 == 250.0
        assert t.bbox.x2 == 220.0
        assert t.bbox.y2 == 350.0
        assert t.feet_point == (200.0, 350.0)
        assert t.ground_coord_m == (4.5, -2.1)


def test_pets2009_adapter_csv_parsing() -> None:
    """Test parsing PETS 2009 CSV ground truth with 3D world coordinates."""
    adapter = PETS2009Adapter(fps=25.0)

    # Format: frame, track_id, x1, y1, x2, y2, X_w, Y_w
    csv_content = """1, 12, 100.0, 150.0, 140.0, 250.0, 1.25, -0.75
1, 15, 200.0, 180.0, 230.0, 260.0, 3.50, -1.20
2, 12, 102.0, 151.0, 142.0, 251.0, 1.30, -0.72
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "pets_gt.csv"
        csv_path.write_text(csv_content, encoding="utf-8")

        dtos = adapter.parse_annotations(csv_path, sequence_id="S1_L1")
        assert len(dtos) == 2
        assert dtos[0].total_count == 2
        assert dtos[0].tracks[0].ground_coord_m == (1.25, -0.75)


def test_nygc_adapter_point_and_box_parsing() -> None:
    """Test NYGC Grand Central trajectory parsing for point and box records."""
    adapter = NYGCAdapter(fps=25.0)

    # Mix of point records (frame, id, x, y) and box records (frame, id, x1, y1, x2, y2)
    traj_content = """# NYGC Trajectories
1, 1, 350.0, 200.0
1, 2, 400.0, 180.0, 420.0, 220.0
2, 1, 352.0, 201.0
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        traj_path = Path(tmp_dir) / "trajectories.txt"
        traj_path.write_text(traj_content, encoding="utf-8")

        dtos = adapter.parse_annotations(traj_path, sequence_id="GrandCentral")
        assert len(dtos) == 2

        f1 = dtos[0]
        assert f1.total_count == 2

        # Point record (id=1): foot contact at (350.0, 200.0)
        t1 = next(t for t in f1.tracks if t.track_id == 1)
        assert t1.feet_point == (350.0, 200.0)
        assert t1.bbox.y2 == 200.0
        assert t1.bbox.width == NYGCAdapter.DEFAULT_PED_WIDTH
        assert t1.bbox.height == NYGCAdapter.DEFAULT_PED_HEIGHT

        # Box record (id=2)
        t2 = next(t for t in f1.tracks if t.track_id == 2)
        assert t2.bbox.x1 == 400.0
        assert t2.bbox.y1 == 180.0
        assert t2.bbox.x2 == 420.0
        assert t2.bbox.y2 == 220.0
        assert t2.feet_point == (410.0, 220.0)


def test_adapter_error_handling() -> None:
    """Test adapter resilience when files are missing or malformed."""
    mot_adapter = MOT20Adapter()
    with pytest.raises(FileNotFoundError):
        mot_adapter.parse_annotations("nonexistent/gt.txt", sequence_id="S0")

    with tempfile.TemporaryDirectory() as tmp_dir:
        bad_file = Path(tmp_dir) / "corrupt.txt"
        bad_file.write_text("invalid, csv, line\n", encoding="utf-8")
        with pytest.raises(ValueError):
            mot_adapter.parse_annotations(bad_file, sequence_id="S0")


def test_pets2009_image_sequence_streaming_and_natural_ordering() -> None:
    """Verify that JPEG frames are streamed in natural numerical order regardless of digit padding."""
    adapter = PETS2009Adapter(fps=7.0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        seq_dir = Path(tmp_dir) / "S2_L1_View_001"
        seq_dir.mkdir()

        # Create mixed frame filenames (unpadded frame_1, frame_2, frame_10, and zero-padded frame_0000)
        names = ["frame_10.jpg", "frame_2.jpg", "frame_1.jpg", "frame_0000.jpg"]
        for name in names:
            (seq_dir / name).write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)  # Dummy JPEG header

        streamed = list(adapter.get_video_stream(seq_dir))
        assert len(streamed) == 4
        # Natural sort should order: frame_0000 (0), frame_1 (1), frame_2 (2), frame_10 (10)
        assert [p.name for p in streamed] == [
            "frame_0000.jpg",
            "frame_1.jpg",
            "frame_2.jpg",
            "frame_10.jpg",
        ]


def test_pets2009_load_frame_decoding() -> None:
    """Verify that valid JPEG image frames are correctly decoded to numpy arrays."""
    import cv2
    import numpy as np

    adapter = PETS2009Adapter(fps=7.0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        frame_path = Path(tmp_dir) / "frame_0000.jpg"
        dummy_img = np.zeros((100, 150, 3), dtype=np.uint8)
        dummy_img[:, :] = (120, 80, 40)
        cv2.imwrite(str(frame_path), dummy_img)

        decoded = adapter.load_frame(frame_path)
        assert isinstance(decoded, np.ndarray)
        assert decoded.shape == (100, 150, 3)
        assert abs(int(decoded[0, 0, 0]) - 120) <= 2

        # Corrupted / non-image file should raise ValueError
        corrupt_path = Path(tmp_dir) / "corrupt.jpg"
        corrupt_path.write_bytes(b"not an image")
        with pytest.raises(ValueError):
            adapter.load_frame(corrupt_path)

        # Missing file should raise FileNotFoundError
        with pytest.raises(FileNotFoundError):
            adapter.load_frame(Path(tmp_dir) / "nonexistent.jpg")


def test_pets2009_calibration_xml_parsing() -> None:
    """Verify parsing of PETS 2009 Tsai camera calibration XML metadata."""
    adapter = PETS2009Adapter(fps=7.0)

    calib_xml = """<?xml version="1.0" encoding="utf-8"?>
<camera id="View_001">
  <geometry>
    <width>768</width>
    <height>576</height>
    <nc>768</nc>
    <nr>576</nr>
    <sx>0.0084</sx>
    <sy>0.0084</sy>
    <cx>384.0</cx>
    <cy>288.0</cy>
    <f>8.5</f>
    <kappa1>0.001</kappa1>
    <tx>12.45</tx>
    <ty>-3.20</ty>
    <tz>4.80</tz>
    <rx>0.785</rx>
    <ry>0.0</ry>
    <rz>-1.57</rz>
  </geometry>
</camera>
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        calib_path = Path(tmp_dir) / "View_001.xml"
        calib_path.write_text(calib_xml, encoding="utf-8")

        calib_data = adapter.parse_calibration_xml(calib_path)
        assert calib_data["camera_id"] == "View_001"
        assert calib_data["width"] == 768
        assert calib_data["height"] == 576

        intr = calib_data["intrinsics"]
        assert intr["cx"] == 384.0
        assert intr["cy"] == 288.0
        assert intr["f"] == 8.5
        assert intr["kappa1"] == 0.001

        extr = calib_data["extrinsics"]
        assert extr["tx"] == 12.45
        assert extr["ty"] == -3.20
        assert extr["tz"] == 4.80
        assert extr["rx"] == 0.785


def test_pets2009_authentic_tsai_calibration_xml_schema() -> None:
    """Verify parsing against the exact authentic University of Reading PETS 2009 View_001.xml schema."""
    adapter = PETS2009Adapter(fps=7.0)

    authentic_xml = """<?xml version="1.0" encoding="UTF-8"?>
<Camera name="View_001">
\t<Geometry width="768" height="576" ncx="7.9500000000e+02" nfx="7.5200000000e+02" dx="4.8500000000e-03" dy="4.6500000000e-03" dpx="5.1273271277e-03" dpy="4.6500000000e-03"/>
\t<Intrinsic focal="5.5549183034e+00" kappa1="5.1113043639e-03" cx="3.2422149053e+02" cy="2.8256650051e+02" sx="1.0937855397e+00"/>
\t<Extrinsic tx="8.2873214225e+02" ty="-3.1754796051e+03" tz="3.5469298547e+04" rx="2.0405458695e+00" ry="-8.9337703748e-01" rz="-4.3056124791e-01"/>
</Camera>
"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        calib_path = Path(tmp_dir) / "View_001.xml"
        calib_path.write_text(authentic_xml, encoding="utf-8")

        data = adapter.parse_calibration_xml(calib_path)
        assert data["camera_id"] == "View_001"
        assert data["width"] == 768
        assert data["height"] == 576

        intr = data["intrinsics"]
        assert intr["nc"] == 795.0
        assert intr["nr"] == 752.0
        assert abs(intr["sx"] - 1.0937855) < 1e-6
        assert abs(intr["cx"] - 324.22149) < 1e-4
        assert abs(intr["cy"] - 282.56650) < 1e-4
        assert abs(intr["f"] - 5.5549183) < 1e-6
        assert abs(intr["kappa1"] - 0.0051113) < 1e-6

        extr = data["extrinsics"]
        assert abs(extr["tx"] - 828.73214) < 1e-4
        assert abs(extr["ty"] - (-3175.4796)) < 1e-4
        assert abs(extr["tz"] - 35469.2985) < 1e-4
        assert abs(extr["rx"] - 2.0405458) < 1e-6
        assert abs(extr["ry"] - (-0.893377)) < 1e-6
        assert abs(extr["rz"] - (-0.430561)) < 1e-6


def test_pets2009_temporal_window_extraction_from_image_sequence() -> None:
    """Verify temporal window extraction directly from a directory of JPEG frames."""
    adapter = PETS2009Adapter(fps=7.0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        seq_dir = Path(tmp_dir) / "PETS_S2L1"
        seq_dir.mkdir()

        # Create 35 dummy frames (should yield 3 windows of 10 frames with stride 10)
        for i in range(35):
            (seq_dir / f"frame_{i:04d}.jpg").write_bytes(b"\xff\xd8" + b"\x00" * 10)

        windows = adapter.extract_temporal_windows(
            sequence_path=seq_dir,
            sequence_id="PETS2009-S2L1",
            window_size_frames=10,
            stride_frames=10,
            fps=7.0,
            camera_id="View_001",
        )

        assert len(windows) == 3
        w0 = windows[0]
        assert w0.window_id == "PETS2009-S2L1_F000000_F000009_W0000"
        assert w0.start_frame == 0
        assert w0.end_frame == 9
        assert w0.start_time_s == 0.0
        assert w0.end_time_s == round(9 / 7.0, 4)
        assert w0.duration_s == round(10 / 7.0, 4)
        assert w0.fps == 7.0
        assert w0.camera_id == "View_001"


def test_pets2009_real_media_validation_if_available() -> None:
    """Validate genuine PETS09-S2L1 real media if staged under data/raw/pets2009."""
    repo_root = Path(__file__).resolve().parents[2]
    seq_dir = repo_root / "data" / "raw" / "pets2009" / "S2_L1_View_001"
    calib_file = repo_root / "data" / "raw" / "pets2009" / "View_001.xml"

    if not seq_dir.is_dir() or not calib_file.is_file():
        pytest.skip("Real PETS09-S2L1 media or calibration XML not staged on disk.")

    adapter = PETS2009Adapter(fps=7.0)

    # Validate image sequence
    frames = list(adapter.get_video_stream(seq_dir))
    assert len(frames) == 795
    assert frames[0].name == "000001.jpg"
    assert frames[399].name == "000400.jpg"
    assert frames[-1].name == "000795.jpg"

    # Validate image decoding and geometry
    img1 = adapter.load_frame(frames[0])
    assert img1.shape == (576, 768, 3)
    assert img1.dtype.name == "uint8"

    img400 = adapter.load_frame(frames[399])
    assert img400.shape == (576, 768, 3)
    assert img400.dtype.name == "uint8"

    img795 = adapter.load_frame(frames[-1])
    assert img795.shape == (576, 768, 3)
    assert img795.dtype.name == "uint8"

    # Validate calibration XML parsing
    calib = adapter.parse_calibration_xml(calib_file)
    assert calib["camera_id"] == "View_001"
    assert calib["width"] == 768
    assert calib["height"] == 576
    assert abs(calib["intrinsics"]["f"] - 5.5549183) < 1e-4

    # Validate temporal window extraction (30 windows of 10 frames @ 7.0 FPS)
    windows = adapter.extract_temporal_windows(
        sequence_path=seq_dir,
        sequence_id="PETS09-S2L1",
        window_size_frames=10,
        stride_frames=10,
        fps=7.0,
        camera_id="View_001",
        max_windows=30,
    )
    assert len(windows) == 30
    assert windows[0].window_id == "PETS09-S2L1_F000000_F000009_W0000"
    assert windows[0].start_frame == 0
    assert windows[0].end_frame == 9
    assert windows[0].fps == 7.0
    assert windows[29].window_id == "PETS09-S2L1_F000290_F000299_W0029"
    assert windows[29].start_frame == 290
    assert windows[29].end_frame == 299


