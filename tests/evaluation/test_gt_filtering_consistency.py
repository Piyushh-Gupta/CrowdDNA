"""Regression tests guarding MOT20 ground-truth filtering consistency.

Ensures explicit, non-silent handling of:
- MOTChallenge standard evaluation filter: class_id == 1, conf > 0, visibility >= 0.10
- Full crowd-count annotation set: class_id == 1, conf > 0, visibility >= 0.00
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from crowdflow_dna.dataset.adapters.mot20 import MOT20Adapter
from scripts.benchmark_perception import load_mot20_ground_truth
from scripts.run_error_decomposition import load_mot20_gt_flexible


def test_mot20_adapter_and_evaluator_visibility_consistency() -> None:
    """MOT20Adapter and MOT20 loader must agree explicitly on vis >= 0.10 vs vis >= 0.0."""
    sample_gt = (
        "1501,1,100,200,50,140,1,1,0.85\n"
        "1501,2,200,200,50,140,1,1,0.05\n"
        "1501,3,300,200,50,140,1,1,0.00\n"
        "1501,4,400,200,50,140,0,7,1.00\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        tmp.write(sample_gt)
        tmp_path = Path(tmp.name)

    try:
        adapter = MOT20Adapter()
        dtos_full = adapter.parse_annotations(tmp_path, "TEST", min_visibility=0.0)
        dtos_vis10 = adapter.parse_annotations(tmp_path, "TEST", min_visibility=0.10)
        recs_benchmark = load_mot20_ground_truth(tmp_path)
        recs_flex_full = load_mot20_gt_flexible(tmp_path, min_vis=0.0)
        recs_flex_vis10 = load_mot20_gt_flexible(tmp_path, min_vis=0.10)

        assert dtos_full[0].total_count == 3
        assert dtos_vis10[0].total_count == 1
        assert sum(1 for r in recs_benchmark if not r.ignore) == 1
        assert sum(1 for r in recs_flex_vis10 if not r.ignore) == 1
        assert sum(1 for r in recs_flex_full if not r.ignore) == 3
    finally:
        tmp_path.unlink(missing_ok=True)


def test_mot20_02_peak_gt_reconciliation_if_present() -> None:
    """When MOT20-02 GT exists locally, verify exact reconciliation of 28,310 vs 39,251 counts."""
    gt_path = Path("data/raw/mot20/train/MOT20-02/gt/gt.txt")
    if not gt_path.is_file():
        return

    vis10 = load_mot20_gt_flexible(gt_path, min_vis=0.10, start_frame=1501, end_frame=2000)
    full = load_mot20_gt_flexible(gt_path, min_vis=0.00, start_frame=1501, end_frame=2000)

    n_vis10 = sum(1 for r in vis10 if not r.ignore)
    n_full = sum(1 for r in full if not r.ignore)

    assert n_vis10 == 28310
    assert n_full == 39251
    assert n_full - n_vis10 == 10941
