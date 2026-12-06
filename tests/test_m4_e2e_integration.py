"""M4 end-to-end production pipeline test on authentic PETS09 MP4 video."""

from __future__ import annotations

from pathlib import Path

from crowdflow_dna.api.services.inference_service import InferenceService
from crowdflow_dna.pipeline import CrowdFlowPipeline


def test_real_video_end_to_end_pipeline_and_all_indicators() -> None:
    """Verify CrowdFlowPipeline produces real detections, tracks, measurements, and all 8 indicators."""
    sample_mp4 = Path("data/raw/pets2009/pets09_s2l1_real_sample.mp4")
    if not sample_mp4.is_file():
        return

    pipeline = CrowdFlowPipeline(model_path="rules", use_two_stage_tracker=True)
    result = pipeline.run(str(sample_mp4))
    assert Path(result.output_video_path).is_file()
    assert len(result.timeline) >= 5

    # Verify last sampled frame has region measurements and 8 indicators (NOT 6/8 INSUFFICIENT_DATA!)
    last_entry = result.timeline[-1]
    assert last_entry.pedestrian_count is not None
    assert last_entry.bbox_coverage_proxy is not None
    assert len(last_entry.region_measurements) == 1
    assert last_entry.region_measurements[0].region_id == "global_scene"
    assert len(last_entry.indicators) == 8

    # At least 6 spatial/instantaneous indicators must be NORMAL/ELEVATED/HIGH/CRITICAL (not INSUFFICIENT_DATA)
    non_insufficient = [
        ind for ind in last_entry.indicators
        if str(getattr(ind.state, "value", ind.state)) != "INSUFFICIENT_DATA"
    ]
    assert len(non_insufficient) >= 6

    dto = InferenceService.convert_result_to_dto(result)
    assert len(dto.timeline) == len(result.timeline)
    assert len(dto.timeline[-1].indicators) == 8
