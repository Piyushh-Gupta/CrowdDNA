"""Reproducible MOTChallenge benchmarking suite for CrowdDNA.

Provides MOT20 sequence metadata loading, official ground-truth filtering,
frame-alignment validation, counting accuracy metrics, TrackEval / CLEAR-MOT
tracking metrics, standard MOT prediction export, and a CLI runner.
"""

from crowdflow_dna.benchmark.metrics import (
    CountingMetrics,
    PerFrameCountRecord,
    compute_counting_metrics,
    evaluate_with_trackeval,
    export_mot_predictions,
    write_counting_csv,
)
from crowdflow_dna.benchmark.mot_loader import (
    MOT_DISTRACTOR_CLASSES,
    MOTSequenceData,
    SequenceInfo,
    SampledFrameMapping,
    build_sampled_frame_mappings,
    load_mot_sequence,
    parse_seqinfo,
    validate_frame_alignment,
)
from crowdflow_dna.benchmark.runner import (
    BenchmarkConfig,
    BenchmarkResult,
    evaluate_job_json_baseline,
    run_mot_benchmark,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkResult",
    "CountingMetrics",
    "MOTSequenceData",
    "MOT_DISTRACTOR_CLASSES",
    "PerFrameCountRecord",
    "SampledFrameMapping",
    "SequenceInfo",
    "build_sampled_frame_mappings",
    "compute_counting_metrics",
    "evaluate_job_json_baseline",
    "evaluate_with_trackeval",
    "export_mot_predictions",
    "load_mot_sequence",
    "parse_seqinfo",
    "run_mot_benchmark",
    "validate_frame_alignment",
    "write_counting_csv",
]
