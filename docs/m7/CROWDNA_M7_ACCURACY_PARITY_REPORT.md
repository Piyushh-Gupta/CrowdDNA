# CrowdDNA M7 accuracy parity

All **45** M6/M7 workload pairs passed the predeclared gates. The evaluation contains 30 analyzed frames per workload, drawn at interval 3 from the first 90 frames in PETS2009 S2.L1 View 001 and MOT20-01/02/03/05. Results use annotated frame IDs, MOT distractor treatment and the independent ground-truth counts. AP50 uses raw YOLO boxes. HOTA and IDF1 use TrackEval on MOT outputs. WAPE uses the mode-selected count.

| Acceptance criterion | Measured result |
| --- | --- |
| AP50 degradation at most 0.5 percentage points | 0.000 pp |
| HOTA and IDF1 degradation at most 1 point each | 0.000 pp each |
| WAPE increase at most 1 percentage point | 0.0893 pp maximum |
| State agreement at least 99% per eligible indicator and sequence | 100% in every evaluated group |
| Absolute rounded CSRNet integral difference at most 0.10 head | 0.08 head maximum |
| Absolute integer counting difference at most one pedestrian | One maximum, 15 frame-repetition comparisons changed across the full matrix |
| Frame order, source timestamps, calibration and exports | All source frame IDs, timestamps, calibration DTOs, MOT rows and complete annotated MP4 hashes matched |

The comparison required exact timeline equality outside the two CSRNet-dependent count fields, including indicator evidence, method selection and calibration gating. Counts on discrete workloads were exact. The warmed candidate reduced approximate convolution precision on Blackwell while retaining FP32 output accumulation. The 0.10-head tolerance allows centesimal variation in the raw integral. At most one integer can change when the integral crosses a rounding boundary; the WAPE gate independently bounds accumulated count effects. The thresholds were recorded after the separate CUDA screen and before the first final pair.

The M6 scientific CLI `run-all` completed using M7 code. Its output lives under `data/m7/scientific` and included calibration consistency, controlled-scenario and trajectory-reference evaluations. M6 production evidence and the existing annotation package were preserved. This verification measures engineering and scientific parity against M6. Independent behavioral validation remains **PENDING_INDEPENDENT_HUMAN_ANNOTATIONS**.

[Compact per-workload metrics](../../crowdflow_dna/benchmark/manifests/m7_performance_summary.json) · Per-repetition comparisons — `data/m7/parity.json` (local evidence; not tracked)

The compatibility probe also compared aggregate decoded BGR pixel hashes on one constant-rate MOT clip and one generated VFR clip at sampling intervals 1, 2, 3 and 5. All eight pairs matched M6 byte-for-byte. The full 429-frame MOT20-01 hybrid comparison passed with at most 0.03-head CSRNet delta and two one-pedestrian frame changes. Detailed files are under `data/m7`.
