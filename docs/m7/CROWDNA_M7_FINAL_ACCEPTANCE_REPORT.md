# CrowdDNA M7 final acceptance

M7 met the five-clip aggregate speedup target at **1.657×**, a **39.67%** time reduction. All **45** paired accuracy and scientific checks passed. Eleven of fifteen workloads reached 1.50× individually, and the fastest reached 2.08×. Dense hybrid and density workloads remained below source-video pace on the tested MOT20 clips. Independent behavioral validation remains pending.

## Verification

| Check | Outcome |
| --- | --- |
| Repository Ruff 0.3.2 | Passed |
| Complete backend regression suite | 886 passed, 9 skipped for the optional deployment checkpoint |
| CUDA-environment targeted regression suite | 113 passed |
| Frontend production build | Passed |
| Complete frontend regression suite | 78 passed across 11 files |
| Frontend lint | 0 errors, 12 existing fast-refresh warnings |
| M6 scientific CLI `run-all` | Passed with all five trajectory references and outputs under `data/m7/scientific` |
| Live Edge at `http://127.0.0.1:8000` | Three new jobs and a historical M5 job verified |
| Request cancellation and recovery | Active job stopped on frame 1, corrupt upload failed with an FFprobe error, and subsequent jobs completed |
| Exports | CSV, JSON, MOT, annotated video and source playback returned HTTP 200 for each live job |

The browser checks exercised sparse PETS2009 discrete tracking, dense MOT20-01 standalone density, and dense MOT20-05 hybrid. All three exposed CUDA runtime metadata, played the retained source, scrubbed, switched overlay modes, toggled boxes, and opened scientific evidence. History, Models, Analytics and Spatial loaded. Historical M5 job `503f936f-4380-43df-b85c-e80add2774d6` opened and loaded its retained source. The completed browser rerun recorded zero console errors. The 41-job history response fell from **22,434,457 bytes to 39,139 bytes** with summary mode. Detail and export endpoints retain complete data. Browser evidence is in `data/m7/browser`.

Backend tests used a workspace-local `PYG_HOME` for the generated PyTorch Geometric files. Node needed execution outside the Windows sandbox to resolve its working directory. The existing CUDA interpreter and driver were reused. The application is running at **http://127.0.0.1:8000**.

## Scope and evidence

- [Frozen baseline and reproduction](CROWDNA_M7_PERFORMANCE_BASELINE.md)
- [Performance, memory and experiment results](CROWDNA_M7_BENCHMARK_RESULTS.md)
- [Accuracy and scientific parity](CROWDNA_M7_ACCURACY_PARITY_REPORT.md)
- [Machine-readable workload manifest](../../crowdflow_dna/benchmark/manifests/m7_performance_summary.json)

The closure audit rescored the saved outputs and verified all workload repetitions, input hashes and checkpoint hashes. The live job records exposed CUDA FP32 YOLOv8s at 1600 px, batch 1, BoT-SORT, interval 3 and libx264. Both density modes exposed CUDA FP16 autocast with FP32 accumulation. Calibration, measurement and indicator implementations match frozen M6. Cancellation tests verify decoder closure and partial output removal. Cancellation is cooperative between frames. A blocked Windows FFmpeg pipe read or write may delay it.

The short-clip comparison measures offline processing on this RTX 5050. Performance outside the tested footage, original VFR packet timestamp fidelity, independent human observations and sustained real-time operation across dense modes remain open.

## Sustained and dense stress results

The full MOT20-01 hybrid workload improved **1.80×** from **54.53 s to 30.35 s**, with 143 matched analyzed frames and all parity gates passing. The 30-second MOT20-05 hybrid job completed with 250 analyzed frames in **60.97 s**. Those runs reached **0.57×** and **0.49×** source-video pace, respectively. The single MOT20-05 stress result confirms a dense workload completed and is outside the paired speedup summary.
