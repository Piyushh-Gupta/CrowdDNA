# CrowdDNA M7 benchmark results

M7 reduced aggregate pipeline and DTO serialization time from **399.76 s to 241.19 s**, a **1.657×** speedup and **39.67%** time reduction. The aggregate divides the sum of all 45 M6 run durations by the sum of the matching 45 M7 durations. Eleven of fifteen workloads reached 1.50× using the ratio of median durations. Results ranged from **1.35× to 2.08×**. Each row contains three measured repetitions on identical video hashes.

| Sequence | Mode | M6 median seconds | M7 median seconds | Speedup | M7 analyzed FPS | M7 source-video pace |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MOT20-01 | Discrete | 7.18 | 3.45 | 2.08× | 8.69 | 1.04× |
| MOT20-01 | Hybrid | 12.77 | 6.90 | 1.85× | 4.35 | 0.52× |
| MOT20-01 | Density | 11.33 | 6.45 | 1.76× | 4.65 | 0.56× |
| MOT20-02 | Discrete | 7.50 | 3.77 | 1.99× | 7.96 | 0.95× |
| MOT20-02 | Hybrid | 12.13 | 6.83 | 1.78× | 4.40 | 0.53× |
| MOT20-02 | Density | 11.34 | 6.80 | 1.67× | 4.41 | 0.53× |
| MOT20-03 | Discrete | 4.92 | 2.77 | 1.77× | 10.81 | 1.30× |
| MOT20-03 | Hybrid | 8.41 | 5.69 | 1.48× | 5.27 | 0.63× |
| MOT20-03 | Density | 9.01 | 5.95 | 1.51× | 5.04 | 0.61× |
| MOT20-05 | Discrete | 7.92 | 4.16 | 1.90× | 7.21 | 0.87× |
| MOT20-05 | Hybrid | 12.85 | 7.84 | 1.64× | 3.82 | 0.46× |
| MOT20-05 | Density | 12.19 | 9.05 | 1.35× | 3.31 | 0.40× |
| PETS2009 | Discrete | 2.55 | 1.90 | 1.35× | 15.82 | 6.78× |
| PETS2009 | Hybrid | 6.26 | 3.97 | 1.57× | 7.55 | 3.24× |
| PETS2009 | Density | 6.01 | 4.08 | 1.47× | 7.35 | 3.15× |

`source_realtime_factor` is nominal source duration (source frame count ÷ reported source FPS) divided by processing time. A factor of 1.0 means processing took as long as the source clip. Values below 1.0 mean processing took longer than playback. Runtime metadata uses pipeline time, while the benchmark denominator also includes DTO conversion and JSON encoding. At 25 FPS and interval 3, approximately **8.33 analyzed FPS** matches the source cadence. Short-clip factors describe offline throughput over the tested window.

## Accepted changes

- FFmpeg selects sampled frames before BGR conversion and transfer when the probed packet count matches the declared frame count and the packet PTS grid is uniform. Inputs with irregular or unverifiable cadence retain M6 FFmpeg synchronization and Python sampling. That fallback can duplicate or drop frames. Reported frame indices and timestamps follow the M6 nominal sampling grid and can diverge from original VFR packet timestamps. The fast-path speedup was measured on the five constant-rate benchmark clips. Median run P50 decode wait fell from **156.16 ms to 47.80 ms**.
- CSRNet uses channels-last FP16 autocast on CUDA capability 12.0 and sums the density map in FP32. One estimate is produced for each analyzed frame. Median run P50 for the whole CSRNet stage fell from **111.21 ms to 70.51 ms**. The isolated GPU path fell from **82.15 ms to 39.94 ms**. CPU and other CUDA architectures continue to use FP32.
- Dense track confidence matching computes IoU in bounded NumPy blocks, preserving the first detection on ties. Measurement and indicator implementations retain their M6 algorithms. Their wall times are small relative to video transport and inference.
- The encoder continues using libx264 with the same settings and receives contiguous buffer views. The API returns an opt-in compact history summary and uses Pydantic's direct serializer for JSON export. The browser loads full detail on demand, avoids overlapping dashboard polling and uses a timestamp index for video lookups.

## Rejected or unavailable

| Candidate | Outcome |
| --- | --- |
| FP32 YOLO batches 2/4/8 | 26.07/28.29/27.77 ms per frame versus 26.17 ms at batch 1, with changed box values in all eight tuning frames. Kept batch 1. |
| FP16 YOLO batches 1/2/4/8 | 22.56/20.59/21.40/22.17 ms per frame. Raw detection counts changed in one or two of eight tuning frames. Kept FP32. |
| CSRNet channels-last FP32 | 81.46 ms versus 82.15 ms on the isolated GPU path. Rounded estimates changed in five of eight frames. |
| ONNX CUDA and TensorRT | ONNX Runtime reported CPU/Azure providers. TensorRT was absent. |
| FFmpeg NVENC | The encoder probe failed. Available driver API was 13.0, while the installed FFmpeg required 13.1. |
| Adaptive density scheduling | Per-frame freshness and M6 hybrid semantics remained fixed. |
| Cross-job GPU cache or additional queues | Job-owned models and FFmpeg's bounded pipes were retained. The service runs one inference job at a time to isolate Ultralytics' process-wide track IDs. |

## Memory and latency

Peak PyTorch allocated and reserved VRAM fell from **1,577/2,042 MiB to 977/1,044 MiB**. Peak summed sampled RSS increased from **2,232 to 2,467 MiB**. The first timed MOT20-01 discrete job fell from **7.25 s to 3.97 s**, with subsequent fresh-model jobs in the same process at **3.35–3.45 s** versus **7.11–7.18 s**.

| Stage | M6 P50 / P95 / P99 | M7 P50 / P95 / P99 |
| --- | --- | --- |
| Decode wait | 156.16 / 180.37 / 193.83 ms | 47.80 / 56.25 / 149.76 ms |
| YOLO detector | 38.23 / 46.72 / 154.78 ms | 37.47 / 48.99 / 133.39 ms |
| CSRNet | 111.21 / 122.53 / 125.87 ms | 70.51 / 80.44 / 84.46 ms |
| Measures | 1.60 / 2.38 / 2.91 ms | 1.49 / 2.23 / 2.44 ms |
| Indicators | 0.15 / 0.23 / 0.27 ms | 0.15 / 0.22 / 0.25 ms |
| Frame processing total | 155.91 / 172.08 / 270.68 ms | 118.59 / 137.27 / 203.44 ms |

The median DTO and serialization time was **4.55 ms → 3.27 ms**. All raw timing, stage, CPU and memory measurements are under `data/m7`. The [compact manifest](../../crowdflow_dna/benchmark/manifests/m7_performance_summary.json) records each sequence's measurements, input hashes and accuracy deltas.

## Sustained footage and frontend checks

| Hybrid workload | Revision | Analyzed frames | Wall time | Analyzed FPS | Source-video pace |
| --- | --- | ---: | ---: | ---: | ---: |
| Full MOT20-01, 17.16 s source | M6 | 143 | 54.53 s | 2.62 | 0.31× |
| Full MOT20-01, 17.16 s source | M7 | 143 | 30.35 s | 4.71 | 0.57× |
| Dense MOT20-05, 30 s source | M7 | 250 | 60.97 s | 4.10 | 0.49× |

The single sustained MOT20-01 pair was **1.80×** faster and passed the same parity gates. Its mean sampled device-wide GPU utilization was **32.6% → 35.0%** and peak total device VRAM was **2,790 → 2,200 MiB**, including other desktop processes. The observed process CPU mean, where 100% equals one fully used logical core, was **887% → 1,449%**. Its sampled RSS was **2,950 → 3,199 MiB**. GPU telemetry was sampled at 500 ms.

The sustained encoder pipe-write P50/P95/P99 was **1.53/2.48/3.21 ms → 1.27/1.96/2.77 ms**. Encoder finalization was **388 → 444 ms**. These are FFmpeg submission and drain observations and do not isolate encoder CPU service time.

The live 41-job history response dropped from **22.43 MB to 39.1 kB**. A warmed Node lookup microbenchmark performed 10,000 nearest-frame lookups against a synthetic 1,000-entry timeline in **15.50 ms → 1.85 ms**, with **0.61 ms** to build the index and identical frame selections. Browser acceptance exercised the production player and chart routes separately.

Sustained artifacts are in `data/m7/{m6-sustained,m7-sustained,m7-dense-stress,sustained-parity.json}`. To reproduce, pass `--mode hybrid --repetitions 1 --profile --gpu-telemetry` to the benchmark CLI and use the original `MOT20-01.mp4` and `MOT20-05-30s.mp4` under the local MOT20 training directory.
