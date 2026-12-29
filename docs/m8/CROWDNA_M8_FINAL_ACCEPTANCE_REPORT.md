# CrowdDNA M8 final acceptance

M8 provides local single-stream monitoring through supervised capture, the shared M7 inference path, M6 measurements, synchronized overlays and optional bounded recording. Fixed sampling is the default. Experimental notifications require a fixed-sampling opt-in and fresh, continuous, complete evidence.

| Final verification | Outcome |
| --- | --- |
| Ruff | Passed |
| Backend suite | 904 passed, 9 optional checkpoint skips |
| Targeted backend suite | 104 passed on the local stack, 86 API checks passed on the CI FastAPI stack |
| Frontend suite | 81 passed, including three dedicated Live regressions |
| Frontend build and lint | Passed |
| M7 identical-frame parity | Three of three passed with 100% eligible indicator agreement |
| M7 normal offline regression | Prior three comparisons passed. Final MOT20-01 hybrid spot check also passed |
| M6 scientific CLI | Earlier M8 run passed with isolated local outputs |

The final MOT20-01 RTSP/TCP fixture ran **1,802.68 seconds in one epoch** with one decoder subscription and a one-frame queue. Five-minute forced resets were removed. The worker retains recoverable tracker state and cumulative identity counts while retiring obsolete history. Result P50/P95/P99 was **44.32 / 71.15 / 89.27 ms**, throughput was **7.97 FPS**, and steady RSS changed **+1.59 MiB**. Throughput fell below the 8.33 FPS target. The RTSP children exited at shutdown.

Edge painted **300 distinct observations** with receipt-to-display P50/P95/P99 of **149.91 / 196.49 / 206.13 ms**. Stream controls, archive exports, calibration and suppression of partial-evidence alerts passed. Native-cadence replay, simulated HTTP recovery and the physical Windows webcam had passed earlier source checks.

Adaptive dense hybrid failed count and indicator parity. The aligned 47-frame set showed **+1.20 percentage points WAPE** and four indicators below 99% agreement. Adaptive remains experimental and its notifications are disabled.

The sustained RTSP publisher repeats recorded footage. Physical RTSP cameras, dense and adaptive real-time readiness, original network or uncertified VFR timestamps, and independent human behavioral validation remain open. Measurements start at workstation decoded-frame receipt.

The final local application is healthy at http://127.0.0.1:8000.

[Architecture](CROWDNA_M8_ARCHITECTURE.md) · [Benchmark results](CROWDNA_M8_BENCHMARK_RESULTS.md) · [Accuracy and reliability](CROWDNA_M8_ACCURACY_AND_RELIABILITY_REPORT.md) · [Acceptance manifest](../../crowdflow_dna/benchmark/manifests/m8_live_acceptance.json)
