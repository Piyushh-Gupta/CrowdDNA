# CrowdDNA M9.7 final acceptance

## Production freeze

M9.7 closes the experiment series with the frozen production configuration. The API still uses YOLOv8s at 1600 px in CUDA FP32 on the verified workstation, BoT-SORT with .88 association and its existing confirmation pass, fixed stride three by default, and one admitted live inference session per process. Live and offline admission remain mutually exclusive. Density precision, experimental notification opt-in, calibration and gap handling retain their existing safeguards.

Verified develop `6dc8e93250352326680ebfef44f4cd353cbd02f9` is the merge of PR #125. Both CI Smoke jobs, dependency scan, license check and security audit passed on develop. The tracked `crowdflow_dna/` and `frontend/` trees have the exact same Git object IDs as the M9.7A starting revision `1b7fc75`. The release launcher and workflows had no differences. M9.7 adds research entry points and tests. Tracker/detector instrumentation and the two-camera scheduler are invoked explicitly within those research processes. The production launch path has no import or registration of any M9.7 experiment module. [PR #125](https://github.com/Piyushh-Gupta/CrowdDNA/pull/125) · [Develop CI](https://github.com/Piyushh-Gupta/CrowdDNA/actions/runs/48966084231)

## Experiment decisions

| Phase | Evidence | Disposition |
| --- | --- | --- |
| A · Frozen perception | Five historical clips reproduced across 15 runs. Frozen discrete WAPE ranged from 11.32% to 41.02% and HOTA from .4520 to .5663. PETS signpost recall was 25% and F1 was 40%. Both MOT20 gates pooled to 44.4% recall and 53.3% F1. | Verified baseline reproduction. Crossing acceptance failed. [Baseline and protocol](CROWDNA_M9_7_PERCEPTION_BASELINE_AUDIT.md) |
| B · Tracker | BoT-SORT .92 led development and improved locked night WAPE from 32.45% to 29.99%. It increased fragmentation and switches, and its association gains fell short of the locked improvement gate. TwoStageByteTracker exceeded association loss margins. | Retain .88. [Tracker results](CROWDNA_M9_7_TRACKER_OPTIMIZATION.md) |
| C · Detector and sampling | Alternate fixed grids changed coverage and crossing confirmation. Dense tiling reduced locked raw/discrete WAPE from 16.84%/32.45% to 6.76%/26.06%, while AP50, HOTA and IDF1 missed their margins. Tiling plus .92 reduced discrete WAPE further to 22.61%, and association worsened. Resolution and alternative checkpoint arms missed development guards. | Keep YOLOv8s, existing resolution and fixed stride. [Detector results](CROWDNA_M9_7_DETECTOR_OPTIMIZATION.md) |
| D · Trajectory | Lower confirmation and motion-aware association missed development guardrails. Bounded reconnection passed development guards but made zero locked reconnections. The PETS offline wall median rose 12.6%, beyond the 10% limit. | No trajectory candidate promoted. Keep the independent holdout reserved. [Trajectory results](CROWDNA_M9_7_TRAJECTORY_RELIABILITY.md) |
| E · Adaptive and concurrent capture | Adaptive dropped IDF1 by .0203 and missed two indicator margins on a five-frame matched intersection. The two-stream assay reached 4.34 FPS per stream against 8.33; the station missed matched accuracy and scientific margins. Loopback browser P95 passed, and dense reconnect failed on repeat. | Adaptive remains experimental and its notifications stay disabled. Keep one production stream. [Concurrency results](CROWDNA_M9_7_MULTICAMERA_FEASIBILITY.md) |

## Fresh perception parity

The M7 runner replayed five historical clips (MOT20-01/02/03/05 and PETS2009), three repetitions each in discrete, hybrid and standalone density modes, on the frozen CUDA stack. It compared 45 runs against the archived M7 output using the approved perception and scientific guardrails. All 45 had equal detections, tracked rows, calibration output and annotated video hashes. AP50, WAPE, HOTA, IDF1 and final integer counts had zero delta. All eligible indicator states agreed.

**39/45 passed the complete parity check.** All six misses were raw CSRNet integrals on MOT20-03, in the hybrid and standalone density modes. The maximum rounded difference was 0.26 head against the inherited 0.10-head tolerance. The expected checkpoint SHA-256 and CUDA FP16 autocast with FP32 accumulation were verified. [M7 integral tolerance](../m7/CROWDNA_M7_ACCURACY_PARITY_REPORT.md)

An isolated copy of the original M7 package at `73d9544` reproduced the final integrals exactly across all 30 frames in each affected mode on the current workstation. Both fresh packages returned 35.19 at source frame 73 where the archived output was 35.45. This reproduces the discrepancy with M7 code and leaves historical numeric parity failed. The exact source of the original-versus-current stack difference was not isolated. No tolerance was changed.

Re-scoring fresh discrete tracks against the existing manual brackets reproduced the frozen results. PETS had 1 TP, 0 FP and 3 FN (F1 .40). The station gate had 2 TP, 0 FP and 1 FN (F1 .80). The night gate had 2 TP, 2 FP and 4 FN (F1 .40). These are the historical annotation windows and remain below the final crossing acceptance criteria.

## Fresh single-stream stability

On 12 December 2026, 16:37–17:07 IST, the normal worker ran the MOT20-01 fixed-stride discrete fixture on an RTX 5050 Laptop GPU. One H.264 publisher repeated the source within one RTSP/TCP subscription, with no EOF or reset in 1,800.16 streaming seconds. The analyzed receipt span was 1,800.32 seconds, with one tracking epoch, strictly increasing ordinals and receipt times, and 100% fresh publication. The longest observation gap was 0.966 s. Stop reached the terminal state and the relay, publisher, decoder and samplers exited.

| Measure | M8 continuous fixture | M9.7F continuous fixture | Result |
| --- | ---: | ---: | --- |
| Analyzed FPS | 7.97 | 8.11 | Misses 8.33 at 25 FPS and stride three |
| Worker P50 / P95 / P99 | 44.32 / 71.15 / 89.27 ms | 39.67 / 47.32 / 58.67 ms | Decoded-frame receipt until worker result. Browser paint is measured separately. |
| Peak process RSS | 1,575.98 MiB | 1,587.24 MiB | Median RSS was 1,556.05 MiB in minute 2 and 1,468.71 MiB in minute 30 |
| Peak PyTorch allocated VRAM | 74.92 MiB | 74.92 MiB | Process WDDM dedicated usage peaked at 473.52 MiB. Device-wide use peaked at 872 of 8,151 MiB. |

The one-frame handoff accounted for all 45,010 decoded frames: 30,006 planned skips, 394 overwrites, zero expirations and 14,610 published observations. Source coverage was 32.46%, and coverage among selected frames was 97.37%. Worker P95 was 47.08 ms in minute 2 and 47.10 ms in minute 30. Available host RAM stayed above 7,914 MiB, and mean process CPU use was 42.31%. The first fixture launch was rejected because loopback subnet enrollment was missing. Setting the existing allowlist for the isolated fixture resolved admission with no product change. [M8 reference and scope](../m8/CROWDNA_M8_BENCHMARK_RESULTS.md)

## Offline latency and resource profiles

The frozen production profile used one fresh CUDA process and one warm-up per clip, followed by three measured runs. All rows replayed the archived detector boxes exactly. Relative to the M9.7D frozen profiles, each tested workload stayed within the 10% wall time and frame P95 margins and the 15% paired allocation/reservation margins. PyTorch peaks matched per clip, and sustained process-dedicated VRAM remained below 80% of the device. The short profiles support those clips and this host.

| Fixed discrete workload | M9.7D wall / frame P95 | M9.7F wall / frame P95 | Peak PyTorch allocated / reserved |
| --- | ---: | ---: | ---: |
| MOT20-03 | 5.375 s / 133.40 ms | 3.315 s / 75.17 ms | 345 / 418 MiB |
| MOT20-05 | 5.130 s / 87.87 ms | 4.601 s / 93.74 ms | 390 / 494 MiB |
| PETS2009 | 3.293 s / 104.95 ms | 1.964 s / 51.33 ms | 389 / 494 MiB |

## Browser acceptance and regressions

Edge 158 ran the built frontend with an isolated authenticated production API, the workstation's default report classifier and the enrolled MOT20 replay. Four fresh uploads completed and the preview showed provisional results. Uploaded footage rendered concentration and dwell layers, Analytics opened the findings, and the generated PDF remained in Reports after reload. A second operator was denied the first operator's uploaded job and saved report. The live workspace enforced a second-start response of 409, rendered both heatmaps with authoritative geometry, created a capacity alert, and saved a bookmark with frame evidence.

An isolated reopen of the recorded session played the archived video and rendered both heatmaps. JSON retained 147 strictly ordered observations; CSV, PDF, MOT and MP4 exports returned data. Geometry and evidence survived the restart and the second operator was denied session, report, export and telemetry access. A targeted live replay check verified that Pause preview stopped canvas paints while analyzed observations continued. Resume preview restarted paints, and Stop released the session. The first browser harness used a selector for pausing network-source inference. The follow-up used the replay controls exposed by the existing workspace.

| Browser gate | Fresh result | Outcome |
| --- | ---: | --- |
| Cached navigation P95 <200 ms | 16.60 ms, 21 transitions | Passed |
| Overlay switching P95 <100 ms | 34.20 ms, 12 tracking toggles | Passed |
| Metadata P95 <200 ms | 3.10 ms, 20 authenticated responses | Passed |
| Warm first visible upload result ≤2 s | 1.162 s, 1.178 s, 0.626 s | Passed. Cold first result took 5.871 s. |
| Fixed replay receipt-to-paint P95 <500 ms | 182.13 ms P95 and 192.92 ms P99, 120 distinct paints | Passed |
| Representative PDF <3 s | 0.757 s first, 0.730 and 0.839 s on subsequent exports | Passed |

Full backend pytest passed 976 tests, including security, admission, operational ownership and isolation regressions. Frontend Vitest passed 99 tests. Ruff, frontend lint and the production build passed. The test runner loaded the optional deployment artifact for existing checkpoint tests. Browser timings use the default production classifier. Test evidence, raw parity and profiles, and screenshots stay local under `data/m97f/`.

To reproduce, use the GPU interpreter and API overlay from `start.ps1`. Run `scripts/benchmark_m7.py --profile --repetitions 3` on the five M7 clips, then `scripts.compare_m7` against the archived M7 matrix and `scripts.audit_m97_perception` with the existing historical brackets. Use `scripts.profile_m97b_tracker --trajectory-arm frozen` for the three discrete profiles. For the soak, use the M8 loopback RTSP/TCP publisher and `scripts.benchmark_m8_live --seconds 1800 --sampling fixed --interval 3`. Browser evidence records the tested Git SHA and built frontend SHA-256.

## Remaining acceptance boundaries

The independent sparse and dense recordings remain reserved and unscored. No M9.7F benchmark opens either recording or uses it for tuning. The M9.7A protocol still requires two independent reviewers, a custodian-scored frozen baseline, at least 30 reviewed crossing events at two sites, evidence-supported dwell intervals and consensus annotations. The crossing gates are precision ≥90%, recall ≥80%, F1 ≥85%, and observed dwell MAE ≤0.50 s. Historical clips and synthetic continuity tests do not establish independent field accuracy.

Loopback RTSP measures workstation decoded-frame receipt through result publication or canvas paint. Physical cameras, transport clocks, VFR without a certified grid, performance across varying real-world scenes and two-camera operation remain outside the release claim. Missing observations still break continuity. Operational counts are source-scoped.
