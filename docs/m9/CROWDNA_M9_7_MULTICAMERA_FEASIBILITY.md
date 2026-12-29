# M9.7E adaptive sampling and two-camera feasibility

## Registered benchmark

The adaptive comparison repeats the M8 MOT20-05 hybrid one-shot with the same frozen model and fixed starting interval of three. Use the existing M8 scorer on exact source ordinal, nominal PTS and raw-box equality. Report both the matched set and each policy's observed set, including planned skips, pre-analysis expiry and overload overwrite counts. The locked WAPE, HOTA, IDF1, AP50 and 99% eligible indicator margins remain unchanged. A tiny common set provides diagnostic evidence only. The M7 parity workload had 30 analyzed observations, which this audit uses as a minimum shared-set size for a pass.

The concurrency assay pairs the 25 FPS MOT20-05 hybrid and MOT20-01 discrete development/validation fixtures. Both use fixed stride three, the frozen CUDA detector, original BoT-SORT settings, and separate live sessions, trackers and clocks. The assay compares the first epoch with each single-source replay. Two unchanged decoders read 290-second remuxes of repeated footage. The initial 380-second input exceeded the existing 300-second replay ingest limit, so the concurrent measurement was set to 270 seconds. The browser experiment uses separate RTSP/TCP publishers and exercises the full authenticated geometry and recording path. Each session exposes its own counts. The assay does not use or expose the independent held-out reservation.

The laboratory admission permits two live workers and excludes offline admission while either slot is held. It checks for CUDA, 2 GiB free device and host memory per requested slot, and host use below 80%. FIFO scheduling serializes model calls with two total tickets, preserving independent model instances and each capture's one-frame handoff. The standalone runner installs these patches within its process. The product gates include per-stream 8.33 analyzed FPS at 25 FPS/stride three, warm first-result ≤2 s, browser receipt-to-display P95 <500 ms, resource proximity to the frozen baseline, 30-minute continuity and the locked accuracy and scientific parity criteria. [M8 acceptance](../m8/CROWDNA_M8_FINAL_ACCEPTANCE_REPORT.md) · [M9.7A gates](CROWDNA_M9_7_PERCEPTION_BASELINE_AUDIT.md)

## Adaptive replay

Fresh runs on 12 December 2026 IST used Git base `5a54273`, the existing CUDA environment and the M8 one-shot hybrid case. Both captured the 750-frame source. The ledger separates a sampling-policy decision from a selected frame overwritten before inference.

| Policy | Planned skips | Overwrites | Expired | Analyzed | Source / eligible coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 500 | 213 | 0 | 37 | 4.93% / 14.80% |
| Adaptive | 574 | 142 | 0 | 34 | 4.53% / 19.32% |

The five exact shared frames represent 0.67% of the source. Adaptive IDF1 fell by .0203, beyond .01. WAPE changed from 44.76% to 44.65%, HOTA from .3371 to .3364, and AP50 stayed .5498. Counterflow agreed on 3/4 eligible observations and occupancy on 2/5, both below 99%. The other four eligible indicator types agreed on this small set. On the respective observed sets, fixed→adaptive WAPE was 48.31%→47.85%, HOTA .2543→.2530, IDF1 .3147→.3010 and AP50 .5597→.5575. These sets have different frames and are descriptive. The original M8 47-frame cohort independently failed WAPE and four indicators. Fixed remains the production default, and adaptive notifications remain disabled. [M8 accuracy evidence](../m8/CROWDNA_M8_ACCURACY_AND_RELIABILITY_REPORT.md)

## Concurrent replay results

Runtime metadata confirmed frozen YOLOv8s at 1600 FP32 on CUDA, BoT-SORT, CSRNet FP16 autocast with FP32 summation for hybrid, and zero reported fallback. The 270.13-second overlap excludes model startup. The steady columns exclude the first five seconds of overlap. Latencies start at decoded-frame receipt. Processing and browser values come from separate experiments.

| Stream | Analyzed FPS | Worker P95 / P99 (ms) | FIFO wait P95 / P99 (ms) | Decoded / planned skips / overwrites / analyzed | Source / eligible coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOT20-05 hybrid | 4.34 | 352 / 1,110 | 58 / 225 | 6,830 / 4,553 / 1,120 / 1,156 | 16.93% / 50.77% |
| MOT20-01 discrete | 4.34 | 353 / 1,134 | 194 / 804 | 6,844 / 4,562 / 1,124 / 1,157 | 16.91% / 50.70% |

Each ledger also has one pending frame and zero expiry or unexplained frames. Completed observations were nearly equal even though the discrete worker spent longer waiting behind hybrid inference. Peak sampled process RSS was 2,019 MiB and descendant RSS 397 MiB. Average process RSS increased 5.54 MiB between the 10–70 and 210–270 second windows. Torch sampled maxima were 384 MiB allocated and 728 MiB reserved. Windows per-process dedicated VRAM peaked at 850 MiB, while GPU-wide use peaked at 1,217 / 8,151 MiB. Available host RAM stayed above 7,215 MiB. Both FFmpeg readers exited and all live admission slots were released. One hybrid tracking reset followed a measured observation gap despite a single decoder subscription. The station stayed in one tracking epoch. Those resource observations cover 4½ minutes, and the paired allocator and 30-minute gates remain uncertified. First observations arrived 5.11 s (hybrid) and 3.48 s (discrete) after process timing began, including cold model startup. Warm first-result was unmeasured on this configuration.

The original single-stream replay and the remux had identical decoded BGR frame hashes and nominal media PTS across the first 750 and 429 frames, respectively. This independently verifies fixture identity when the runtime exposes only receipt time. Raw boxes were identical at every paired ordinal. Science still used the actual runtime observation clocks. The table describes the common first-epoch cohort, with neither reset identity stitching nor interpolation.

| Paired cohort | Shared frames | AP50 | WAPE | HOTA | IDF1 | Indicator agreement |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MOT20-05 hybrid | 1/750 | .5844 → .5844 | 27.10% → 27.10% | .5962 → .5962 | .6930 → .6930 | One eligible occupancy observation agreed |
| MOT20-01 discrete | 15/429 | .6125 → .6125 | 29.14% → 52.14% | .4428 → .2677 | .5468 → .3145 | Five eligible types below 99% |

The first-epoch dense sample ended at the early tracking reset. Its equal numbers provide a frame-identity check. The station regression occurred with the same raw boxes on shared frames. Missed observations and changed tracker history are consistent with that counted and tracked degradation. Both cohorts fell below the registered 30-observation floor. These experiments do not establish crossing/dwell accuracy or long-run scientific equivalence.

## Browser and production decision

Real Edge used the existing camera workspace with authenticated streams and separate RTSP/TCP inputs on loopback. Both streams ran concurrently while each workspace was viewed in turn. The original run captured 100 distinct painted observations per stream. Station display P95/P99 was 364/390 ms and dense was 376/404 ms. UI controls verified independent pause/resume, reconnect and stop. The third start returned 409. Source clocks continued independently and the stream resuming or reconnecting began a new tracking epoch. Both concentration and dwell layers rendered on each live feed. Six operational capacity alerts belonged to the station geometry, and the high-capacity dense zone raised zero. Separate-account checks denied session, telemetry, report and export access. A second live attempt reproduced the display P95 pass but missed the dense reconnect deadline. Four RTSP reader subscriptions produced no decoded result after reconnect. The fixture does not establish physical RTSP camera reliability.

A fresh isolated API process reopened both completed recordings from that original run. Edge played both archived videos and rendered concentration and dwell layers on each. The station and dense exports contained 266 and 361 observations respectively, with strictly increasing per-session timestamps and zero recorder drops. PDF, CSV, JSON and MOT exports succeeded for both recordings as the owner. The owner generated PDFs through Reports and a second operator could access neither generated file.

**Decision:** Retain production single-stream admission. The per-stream throughput, station association/count/indicator margins and scientific coverage are insufficient. Two-camera acceptance also lacks a repeatable reconnect pass, 30-minute continuity and full paired resource evidence. Preserve fixed sampling and frozen models. No product layout or API paths changed. No counts were combined across sources.

Full backend pytest passed 976 tests, including eight focused laboratory tests. Frontend Vitest passed 99 tests. Ruff and the frontend build passed, and frontend lint completed with existing warnings.

## Reproduction

Run `scripts.benchmark_m8_live` once on each original file at interval three, with `--capture-artifacts` and the listed counting mode. Add `--sampling adaptive` for the MOT20-05 comparison. Score original replays with `scripts.score_m97e_live`. For the concurrent run, open 290-second stream-copy remuxes with `scripts.benchmark_m97e_pair --seconds 270`, then score each first-epoch result with `--verify-media ORIGINAL REMUX`. Report source and eligible coverage alongside paired scores. Raw resources, row-level audits, browser samples and screenshots remain local under `data/m97e/`.
