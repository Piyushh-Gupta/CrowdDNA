# CrowdDNA M8 accuracy and reliability

M8 shares the M7 detector, tracker and scientific analysis setup. An uninterrupted live epoch at nominal cadence uses the frozen M7 measurement path. If cadence changes, the epoch switches to elapsed-time velocities and timestamp-based rolling windows, with kinematic evidence requiring consecutive track observations. The M6 window sufficiency thresholds, risk indicator definitions and counting mode stay fixed. Uncalibrated observations expose the existing image-space measurement status.

The identical-frame check feeds the same CFR source frames to the live analyzer in sequence, with legacy M7 artifacts as the reference. It evaluates detections, TrackEval HOTA and IDF1, count WAPE, eligible indicator states, exact source timestamps, calibration gating and MOT rows. A separate offline smoke check reruns the normal M7 pipeline on three representative workloads through the M8 shared implementation and compares complete artifacts. Live scheduling benchmarks retain their real frame gaps. Adaptive scoring reports shared-frame and all-observed metrics independently.

## Evidence boundaries

- Capture callbacks report decoded receipt time. VFR and network inputs do not provide original camera PTS in this implementation.
- Source gaps, reconnects and replay EOF reset tracking epochs. Time alone does not reset an uninterrupted stream. Total identities are scoped to each epoch.
- Experimental notifications require fixed sampling, explicit opt-in, freshness, continuity, complete evidence and evaluation provenance. Gaps and incomplete evidence interrupt notification persistence. Adaptive sessions suppress notifications.
- Real camera capture and controlled stream interruption are smoke tests. They provide no independent counting or behavior ground truth.
- Independent human behavioral validation remains pending. Events are experimental crowd observations.

## Reproduction

```powershell
$gpu = (Resolve-Path ..\CrowdDNA\.venv-gpu\Scripts\python.exe).Path
$mot = (Resolve-Path ../MOT20/MOT20/train).Path
& $gpu -m scripts.check_m8_identical_frames data/m7/clips/MOT20-01.mp4 --reference data/m7/m7-final/MOT20-01--hybrid--6.json --mode hybrid --mot-root $mot --output data/m8/mot20-01-identical-repro.json
python -m pytest tests/test_m8_live_monitoring.py tests/test_ingestion.py tests/test_pipeline.py tests/test_api_jobs.py -q
```

The identical-frame script also accepts PETS2009 discrete and MOT20-05 standalone-density inputs. Exported JSON and CSV carry observation timestamps and epochs. Standard MOT rows index recorded observations. An MP4 export contains those same selected frames, with relative presentation timestamps.

## Parity correction

The first identical-frame check preserved raw boxes, MOT predictions, counts, source timestamps, AP50, HOTA, IDF1 and WAPE across all three workloads. Some indicators fell below 99% agreement because the candidate applied the stricter motion-history rule even when observations were regularly spaced. The revised implementation retains frozen M7 semantics for uninterrupted nominal cadence and switches to elapsed-time safeguards after an actual observed interval change. The first and corrected results are both retained.

All three corrected identical-frame checks passed across PETS2009 discrete, MOT20-01 hybrid and MOT20-05 standalone density. AP50, HOTA, IDF1 and WAPE matched exactly. All eligible indicators agreed at 100%. The same source timestamps, MOT predictions, counts, detections and calibration status were verified. Three representative offline M7 regression comparisons independently passed their full artifact checks.

## Adaptive sampling and reliability

The final dense hybrid comparison scored both policies against MOT20-05 ground truth. Fixed analyzed 208 frames, adaptive analyzed 152, and the matched set comprised 47 source frames. AP50 on that set was unchanged. HOTA rose by 0.05 percentage points and IDF1 by 0.32 points. WAPE increased by **1.20 percentage points**, above the 1-point margin. Accumulation, combined congestion, counterflow and divergence fell below 99% state agreement. The 47 matches were verified by ordered one-based source frame IDs, identical nominal source timestamps and identical raw detections. MOT rows were checked against their corresponding frame IDs. Against 750 captured frames per run, fixed accounted for 500 planned skips, 42 overwrites and 208 analyses. Adaptive accounted for 594 planned skips, four overwrites and 152 analyses. Both had zero expirations. Fixed is the default. Adaptive sampling is experimental and cannot emit notifications.

The final Edge check exercised streaming, synchronized overlays, the rolling chart, synthetic calibration, reconnect, stop, history and JSON/CSV/MOT/MP4 exports. Experimental notifications were explicitly enabled on fixed sampling. The recording contained 287 high-occupancy observations with partial evidence, and none emitted a notification. A dedicated UI regression renders a complete-evidence notification from a controlled WebSocket message. Manual reconnect resumed observations in 297.74 ms, and stop reached terminal state in 234.09 ms. Edge reported zero console errors.

A deliberately stalled local HTTP MPEG-TS fixture recovered on its second connection in **1,147.64 ms** from timeout to the next decoded frame. Termination took **29.56 ms**. The physical DirectShow webcam produced 25 unrecorded analyzed observations. Its P95 result latency was **43.77 ms**, with stop in **36.09 ms**. These checks exercise connection and processing. The sustained MediaMTX fixture exercises RTSP over loopback TCP. Physical RTSP camera operation remains unverified. Automated checks cover blocked pipe shutdown, source enrollment, subscriber limits, corrupted uploads, unavailable evidence, offline/live contention and inference worker failure.

After adding live-only history retirement, all three identical-frame comparisons passed on the final code. The normal M7 hybrid pipeline on MOT20-01 also passed exact artifact parity. The earlier three offline checks and M6 scientific CLI results remain in the acceptance evidence.
