# CrowdDNA M8 benchmark results

Baseline is integrated M7 at `73d9544`. The measured device is an RTX 5050 Laptop GPU on Windows using the existing CUDA environment, PyTorch 2.11.0+cu128 and Ultralytics 8.1.29. M8 retains CUDA FP32 YOLOv8s at 1600 px, BoT-SORT and the M7 CSRNet precision path. The live worker skips annotated MP4 encoding, publishes a JPEG preview, and uses a one-frame buffer. M7 offline pipeline wall time and M8 decoded-frame latency cover different operations.

Capture-to-result timing starts once the complete decoded frame is received on the workstation. Browser timing runs from that receipt timestamp to painting the corresponding frame and overlays. Measurements exclude camera sensor exposure and transport before local frame receipt. Analyzed FPS counts completed frame analyses. Receipt FPS describes the source arriving at the workstation. Planned skips discard frames outside the selected interval. Overload drops overwrite an eligible pending frame, and expirations discard stale frames before inference. The published dropped-frame total includes overload drops and expirations.

## Reproduction

Use the five M7 clip preparation commands in [the frozen baseline](../m7/CROWDNA_M7_PERFORMANCE_BASELINE.md). The fixed-rate live matrix uses the PETS2009, MOT20-02 and MOT20-05 90-frame clips. Conventional sparse, moderate and dense labels refer to these particular windows. Both sustained cases use the original 429-frame MOT20-01 video. The original file replay resets analysis at EOF. The final integration fixture uses a continuous H.264 publisher and one RTSP/TCP subscription. Its publisher loops the source pictures without a subscriber reconnect or EOF.

```powershell
$gpu = (Resolve-Path ..\CrowdDNA\.venv-gpu\Scripts\python.exe).Path
$mot = (Resolve-Path ../MOT20/MOT20/train).Path
$out = 'data/m8/reproduction'
New-Item -ItemType Directory -Force $out | Out-Null
# Use the verified MediaMTX v1.22.1 Windows AMD64 executable for the RTSP fixture.
& .\scripts\run_m8_rtsp_fixture.ps1 -FixtureBinary "$out/mediamtx.exe" -Video "$mot/MOT20-01/MOT20-01.mp4" -Python $gpu -Output "$out/sustained-rtsp"
foreach ($seq in @('PETS2009','MOT20-02','MOT20-05')) {
    foreach ($mode in @('discrete_tracking','hybrid','standalone_density')) {
        & $gpu -m scripts.benchmark_m8_live "data/m7/clips/$seq.mp4" --output "$out/$seq-$mode" --mode $mode --once --capture-artifacts
    }
}
foreach ($sampling in @('fixed','adaptive')) {
    & $gpu -m scripts.benchmark_m8_live "$mot/MOT20-05/MOT20-05-30s.mp4" --output "$out/dense-$sampling" --mode hybrid --sampling $sampling --once --seconds 50 --capture-artifacts
}
& $gpu -m scripts.compare_m8_live --fixed "$out/dense-fixed/telemetry.jsonl" --adaptive "$out/dense-adaptive/telemetry.jsonl" --sequence MOT20-05 --mot-root $mot --output "$out/adaptive-parity.json"
```

The MediaMTX archive SHA-256 is 6e089bab90e6bc95ac1493665935c27c6f0c317df085785f14ed704c366b80a2. The raw per-observation logs and device-wide NVIDIA samples are under `data/m8`. Device VRAM includes other desktop allocations. Process CPU percentages count 100% as one logical core. Process RSS excludes FFmpeg child memory.

## Final sustained fixed discrete RTSP fixture

One H.264 publisher and one TCP subscriber delivered **14,368 analyzed observations over 1,802.68 seconds** in one epoch. Median decoded receipt cadence was 25.00 FPS. Analyzed throughput was **7.97 FPS**, which fell below the 8.33 FPS target. Capture-to-result P50/P95/P99 was **44.32 / 71.15 / 89.27 ms**. P95 in minutes 2 and 30 was 78.91 and 68.45 ms. Freshness at publication was 100.00%, with a maximum observation gap of 0.700 s.

The one-frame queue reported 30,043 planned skips, 655 overload drops and 0 expirations. The final published counters accounted for 45,065 captured frames, including 14,367 published analyses. One additional in-flight result finished while stopping and was included in telemetry only. Source ordinals and receipt-derived session times increased strictly. Stop reached the terminal state and the decoder, publisher, relay and GPU sampler exited. The publisher repeats the short clip within one continuous transport session. Field cameras and prolonged changes in scene density remain outside this measurement.

| Resource | Observation |
| --- | ---: |
| Peak process RSS | 1,575.98 MiB |
| Median RSS in minutes 2 and 30 | 1,547.56 / 1,549.16 MiB |
| Change in median steady-minute RSS | +1.59 MiB |
| Peak PyTorch allocated VRAM | 74.92 MiB |
| Peak device-wide VRAM | 1,976 MiB |
| Mean sampled device GPU utilization | 18.08% |
| Mean process CPU, initialization included | 46.52% |

## Historical sustained fixed discrete replay

The MOT20-01 loop delivered **14,904 analyzed observations over 1,800.83 s** from the first to last observation. Capture-to-result latency was **46.09 / 63.82 / 72.53 ms** at P50/P95/P99. Median decoded receipt cadence was **24.99 FPS**. The mean analyzed rate was **8.28 FPS** across the observation span, slightly below the 8.33 target. The run included 105 replay epochs, six overwritten eligible frames, zero expired queued frames and a queue capacity of one.

| Resource | Observation |
| --- | ---: |
| Peak process RSS | 1,558.25 MiB |
| Change in median steady-minute RSS | +3.31 MiB |
| Peak sampled PyTorch allocated VRAM | 74.92 MiB |
| Peak device-wide VRAM | 2,128 MiB |
| Mean device-wide GPU utilization | 19.19% |
| Mean process CPU during the sampled 772-second window | 47.09% |

The sustained run ran headless through the production live worker. It started before the final input-control, notification and consecutive-track validation refinements. The final sustained integration run exercises the updated long-session state management.

## Fixed-rate workload matrix

Each row is one 90-source-frame replay at interval 3. Analyzed FPS is measured from first to last observation. These short runs include model warm-up effects. The accelerated dense modes were below the 8.33 analyzed FPS target. PETS2009 has a 7 FPS source and a 2.33 FPS interval-3 analysis cadence.

| Clip | Mode | Analyzed frames | Analyzed FPS | P50 / P95 / P99 result latency (ms) | Overload drops |
| --- | --- | ---: | ---: | ---: | ---: |
| PETS2009 | Discrete | 30 | 2.33 | 39.42 / 121.49 / 458.46 | 0 |
| PETS2009 | Hybrid | 30 | 2.33 | 99.91 / 344.61 / 724.34 | 0 |
| PETS2009 | Density | 30 | 2.33 | 96.22 / 192.44 / 498.74 | 0 |
| MOT20-02 | Discrete | 26 | 7.18 | 38.66 / 49.10 / 467.13 | 4 |
| MOT20-02 | Hybrid | 26 | 7.18 | 131.20 / 141.64 / 512.12 | 4 |
| MOT20-02 | Density | 25 | 6.90 | 187.70 / 217.33 / 674.79 | 5 |
| MOT20-05 | Discrete | 27 | 7.47 | 56.03 / 115.01 / 453.82 | 3 |
| MOT20-05 | Hybrid | 22 | 6.03 | 178.00 / 248.47 / 721.07 | 8 |
| MOT20-05 | Density | 22 | 6.03 | 196.00 / 247.06 / 701.52 | 8 |

These timings describe the implementation before the final nominal-cadence parity correction. Closure retested the three identical-frame workloads, the dense hybrid sampling comparison, and the browser. Raw timings from both revisions are retained separately.

## Closure dense hybrid and display timing

On the 30-second MOT20-05 replay, fixed interval 3 delivered **6.93 analyzed FPS**, P95 result latency **273.56 ms** and 42 overload drops. Adaptive intervals 3–5 delivered **5.07 analyzed FPS**, P95 **180.23 ms** and four overload drops. Those drop counts exclude planned sampling skips. Adaptive sampling traded observations for lower latency and failed the accuracy gates described in the reliability report.

The initial headless Edge acceptance measured workstation receipt-to-canvas latency at **124.79 / 333.22 / 477.63 ms** P50/P95/P99 on 12 paints of the dense discrete replay. The sample covers browser transport, decode and paint on this workstation. It is too small for a sustained display-latency guarantee.

Final Edge acceptance measured **149.91 / 196.49 / 206.13 ms** P50/P95/P99 across **300 distinct paints** over 38.18 seconds on the same dense discrete fixture. It included replay transitions and matched frame/overlay paints. The continuous transport benchmark was headless.

The [machine-readable manifest](../../crowdflow_dna/benchmark/manifests/m8_live_acceptance.json) retains original and closure observations separately.
