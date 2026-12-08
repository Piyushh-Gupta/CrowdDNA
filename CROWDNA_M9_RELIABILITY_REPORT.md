# CrowdDNA M9 reliability report

## Sustained RTSP

The fixed-sampling MOT20-01 RTSP/TCP fixture analyzed 14,342 observations over **1802.97 s** in one epoch and one subscriber connection. The publisher repeated the same H.264 footage used in M8. Source ordinals and receipt-derived timestamps increased strictly. The worker ended in the stopped state and its local fixture processes exited.

| Measure | M9 | M8 |
| --- | ---: | ---: |
| Local receipt-to-result P95 | 75.85 ms | 71.15 ms |
| Mean analyzed throughput | 7.95 FPS | 7.97 FPS |
| Steady process RSS change | -660.89 MiB | +1.59 MiB |

The P50/P95/P99 result times were 46.86 / 75.85 / 99.28 ms. P95 changed +6.61% and throughput changed -0.20% against the saved M8 run. The one-frame queue reported 30,049 planned skips, 683 overload drops and 0 expirations. MediaMTX independently reported 42 discarded frames upstream of local receipt. Freshness at publication was 100.00%. Timing starts at decoded workstation receipt and excludes pre-decode network transport. This exercise uses loopback RTSP and a recorded publisher. Physical camera and network variability remain open.

Peak process RSS was 1576.55 MiB and the peak PyTorch allocation was 74.92 MiB. RSS measures the resident working set and responds to OS memory management. Mean process CPU was 51.28% with 100% representing one logical core.

## Security overhead

The same FastAPI environment, job shape and 120-row timeline were used for M8 and M9 on three local ASGI operations, with 60 timed requests per operation and version. Timing includes request authorization and response preparation. The M9 client used an authenticated operator cookie. M8 provides the unauthenticated baseline.

| Operation | M8 P95 (ms) | M9 P95 (ms) | Added P95 (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| job history | 1.69 | 4.00 | +2.30 | +136.1% |
| job details | 1.40 | 2.53 | +1.13 | +80.7% |
| job json export | 1.92 | 2.85 | +0.93 | +48.6% |

These operations have low-millisecond baselines, so small absolute increases produce large percentage changes. The added time comes primarily from session and durable ownership checks and protected response handling. Session and detail ownership now share one database query, and schema creation runs once per store. This test isolates API handling from camera transport and GPU inference.

The single representative offline MOT20-01 hybrid workflow took 7.63 s versus the saved M8 run's 9.15 s (-16.55%). One run per version supports a spot comparison. The parity check compared complete scientific outputs.

## Recovery, browser and limits

Synthetic local tests covered interrupted jobs reported as failed, cancellation of a blocked child, quota refusal, duplicate submissions, role restrictions and verified database and media restoration into new destinations. The pinned HTTP MPEG-TS fixture delivered 8 decoder observations and cleaned up in 5.17 ms. The SDK integration exercised authenticated loopback HTTP. Signed-in Edge verified live capture, calibration, archive charts and downloads, cross-user denial, sign-out, viewer controls and an offline upload with retained source video. It captured 300 paints at 120.64 / 168.04 / 177.22 ms P50/P95/P99.

The in-process idempotency index is bounded and reset on restart. Active native GPU calls can delay server exit, and an operator should recover a process that remains stuck beyond the documented shutdown window. Initial ownership assignment and age-based deletion decisions remain explicit administrative actions.
