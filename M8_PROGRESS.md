# M8 progress

## Implementation checkpoint

- Branched from verified integrated M7 commit `73d9544`.
- Live inference shares the M7 frame analyzer. The offline file pipeline keeps its existing sampling and output contract.
- Capture will use a supervised FFmpeg child, bounded latest-frame handoff and separate inference worker. Replay and camera configuration are resolved through local source identifiers.

- The shared live/offline analyzer, supervised capture, admission gate, adaptive policy, live routes, overlay canvas, scientific evidence and bounded recording are implemented.
- Replay, HTTP MPEG-TS and integrated DirectShow camera capture produced decoded frames. HTTP and camera child shutdown completed in under 7 ms on the capture probe. RTSP was pending at this checkpoint.
- First full backend run passed 898 tests with nine optional checkpoint skips. Frontend build/tests/lint passed. M6 scientific CLI completed against copied output paths.
- The isolated fixed MOT20-01 sustained run is collecting 30 minutes of decoded-receipt telemetry. Native cadence held near 25 FPS, with a one-frame bounded queue. Final matrix and browser acceptance will use the final code after this run.

## Initial closure

- Completed 30 minutes of fixed discrete replay. 14,904 observations, 63.82 ms P95, 8.28 analyzed FPS, six overload drops, and +3.31 MiB steady-minute RSS change.
- Three initial identical-frame indicator checks exposed an overbroad kinematic gate. Corrected the live path to retain M7 semantics at uninterrupted nominal cadence and reran all three checks. All passed with 100% indicator state agreement. Three offline artifact checks passed.
- Adaptive dense hybrid failed WAPE and indicator acceptance. It is opt-in and labeled experimental. Initial browser acceptance measured 333.22 ms P95 display latency on 12 paints. Physical webcam and simulated HTTP recovery passed. RTSP was pending at this checkpoint.
- Final reruns passed 901 backend tests with nine optional skips and 78 frontend tests. Ruff, frontend build/lint and the M6 scientific CLI passed. Reports and the manifest are complete, and the application is running locally.

## Final integration audit

- Removed the five-minute timer and bounded live tracking and count history. The final 1,802.68-second RTSP/TCP run held one epoch, ended cleanly and measured 7.97 FPS and 71.15 ms P95 result latency.
- Rechecked the 47 shared adaptive frames and accounted for planned skips separately from overload. Adaptive remains experimental and notification-ineligible. Fixed-sampling notifications require explicit opt-in and complete evidence.
- Verified 300 distinct Edge paints and three dedicated Live UI regressions. Rechecked all three identical-frame comparisons and normal offline MOT20-01 hybrid parity.
- Final local checks passed with 103 targeted backend passes, 903 full backend passes, 9 optional skips and 81 frontend passes. Raw integration evidence is under data/m8/integration.
- CI exposed a FastAPI shutdown registration incompatibility. The application lifespan now owns live cleanup and preserves caller-managed lifespan state. The follow-up passed 904 backend tests with nine optional skips, plus 86 targeted API checks on the CI FastAPI stack. The offline cleanup regression now waits for the completion status and the temporary-file removal it asserts.
