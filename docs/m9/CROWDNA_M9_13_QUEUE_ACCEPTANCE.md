# CrowdDNA M9.13 Queue Intelligence

## Measurement contract

- A queue uses a camera-local region, directed entry and exit lines, and an optional directed service line. The graphical editor saves normalized shapes in immutable revisions. Venue, floor and event associations describe the configured context. Session start pins the camera source and revision. A replacement source needs a new geometry revision before queue measurement resumes.
- The backend consumes each admitted tracking observation through the existing operational analysis path. Queue length estimates count visible tracks within the configured region. Arrivals, services and departures count supported directed crossings. Rate estimates need at least 10 seconds of continuous observations and use up to the trailing 60 seconds. Queue growth remains an experimental proxy.
- An observed wait starts at the confirmed entry observation and ends at the confirmed service observation, or at the exit when a service line is absent. Ambiguous same-observation gate order, missing observations, tracking-epoch breaks and incomplete trajectories censor a wait. Pending waits are separate from observed waits. An estimated wait remains unavailable. Timing uses the session's reported source-aligned or receipt clock and is quantized to observations.
- The queue workspace shows live evidence, frozen geometry on archived footage, revision-aware temporal comparison, and authorized JSON and CSV. Historical event times are session-relative. Video navigation requires a verified media offset. The system does not sum estimates across cameras.
- Queue thresholds operate on exact-frame visible occupancy. They require fixed sampling and camera opt-in to experimental notifications. Incidents record the queue revision and tracking epoch. A camera transfer invalidates the previous owner's ability to exercise a queue rule on a new session.

## Persistence and bounds

The queue store uses the existing authenticated SQLite database. Historical access is checked against both the camera and live session. Deleting a camera preserves eligible history for the last camera owner when they also own the recording. Deleting the live artifact removes its queue measurements. Reads use the stored run revision. Four queues can be active per camera, with up to 64 revisions per queue and 16 retained run snapshots per queue. A run retains at most 600 series entries and 500 events. Two-second asynchronous checkpoints coalesce pending snapshots so database contention does not block the observation path. A terminal checkpoint closes unresolved waits as censored. If the terminal write fails, the last successful checkpoint can remain marked interrupted.

## Controlled validation

Three controlled trajectories covered repeated trips, occlusion, and interrupted observations. They produced 12 true-positive gate hits, zero false positives and zero false negatives against the specified gate sequence. Both complete waits measured 2.0 and 3.0 seconds, matching the configured observation timings with 0.0 seconds MAE. Two intentionally incomplete waits were censored. Targeted tests also covered finite gate segments, direction, boundary jitter, cadence changes, epochs, revision changes and storage limits. Reproduction and measurements are retained in `tests/test_m913_queue_measurement.py` and `data/m913/controlled-queue-validation.json`.

These controlled trajectories establish measurement behavior for known observations. Real-world queue-length and wait accuracy remain unverified. Occlusion and tracker fragmentation can reduce counts and increase censored waits. Uncalibrated geometry uses image coordinates. No physical distance or queue clearance prediction is inferred.

## Browser verification

On 26 December 2026 IST, authenticated Edge QA used genuine PETS 2009 S2L1 footage through the normal inference and recording path. It verified graphical polygon and gate editing, venue/floor/event links, the next-session geometry cutover, an experimental occupancy threshold incident, archived footage after reload, revision comparison, and authorized JSON/CSV exports. The archive retained ten series entries and no gate events in the measured interval. At the final observation it showed six visible tracks in the queue region. The recorded capture-to-observation latency measured a 62.29 ms median and 92.04 ms P95 over 27 observations. The run did not measure browser display latency.

The 35.55-second screen recording, six screenshots, and tested source hashes are in `data/m913/qa-20261226-015308/`. Desktop light and dark views and a 390 px mobile view were inspected.

The maintained-runtime backend suite passed all 1,103 tests. Ruff, the production frontend build, and all 187 Vitest tests passed. Oxlint reported the 14 existing warnings and zero errors. Independent review verified fixes for camera transfer alert ownership, authorized history after camera deletion, and SQLite contention on the frame path.
