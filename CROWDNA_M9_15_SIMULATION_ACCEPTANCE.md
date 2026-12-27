# CrowdDNA M9.15 Crowd Simulation

## Model and integration

- The workspace extends the repository’s PySocialForce approach in `training/simulate_data.py`. Product simulation uses the same solver with its own seed, portal and service lifecycle. The existing training scenarios, heuristic auto-labeler, graph pipeline and production perception stay separate.
- Scenario geometry consists of an assumed rectangle, entrance and exit points, explicit obstacle segments, and optional service points. A saved scenario can reference a retained venue and floorplan revision. The reference supplies context. The entered geometry and scale remain explicit simulation assumptions.
- Runs retain an immutable copy of their inputs, scenario revision, seed and any floorplan reference. A sweep varies one selected parameter while retaining other inputs and the seed. Trajectories, count and density metrics, queue estimates and exports carry synthetic provenance. They stay in the simulation inventory outside recordings, incident evidence and notifications.
- The solver integrates at 0.25 seconds and stores positions every 0.5 seconds. Density is occupancy divided by assumed layout area. Queue length counts waiting agents, and the mean wait includes only waits that reach the start of service. Slow movement is a descriptive simulation proxy. These assumptions do not establish real behavior, operational risk, or safety certification.

One managed solver process runs at a time per local database. Each child caps numerical threads and has a 45-second wall deadline. A scenario can simulate up to 80 agents and 60 seconds. Each sweep contains two to four values, and each retained result is bounded to 2 MiB. Scenario and history limits are 20 scenarios and 24 runs per owner, and 128 scenarios and 96 runs per store. Editing or deleting a scenario preserves inputs already saved with its earlier runs.

The maintained Windows launcher accepts `-SimulationSite` for an existing PySocialForce installation. It appends the supplied site after the maintained API and inference dependencies. This workspace used the existing Python 3.11 installation of PySocialForce 1.1.2 without an installation or model update.

## Controlled solver verification

- Repeated seed and configuration produced byte-identical results. A changed seed altered the trajectories. Every sampled frame satisfied population conservation.
- The eight-agent service case reached a peak of four queued agents, a mean modeled wait of 2.65625 seconds, and eight exits. The blocked case had zero exits.
- A one-agent speed sweep from 0.8 to 1.6 m/s moved the first sampled exit from 12.0 to 6.0 seconds in the open corridor. The 80-agent, 60-second case retained 121 frames and recorded 80 exits.
- Direct solver wall time was 6.393 seconds on first invocation and 0.305 seconds for the warm 80-agent case. These measurements exclude API and managed process startup. The raw parameters, output hashes and test results are in `data/m915/engine-validation.json`.

## Browser and regression verification

Authenticated Edge QA on 26–27 December 2026 IST saved a scenario with explicit geometry and a pinned floorplan revision. It verified real solver execution, 2D playback, keyboard seeking, a pedestrian trail, and JSON and CSV exports. Two seed-17 runs each retained 53 frames and produced identical result hashes. Each admitted and exited 12 simulated agents. Managed worker wall times were 6.955 and 6.560 seconds.

The final browser check exercised a new sweep against the retained layout after correcting stale queued results in the comparison view. With a shared seed and 26-second simulation window, 0.5-second service produced 12 exits and a peak queue of zero. Two-second service produced nine exits and a peak queue of three. Cancellation, deletion, reuse of the pinned layout, and light, dark and 390 px mobile views were verified. Neither completed nor cancelled synthetic runs entered the investigation or incident inventories.

The screen recordings, screenshots, runtime results and tested source hashes are under `data/m915/qa-20261226-224750/` and `data/m915/qa-20261227-140614/`. The first run captured the comparison issue before correction. The second verified its repair without repeating the completed enrollment and playback work.

The full maintained-runtime suite passed 1,122 backend tests. The production build and 192 frontend tests passed. Ruff passed, and Oxlint reported 14 existing warnings and zero errors. Independent review covered worker ownership, deadlines, cancellation, restart and child log isolation. Focused tests verify bounded SQLite retry and reconciliation, run ownership, and exact retained inputs. An existing incident test now waits for note saving to finish before attempting deletion.
