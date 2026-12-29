# CrowdDNA M9.14 Historical Investigation

The History workspace combines authorized upload and live-session inventories with event search. It reuses the existing archive, incident, operational geometry, queue and predictive stores. Live inventory queries join recorded context with camera-session history. An explicit historical event binding supplies the venue, floor and event filters. Current camera assignments do not supply missing historical context.

## Evidence and playback

- Observation windows retain source timestamps, source ordinals, tracking epochs, gaps and available geometry revisions. Video seeks use verified archive media timestamps. A playable recording can lack a verified observation mapping. In that case the workspace shows source time and withholds synchronized seeking and overlays.
- Historical shapes resolve from the stored revision named by the evidence. Queue drill-down uses the definition captured for that camera session. Missing, expired, corrupt and unavailable media have distinct states. Unsupported quantities and unresolved revisions remain unavailable. The workspace never substitutes a current calibration or configuration.
- Opening an event uses the verified media offset for the matching archive event. Operator-entered times, legacy browser events, and deduplicated alert times without a proven session association stay unsynchronized.
- Incident and queue evidence remain distinct from experimental historical anomalies. The completed-upload predictive endpoint resolves job artifacts through the authorized job manager. Cross-session comparison requires a compatible recorded measurement basis and displays the retained coverage and units.
- Operators can save notes or bookmark source time. Exact-observation bookmarks carry a verified media position when the archive supports it. Manually entered source times stay operator references. Edits use version checks, and deleting an artifact removes its annotations. The CSV, JSON and PDF bundles describe a bounded evidence window with the matching annotations and provenance.

## Browser evidence

On 26 December 2026 IST, authenticated Edge QA used a retained PETS upload and a real M9.13 recording. It verified the scoped inventory, playback, incident drill-down, authorized queue linkage, a note and bookmark after reload, same-camera comparison, incompatible measurement disclosure, and JSON, CSV and PDF exports. The upload mapped all 105 retained observations. The recording mapped all 27. The browser sought source time 1.438678 seconds to the verified media position at 1.286 seconds. The completed upload produced three experimental forecast points through its existing predictive endpoint.

The PDF request and download took 266.1 ms for the 27-observation bundle in this run. It was one browser measurement. Desktop light and dark views and a 390 px mobile view were inspected. Screenshots, the 6.9-second automated workflow recording and tested source hashes are retained in `data/m914/qa-20261226-165422/`.

After independent review, a focused browser check opened the real queue threshold from the Events inventory and moved playback from 2.0 seconds to its verified first frame. The event had source time 0.152964 seconds and media offset 0 seconds. Evidence is in `data/m914/qa-20261226-170005/`.

The maintained-runtime suite passed 1,111 backend tests. Ruff, the production frontend build and 189 Vitest tests passed. Oxlint reported 14 existing warnings and zero errors. Focused regressions cover ownership, annotation versions, export provenance, legacy archive filtering, historical placement, and exact event seeking.
