# M9.6 SCMS feature-parity matrix

Reference is the supplied 171-second `SCMS.mp4`. Timestamps identify the nearest visible workflow in the local recording. CrowdDNA's interface and implementation are original, pairing SCMS-grade workflow clarity with M5–M9 scientific safeguards, fail-closed calibration gating, and M9.5 explainability.

| SCMS recording | CrowdDNA workflow | Evidence or limitation |
| --- | --- | --- |
| 00:00 startup and consent | Light-default branded sign-in, startup check, and Monitoring responsible-use acknowledgment | Verified in Edge and Vitest (`routing.test.tsx`, `m96_visual_closure.test.tsx`) |
| 00:10–00:28 workspace and source selection | Overview quick start, upload, replay, enrolled webcams and network streams | Actual upload, replay, loopback RTSP/HTTP, physical DirectShow webcam, and HTTP stall recovery |
| 00:28–00:49 video with counts and tracking | Dense-safe thin track overlays, confidence/indicator toggles, stream freshness, active tracks, headcount, screenshots and fullscreen control | Verified on `MOT20-05` (`156` simultaneous tracks) and live replay (`23–27` tracks); native fullscreen verified in headed Edge |
| 00:49–01:05 restricted polygon | Pointer and keyboard editor with persisted capacity and restricted-zone fields | Keyboard editing, capacity revision, and restoration after login and server restart exercised in Edge |
| 01:05–01:25 line counting and events | Server counts, dwell and alerts, filterable Events (`All`, `Line Crossings (Exp.)`, `Zone Alerts`, `Bookmarks`), retained notes and frame evidence | Labeled `Experimental`; PETS/held-out scoring keeps crossing accuracy gate open |
| 01:25–01:48 analytics | Frame-linked charts across both completed video jobs and live recordings, time-window presets, seeking, heatmaps and collapsible scientific details | Verified across sparse (`PETS2009`) and dense (`MOT20-05`) runs in both Light and Dark themes |
| 01:48–02:10 reports and downloads | Analytical Reports studio auto-selecting completed sessions with KPIs, timeline chart, experimental operational summary, PDF/CSV/JSON/TXT/MOT/MP4 exports | Verified against real MOT20-05 & PETS2009 reports in browser and Vitest (`m96_visual_closure.test.tsx`) |
| 02:10–02:28 help and settings | Operator guide, FAQ, `YOLOv8s + BoT-SORT` preferences, Light/Dark theme switch, storage & system readiness probes | Both themes verified at `1440×900` and `1080×750` in Edge |
| 02:28–02:51 dark overview and navigation | Unified Light-default and Dark-consistent workspace tokens, collapsible rail, responsive desktop and narrow layouts | Normal-speed 39.7 s walkthrough recorded (SCMS-equivalent demo — `data/m96/scms-equivalent-demo.mp4` (local evidence; not tracked)) |

Full real-world field parity remains bounded by the documented M5–M9.6 limits: crossing accuracy (`53.3% F1` held-out), physical RTSP hardware recovery, adaptive sampling parity, and independent human behavioral validation (`PENDING_INDEPENDENT_HUMAN_ANNOTATIONS`) remain open.
