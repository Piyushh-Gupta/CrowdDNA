# CrowdDNA M8 architecture

M8 runs a single live inference session in the local FastAPI process. The worker uses the M7 video pipeline's shared frame analysis and model initialization. Offline jobs retain their M7 frame selection, scientific processing and FFmpeg export path. The process-wide admission gate permits the existing offline job pool when live inference is idle. A live worker holds exclusive admission until cleanup. Run the local application with one server process.

## Source and clock contracts

- Replay accepts MP4 and AVI files under the operator's replay directory. The default is `data/raw`. A source ID is relative to that directory. Paths resolving outside the directory are excluded.
- Network streams and host webcams use operator-registered IDs. HTTP and HTTPS cover FFmpeg-compatible streams. RTSP uses TCP. Windows webcams use DirectShow, and Linux webcams use V4L2. Network and webcam frames are resized to their registered analysis dimensions. The capture FPS shown for those sources is measured separately from the operator's nominal FPS.
- Constant-rate replay uses a verified FFprobe packet grid. Capture paces decoded frames on that grid, including decoder drain at EOF. Each such observation has a one-based source ordinal and a nominal source time. Uncertified and VFR replay uses FFmpeg read-rate and receipt time. Network and webcam streams use workstation receipt clocks. Their original sensor PTS is unavailable in this implementation.
- Capture-to-result starts at local receipt of a complete decoded frame and ends at result preparation. Browser capture-to-display uses the matching frame's receipt timestamp and a canvas paint callback on the same workstation. These exclude source-side encoder and network delay before receipt.
- Every observation has a monotonic session timestamp and a workstation wall-clock receipt time. Certified CFR elapsed time follows the nominal file grid within each epoch. Other inputs use monotonic receipt time. Reconnects and replay EOF loops open new analysis epochs and can restart source frame indices while session time continues increasing.

## Flow and scientific state

```mermaid
flowchart LR
    A[Supervised FFmpeg decoder] --> B[Latest selected frame buffer]
    B --> C[M7 detection and tracking]
    C --> D[M6 measurement and indicator engines]
    D --> E[Latest JPEG and matching overlays]
    E --> F[WebSocket snapshots]
    E --> G[Optional bounded disk recorder]
```

Capture has one pending frame. Fixed sampling selects every configured source interval and discards overwritten eligible frames under overload. Fixed sampling is the default. Adaptive sampling is an explicit experimental option because the dense hybrid comparison failed count and indicator parity. It changes the interval using measured processing cost, latency and overwrite pressure. The detector, precision, thresholds and counting mode are shared. The UI separates planned skips, overwritten eligible frames and expirations. The API's cumulative dropped count includes overwrites and expirations.

An uninterrupted epoch at the configured cadence uses M7 velocity and rolling-window semantics. When the observed interval changes, live velocities use elapsed observation time and the temporal window expires by timestamp while retaining the M6 evidence sufficiency target. In that elapsed-time path, a returning track needs a consecutive observation before its kinematics become eligible. This path stays active until the epoch resets. BoT-SORT association still advances in observation steps. Only observation gaps beyond the configured threshold, reconnects and replay EOF reset tracking and measurements. During continuous streaming the worker clears per-frame history and retires IDs and centroid history outside BoT-SORT's active and recoverable sets. It preserves the epoch's cumulative identity count. Track IDs and measurement state remain scoped to their epoch.

Physical density requires a valid full-frame homography using four operator-supplied surveyed image/world point pairs. Uncalibrated sessions expose image-space bounding-box coverage and the M6 calibration requirement. CSRNet runs synchronously in dense and hybrid sessions, so its age belongs to the same frame. Notifications default to off and require a fixed-sampling opt-in. A fresh cadence-contiguous observation must have complete M6 evidence from reference, controlled-scenario or real-behavior evaluation. Stale samples and cadence gaps invalidate episode persistence. The state machine applies hysteresis, cooldown and episode deduplication. Outputs are experimental observations.

## Controls and resource limits

The loopback API verifies the peer address, request authority and browser origin. Sources are selected by enrolled alias. FFmpeg is started without shell expansion. Private source locators are excluded from JSON, UI, diagnostics and FFmpeg stderr output. An operator with permission to inspect local child-process arguments may see the enrolled locator. Restrict this service to a trusted workstation and use read-only camera credentials.

Each active session owns one FFmpeg child and a reader. Stop and timeout kill the child before joining the reader, including when Windows stdout is blocked. Replay metadata probing is interruptible. A Python stop request cannot interrupt an in-flight native GPU call. Retry/backoff is bounded by the session configuration. Four WebSocket subscribers share one replaceable snapshot. Sends that exceed one second are disconnected.

Application lifespan shutdown waits for live-session cleanup before the underlying lifespan exits.

Optional recordings use a four-entry disk queue and stop at the configured duration or 128 MiB of JPEG and observation payload. Up to 16 local recordings are retained. JSON includes the session events and observation timestamps, CSV includes source indices and sampling gaps, and MOT uses the recorded observation ordinal with epoch-scoped identities. Video is encoded on demand, uses relative millisecond presentation times, and is verified for frame count. It contains analyzed observations. History and Analytics link to the recorded live chart and exports. Closing the browser leaves the server session running.

## Operator setup

```powershell
$env:CROWDDNA_LIVE_REPLAY_ROOT = 'data/raw'
$env:CROWDDNA_LIVE_SOURCES = '{"door":{"kind":"rtsp","input":"rtsp://camera.local/stream","width":960,"height":540,"fps":25}}'
$env:CROWDDNA_SERVE_STATIC = '1'
..\CrowdDNA\.venv-gpu\Scripts\python.exe -m uvicorn crowdflow_dna.api.app:app --host 127.0.0.1 --port 8000
```

Use `kind: "http"` for enrolled HTTP sources and `kind: "webcam"` with a DirectShow device name or `/dev/videoN`. Source URLs and credentials belong in server configuration. The UI displays the alias. The API uses `/api/live/sources`, `/api/live/sessions`, session `start`, `stop`, `reconnect`, `ws`, `chart` and `export` endpoints.
