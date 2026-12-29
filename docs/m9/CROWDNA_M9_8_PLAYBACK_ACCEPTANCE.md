# M9.8B spatial playback acceptance

## Archive contracts

Completed uploads and terminal live recordings expose authorized spatial windows under `GET /api/operations/{kind}/{artifact}/spatial?start_us=…`. The operation uses the existing artifact ownership policy. It reads retained media timing and observations and runs no detector, tracker or measurement job. It performs no archive writes. The existing live MP4 export builds the recording independently before its presentation clock is read.

Each response contains a scene and a half-open media window no longer than one second, with at most 128 frames and 512 KiB encoded. If the next complete frame would exceed a limit, its timestamp ends the current window and the next request can start there. Upload windows join explicit saved analysis ordinals to decoded media PTS. When an irregular clock makes FFmpeg duplicate or drop frames in the existing raw-video ingest pipe, an instrumented decode reads that pipe's original input PTS. A source frame carrying multiple analyzed rows has no single trusted overlay and is omitted. Missing explicit ordinals or timestamps are also omitted. The original saved analysis timestamp and ordinal remain available for evidence references.

Recorded MP4 PTS and frame count must agree with the retained JPEG observation order and rebased inter-observation intervals at the encoder's 1 ms resolution. Each selected result keeps its absolute session time, original capture ordinal and tracking epoch. Retained sequence gaps stay visible in the identifiers. File replay uses the source-aligned session clock where recorded. Historic adaptive recordings without a retained per-frame cadence, rotated or nonzero-origin videos and media without verifiable timing remain media-only. VFR decoding also requires FFmpeg input-PTS instrumentation, and the adapter fails closed when the local tool lacks that support.

Both adapters emit schematic scenes because the retained job and session contracts do not establish an immutable, independently verified calibration revision. They leave geometry revision unbound when the retained observation has no proven join. No physical measurements, reconstructed depth or identities are inferred. Requests have no-store caching. Server indexes are bounded and contain only media timestamps or recording row offsets. Authorization and retained media presence are rechecked before returning a window. Purging a video or removing its access ends further playback window access. The shared browser controller retains at most two windows in memory and drops them on seek, source change and unmount. An in-flight fetch is aborted, and a superseded result cannot replace the newest selection.

## Measured browser acceptance

Edge 158 exercised the real authenticated Monitoring routes at develop base `c216cc0` with the M9.8B changes. The fixtures were a retained CFR upload, a completed VFR upload and a retained fixed-stride recording with decoder resets. Observations matched decoded browser callback time and returned source identity at every checked selection. The largest of 18 sampled payloads was 149,770 bytes.

| Fixture | Matched decoded callbacks | Maximum PTS delta | Playback operations |
| --- | ---: | ---: | --- |
| CFR upload | 10 | 0 µs | Forward and backward seeks, pause, resume and 1.5× |
| Timestamp-mapped VFR upload | 10 | 0 µs | Sought to verified PTS at 3.249 s and 0.369 s, each 9 ms off the nominal grid. Verified pause, resume and 1.5×. |
| Archived live recording | 9 | 0 µs | Backward seek across source epochs, pause, resume and 1.5× |

A targeted browser run sought to a decoded CFR frame with no analyzed observation and kept its overlay clear. It delayed an older spatial response, sought backward, verified the original request was aborted, then delivered the older response after the new frame appeared. The older response did not replace that selection. The browser-facing API denied a separate operator for each fixture and denied the uploaded window after purge. Raw browser samples and screenshots stay local under `data/m98b/`. Production inference, alerts, recorded exports and the existing 2D design use their existing algorithms and layout.
