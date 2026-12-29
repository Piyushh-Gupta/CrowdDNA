# M9.8C spatial renderer acceptance

M9.8C adds an optional 3D panel beside the existing 2D review for completed uploads and archived recordings. Both views share the M9.8B decoded-media playhead. The panel supports orbit, pan, zoom, top down and camera reset. A pointer pick or keyboard-accessible Track ID control selects one epoch-local identity and reveals its supported trajectory chords. Missing observations clear markers. Cadence gaps, unverified window boundaries, calibration changes and tracking resets break chords. Seek generations discard previous observations without creating new tracker identities.

Scene labels distinguish the schematic image plane from a calibrated ground footprint. The calibrated mode consumes the authorized scene DTO's immutable calibration revision and control pairs. It displays metric coordinates only within the validated footprint. Current captured artifacts remain schematic because their retained metadata does not contain a verified calibration revision. A controlled calibrated DTO exercised the projection, including an anchor outside the control footprint. Flat markers and footprint shading represent position evidence. They do not imply height, depth, buildings or unobserved positions.

The panel loads React Three Fiber 9.8.2 and Three.js 0.187.0 on first open. One demand-rendered WebGL canvas caps device pixel ratio at 1.5. Instancing bounds the marker layer at 1,000 points, and the selected path uses at most 20 samples with a reusable line buffer. Closing the panel releases its WebGL scene and listeners. Existing 2D footage remains accessible while the canvas initializes, when WebGL is unavailable and after context loss. [Canvas configuration](https://r3f.docs.pmnd.rs/api/canvas) · [OrbitControls](https://threejs.org/docs/pages/OrbitControls.html)

## Hardware browser verification

The production build ran in Edge 158 with hardware WebGL 2 through Intel UHD Graphics and ANGLE/D3D11. The browser exercised a sparse PETS recording, a dense MOT20 upload and a retained live archive. Real interactions covered source playback and pause, backward seek across an archive epoch, keyboard camera input, pointer selection and orbit, and a selected track's observed chord. Both themes and a 390 px viewport were checked. A separate Edge run with WebGL disabled kept 2D playback working.

The 1,000-marker case uses a controlled schematic DTO in the actual browser renderer. The calibrated projection case is also a controlled DTO. The sparse, dense and archived rendering screenshots use original retained observations. During the performance sequence, the existing single-stream inference worker analyzed a separate replay on the workstation's NVIDIA GPU. It did not feed the 3D view.

| Registered budget | Measured result |
| --- | ---: |
| At most 1,000 markers and 50 draw calls | 1,000 markers and 5 draw calls maximum |
| One canvas and maximum device pixel ratio 1.5 | 1 canvas and 1.4995 effective DPR from a DPR-2 browser |
| Interactive frame P95 ≤33.3 ms | 6.5 ms across 100 intervals during scripted camera input |
| Matched observation to paint P95 <100 ms | 23.8 ms across 27 distinct 1,000-marker observations |
| Renderer ≤300 kB gzip and zero downloads during regular navigation | 250.62 kB JavaScript and 0.42 kB CSS. No renderer requests before opening the panel on any of the three workflows. |
| Bounded buffers and release after 20 open/close cycles | At most four resident renderer geometries in the sample. All 20 closed canvases released their WebGL contexts. |

The browser restored an intentionally lost context, and the selected real trajectory displayed an observed chord that cleared on backward seek. The standalone renderer bundle still produces Vite's uncompressed chunk-size warning. Observation transport retains the M9.8B 512 KiB response limit and two-window cache. These timings cover this workstation and the tested archive playback conditions.

Full pytest passed 991 tests. Vitest passed 105 tests. Ruff, frontend lint and build passed with existing lint warnings. Screenshots and the 16.48-second continuous browser demonstration are under `data/m98c/`. The video includes sparse and dense playback, archive review, track selection and the controlled projection cases.
