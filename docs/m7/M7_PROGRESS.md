# M7 progress

- Confirmed feature branch at frozen M6 commit `68b539a`. Existing untracked artifacts are outside the change set.
- Verified CUDA on the RTX 5050 with the sibling CrowdDNA `.venv-gpu` interpreter. The default Python has PyTorch 2.2.1 and cannot execute Blackwell kernels.
- ONNX Runtime reports CPU and Azure providers. TensorRT is absent. The installed FFmpeg requires NVENC API 13.1 and driver 610+, while the current driver exposes API 13.0. PyTorch FP32 and libx264 are the reference.
- Evaluation margins frozen before candidate selection. AP50 loss ≤0.005, HOTA/IDF1 loss ≤0.01 each, count WAPE increase ≤1 percentage point, eligible state agreement ≥99% for each indicator and sequence, and exact frame/timestamp/calibration/export structure invariants. Lossless paths use exact decoded pixels and serialized scientific fields as the comparison.
- Prepared sampled evaluation videos from source frames 1–90 and disjoint tuning clips from frames 151–210. Full-length and sustained verification remain pending.

- Tuning on disjoint MOT20-01 footage screened YOLO FP32/FP16 at batches 1/2/4/8. FP32 batching gave no material gain and changed box values; FP16 changed counts and stayed out of production. CSRNet channels-last autocast reduced median kernel-path latency from 82.15 ms to 39.94 ms over eight frames, with maximum 0.0287 headcount delta. It advances with a pre-final tolerance of 0.10 headcount for rounded CSRNet integrals, one pedestrian for integer rounding, and exact tracking, timestamps, calibration, indicators, estimation methods, and annotated MP4.
- The VFR probe revealed that the frozen image2pipe command can duplicate frames. Sampling in FFmpeg now requires a regular packet timestamp grid and otherwise uses the legacy sampling path.

## Completed verification

- Final matrix completed 45 paired runs over all requested footage and counting modes. Aggregate wall time fell from 399.76 s to 241.19 s (1.66×). Eleven workloads met 1.50× individually. All scientific and output parity gates passed.
- Sustained 17.16 s MOT20-01 hybrid improved from 54.53 s to 30.35 s (1.80×) and passed parity. Dense 30 s MOT20-05 hybrid completed 250 analyzed frames in 60.97 s.
- Ruff 0.3.2, complete backend tests (886 pass, 9 optional skips), GPU-targeted tests (113 pass), frontend build/tests (78 pass) and lint passed. M6 CLI passed with isolated output copies. The first sandboxed test attempts needed a workspace PyG cache, and frontend validation needed Windows sandbox escalation.
- Browser acceptance verified three new jobs, historical M5 playback, all exports, scientific evidence, overlay controls, active cancellation and failure recovery. The app serves port 8000. Detailed logs and captures are under `data/m7`.
- Uncommitted changes and reports are ready for review. Independent human behavioral validation remains pending. ONNX CUDA, TensorRT and NVENC are unavailable in the current environment.

## Closure audit

- Rescored the saved benchmark outputs and reproduced the original parity report byte for byte. Confirmed 45 runs per revision, matching clip and checkpoint hashes, 1.657× aggregate speedup and 39.67% time reduction.
- Verified runtime metadata on three live jobs and confirmed frozen M6 calibration, measurement and indicator implementations. Ruff passed, along with 141 targeted backend tests and 19 targeted frontend tests. Production code stayed unchanged during closure.
