# CrowdDNA M7 performance baseline

The frozen source is M6 commit `68b539a1a7a81ab7cb473c40f47a9aa4c243b1ff`. The baseline ran from a Git archive inside this workspace. Both revisions used the same local RTX 5050 Laptop GPU, NVIDIA driver 592.27, PyTorch 2.11.0+cu128, Ultralytics 8.1.29, CUDA FP32 YOLOv8s at 1600 px, frame interval 3, BoT-SORT and libx264. The reference CSRNet path used FP32 at 1280×720. Model hashes are in the [machine-readable manifest](../../crowdflow_dna/benchmark/manifests/m7_performance_summary.json).

The matrix uses five fixed clips from PETS2009 S2.L1 View 001 and MOT20-01/02/03/05. Each clip contains source frames 1–90 from one local JPEG sequence, yielding 30 analyzed frames at interval 3. Three jobs per clip and counting mode give 45 runs per revision. Repetitions measure timing variation on identical inputs. Tuning used source frames 151–210. Full-video and dense stress runs sit outside the five-clip aggregate.

Benchmark wall time begins immediately before pipeline execution and includes FFprobe, model initialization and warmup, decode, analysis, render, FFmpeg finalization and API DTO conversion/JSON encoding. HTTP upload, queue wait, job persistence, artifact hashing and browser rendering sit outside the timing. The first timed job per revision is labeled `first_in_process` after imports and CUDA memory counter setup. Later jobs are labeled `warm_process_new_job` and may benefit from process, allocator or filesystem state. Every repetition creates a new pipeline, models and tracker. These labels describe process state and provide no measure of service startup or inference with models already loaded.

The first MOT20-01 discrete job took **7.25 s** and the following two took **7.18 s** and **7.11 s**. The matrix totaled **399.76 s**. Peak sampled aggregate RSS, including FFmpeg children, was **2,232 MiB**. Peak PyTorch CUDA allocation and reservation reached **1,577 MiB** and **2,042 MiB**. Sampled RSS sums the process and child RSS values reported by psutil on Windows. Shared pages may be counted more than once. PyTorch memory counters represent its CUDA allocator.

| Stage | Median run P50 | Median run P95 | Median run P99 |
| --- | ---: | ---: | ---: |
| Decode iterator wait | 156.16 ms | 180.37 ms | 193.83 ms |
| YOLO detector call | 38.23 ms | 46.72 ms | 154.78 ms |
| Tracking | 3.28 ms | 7.33 ms | 8.68 ms |
| CSRNet including preprocessing and output materialization | 111.21 ms | 122.53 ms | 125.87 ms |
| Measurements | 1.60 ms | 2.38 ms | 2.91 ms |
| Indicators | 0.15 ms | 0.23 ms | 0.27 ms |
| Rendering | 2.09 ms | 3.33 ms | 3.67 ms |
| Frame processing total, excluding decode and encoder writes | 155.91 ms | 172.08 ms | 270.68 ms |

Full result DTO conversion and JSON encoding took a median **4.55 ms**. The YOLO tuning run records Ultralytics preprocess, GPU inference and postprocess times; postprocess includes NMS. Percentiles summarize each run before reduction across runs. Baseline raw measurements, including sampled process CPU utilization, are under `data/m7/m6-final`.

## Reproduction

Run from the workspace. The GPU environment is installed in the sibling CrowdDNA checkout. The same commands work with an equivalent compatible interpreter.

```powershell
$gpu = (Resolve-Path ..\CrowdDNA\.venv-gpu\Scripts\python.exe).Path
$mot = (Resolve-Path ..\MOT20\MOT20\train).Path
New-Item -ItemType Directory -Force data/m7/m6,data/m7/clips,data/m7/tuning | Out-Null
git archive --format=zip -o data/m7/m6.zip 68b539a
tar -xf data/m7/m6.zip -C data/m7/m6

$sources = @{
    PETS2009 = 'data/raw/pets2009/S2_L1_View_001'
    'MOT20-01' = "$mot/MOT20-01/img1"
    'MOT20-02' = "$mot/MOT20-02/img1"
    'MOT20-03' = "$mot/MOT20-03/img1"
    'MOT20-05' = "$mot/MOT20-05/img1"
}
foreach ($name in $sources.Keys) {
    $fps = if ($name -eq 'PETS2009') { 7 } else { 25 }
    ffmpeg -v error -n -threads 2 -framerate $fps -start_number 1 -i "$($sources[$name])/%06d.jpg" -frames:v 90 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -c:v libx264 -threads 3 -preset fast -crf 18 -pix_fmt yuv420p "data/m7/clips/$name.mp4"
}
foreach ($name in @('MOT20-01', 'PETS2009')) {
    $fps = if ($name -eq 'PETS2009') { 7 } else { 25 }
    ffmpeg -v error -n -threads 2 -framerate $fps -start_number 151 -i "$($sources[$name])/%06d.jpg" -frames:v 60 -c:v libx264 -threads 3 -preset fast -crf 18 -pix_fmt yuv420p "data/m7/tuning/$name.mp4"
}
$clips = Get-ChildItem data/m7/clips/*.mp4 | ForEach-Object FullName
& $gpu -m scripts.tune_m7 data/m7/tuning/MOT20-01.mp4 --out data/m7/cuda-tuning-repro.json
& $gpu scripts/benchmark_m7.py --source data/m7/m6 --out data/m7/m6-repro --profile --gpu-telemetry $clips
& $gpu scripts/benchmark_m7.py --source . --out data/m7/m7-repro --profile --gpu-telemetry $clips
& $gpu -m scripts.compare_m7 --baseline data/m7/m6-repro --candidate data/m7/m7-repro --mot-root $mot --out data/m7/parity-repro.json
```
