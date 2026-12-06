# CrowdDNA M5 — Benchmark Methodology & Reproducibility Protocol

## 1. Benchmark Architecture (`crowdflow_dna/benchmark/`)

All M5 detection, tracking, and crowd counting experiments run through the reusable benchmark suite implemented in `crowdflow_dna/benchmark/`:

- [`mot_loader.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/mot_loader.py): Parses `seqinfo.ini` (`frameRate`, `seqLength`, `imWidth`, `imHeight`, `imDir`, `imExt`) and MOTChallenge `gt/gt.txt`, constructs exact sampled-frame mappings (`build_sampled_frame_mappings`), and enforces strict sequence/prediction alignment (`validate_frame_alignment`).
- [`metrics.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/metrics.py): Computes frame-aligned counting accuracy (`CountingMetrics`), TrackEval multi-object tracking metrics (`evaluate_with_trackeval`), MOTChallenge 10-column exports (`export_mot_predictions`), and per-frame CSV logs (`write_counting_csv`).
- [`runner.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/runner.py): Orchestrates end-to-end deterministic runs (`BenchmarkConfig` -> `BenchmarkResult`), logging environment details (`PyTorch`, CUDA device, `yolov8*.pt` SHA-256), per-stage latency, GPU peak VRAM (`torch.cuda.reset_peak_memory_stats`), and JSON/CSV/MOT artifacts.
- [`cli.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/cli.py): Exposes reproducible CLI commands `run` and `audit-job`.

---

## 2. Ground-Truth Conventions & Alignment Contract

1. **MOTChallenge Pedestrian & Distractor Filtering:**
   - Target class `1` (`pedestrian`) with `consider == 1` and `visibility >= min_visibility` is retained as active GT.
   - Distractor classes `{2: person on vehicle, 7: static person, 8: distractor, 12: reflection}`, `consider == 0`, and boxes below `min_visibility` are marked `ignore=True` so matching predictions inside ignore regions are neither rewarded as TP nor penalized as FP.
   - Primary benchmarks use `min_visibility=0.0` (evaluating **all** visible + partially occluded pedestrians in MOT20); diagnostic visibility ablations report `min_visibility >= 0.25` and `>= 0.50` separately.

2. **Exact Source-Frame Synchronization:**
   - With `sample_rate = k`, 0-based frame indices `0, k, 2k, ...` map strictly to 1-based MOTChallenge indices `zero_idx + 1` and real timestamps `zero_idx / source_fps`.
   - `validate_frame_alignment()` fails loudly (`ValueError`) on empty mappings, duplicate indices, non-monotonic frames, unaligned predictions, or zero overlap with GT.

---

## 3. Reported Metric Definitions

- **Counting Accuracy (`CountingMetrics`):**
  - `MAE`, `RMSE`, `MSE`, `mean_counting_bias` ($\text{pred} - \text{gt}$), `WAPE` ($\sum |e_i| / \sum \text{gt}_i \times 100\%$), `aggregate_relative_error_pct`, `exact_count_frame_pct`, `peak_count_error`, and `MAPE` (explicitly excluding zero-GT frames via `mape_valid_frames` rather than dividing by zero or adding synthetic constants).
  - Computed separately for raw detector outputs (`counting_raw_detector`) and final tracker/mode outputs (`counting_tracker`).
- **Detection Quality (`PerceptionEvaluator`, IoU >= `0.50`):**
  - `Precision`, `Recall`, `F1`, `AP@50`, `TP`, `FP`, `FN`.
- **Multi-Object Tracking:**
  - Official **TrackEval** metrics: `HOTA` (multi-alpha average + `HOTA_50`), `DetA`, `AssA`, `LocA`, `MOTA`, `MOTP`, `IDF1`, `IDP`, `IDR`, `IDSW`, `Frag`.
  - Cross-checked against internal `PerceptionEvaluator` CLEAR/IDF1 metrics (`peMOTA`, `peIDF1`, `peIDSW`) and `unique_pred_identities / unique_gt_identities`.

---

## 4. Reproducible CLI Execution

```powershell
# Audit a persisted job.json against MOT20-01 ground truth
python -m crowdflow_dna.benchmark.cli audit-job `
  --job-json data\jobs\<job_id>\job.json `
  --sequence-dir C:\Users\piyus\Downloads\MOT20\MOT20\train\MOT20-01

# Run benchmark with frozen M5 discrete_tracking configuration
python -m crowdflow_dna.benchmark.cli run `
  --sequence-dir C:\Users\piyus\Downloads\MOT20\MOT20\train\MOT20-01 `
  --model-path yolov8s.pt --imgsz 1600 --conf 0.12 --nms-iou 0.65 --max-det 1000 `
  --sample-rate 3 --tracker botsort `
  --tracker-params "{\"track_high_thresh\":0.16,\"track_low_thresh\":0.10,\"new_track_thresh\":0.14,\"track_buffer\":45,\"match_thresh\":0.88,\"gmc_method\":\"none\",\"fuse_score\":false}"
```

**Hardware / Runtime Environment Used for All Benchmarks:**
- GPU: `NVIDIA GeForce RTX 5050 Laptop GPU` (8151 MB VRAM), PyTorch `2.11.0+cu128` (`sm_120`), Ultralytics `8.1.29`, TrackEval `1.3.0`, OpenCV `5.0.0`, SciPy `1.17.1`, `lapx 0.13.1`.
- Optional benchmark dependencies (`trackeval==1.3.0`, `lapx==0.13.1`, `scipy>=1.10.0`) are separated into [`requirements-benchmark.txt`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/requirements-benchmark.txt) so CI remains lightweight and unaffected by `trackeval`'s `numpy>=2.3.2` metadata constraint relative to CI `numpy==1.26.4`.
- Fixed seeds (`seed = 42`), no training or fine-tuning on MOT20 or PETS2009 sequences, and all hyperparameter selection performed exclusively on `MOT20-01` before evaluating unmodified frozen defaults on held-out `MOT20-02`, `MOT20-03`, and sparse control `PETS2009 S2.L1`.

---

## 5. Fair Baseline Protocol, Normalized IDSW & Domain Matrix

- **Controlled Sample-Rate Comparison (`sample_rate = 5`):** Evaluates frozen M5 (`yolov8s@1600, conf=0.12, nms_iou=0.65, BoT-SORT h=0.16/l=0.10/n=0.14/buf=45/m=0.88/fuse=False/gmc=none`) on the **exact same sampled frame indices** (`86f` on `MOT20-01`, `557f` on `MOT20-02`, `481f` on `MOT20-03`) used by M4 Baseline, separating detector/tracker algorithmic gains from the M5 `sample_rate=5 -> 3` cadence upgrade.
- **Production Cadence & Full Mode Evaluation (`sample_rate = 3`):** Evaluates all three counting modes (`discrete_tracking`, `hybrid`, `standalone_density`) across `MOT20-01` (dev, `143f`), `MOT20-02` (held-out dense, `928f`), `MOT20-03` (held-out extreme oblique dense, `802f`), and `PETS2009 S2.L1` (`35f` clip `12f` and full `795f` sequence `265f` against `data/raw/pets2009/gt/gt.txt`).
- **Normalized Identity Switch Rates:** Because raw `IDSW` scales with evaluated frame count and GT box density, reports additionally normalize TrackEval `IDSW` by evaluated frames (`idsw_per_100_eval_frames`) and ground-truth boxes (`idsw_per_1000_gt_boxes`).
