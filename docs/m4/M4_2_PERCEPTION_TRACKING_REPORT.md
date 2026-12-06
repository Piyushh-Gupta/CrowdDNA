# M4.2 Dense-Crowd Perception & Tracking Optimization Report

**Experiment ID:** `EXP-M4-2-PERCEPTION-001`  
**Artifact:** [`data/experiments/m4/m4_2_perception_benchmark.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_2_perception_benchmark.json)  
**Hardware / Device Executed:** CPU fallback on host (`RTX 5050 Laptop GPU sm_120` detected as incompatible with installed PyTorch `2.2.1+cu121`; handled gracefully by `crowdflow_dna.device.get_safe_device`).  
**Date:** 2026-11-29  

> **Evaluation Metric Note:** `hota_50` reported below is computed at a single IoU threshold of `0.50` (`sqrt(DetA_50 * AssA_50)`) via `crowdflow_dna.evaluation.perception.PerceptionEvaluator`. It is **NOT** multi-threshold TrackEval HOTA averaged over `0.05..0.95`, and is labeled strictly as `HOTA_50` throughout.

---

## 1. Root-Cause Diagnosis Motivation (`EXP-M4-DIAG-001`)

Prior to tuning, [`scripts/diagnose_mot20_undercount.py`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/scripts/diagnose_mot20_undercount.py) decomposed per-frame errors on `MOT20-02` (frames `1-500`, mean GT = `33.918` pedestrians/frame) using M3 defaults (`imgsz=1280`, `conf=0.20`, `TwoStageByteTracker(high=0.40, low=0.10, new=0.45, grace=0)`):
- **Detector stage:** Mean raw detections = `31.308` (`TP = 24.088`, `FP = 7.220`, `FN = 9.830`). `7.594` of the `9.830` missed GT pedestrians (`77.3%`) had GT visibility `< 0.50` (crowd occlusion). Apparent aggregate count deficit (`-2.61`) masked opposing TP/FP offsets.
- **Tracker stage:** Mean active emitted tracks = `25.972` (`TP = 21.584`, `FP = 4.388`, `FN = 12.334`), losing `~5.34` detections/frame relative to raw detections (`2.750` GT-matched detections lacked an active emitted track; `7.726` tracks/frame sat in `lost_stracks` unemitted during brief occlusions; `new_track_thresh=0.45` blocked `[0.20, 0.45)` new entries despite `6.640` detections/frame falling in `[0.20, 0.40)`).

---

## 2. Detection Scale & Tiling Experiment (`MOT20-01`, Tuning Sequence, 429 Frames)

Evaluated `yolov8n.pt` across standard resolution, high resolution, and `SlicedYolov8Detector` (`960x960` overlapping tiles + `1280px` global pass):

| Configuration | Precision | Recall | F1 | AP@0.50 | Latency (ms/frame) | FPS (CPU) | Peak Python Alloc (MB) | Recall `<120px` (n=2,135) | Recall `120-180px` (n=6,228) | Recall `>=180px` (n=8,129) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n_640_conf025` (M3 fast) | 0.9288 | 0.4422 | 0.5991 | 0.4400 | 53.73 | 18.61 | 214.12 | 0.0848 | 0.2481 | 0.7066 |
| `yolov8n_1280_conf020` (M3 highres) | 0.8158 | 0.6340 | 0.7135 | **0.6157** | 117.60 | 8.50 | 278.89 | 0.1850 | 0.5673 | **0.8390** |
| `yolov8n_sahi_960_conf020` (M4 SAHI) | 0.8181 | **0.6383** | **0.7171** | 0.6079 | 459.11 | 2.18 | 28.97 | **0.2314** | **0.5981** | 0.8080 |

### Detection Analysis & Decision
1. Moving from `640px` (`conf=0.25`) to `1280px` (`conf=0.20`) remains the dominant gain: `+0.1918` recall and `+0.1757` AP@0.50 at `8.50 FPS`.
2. `SAHI 960` raised small-pedestrian (`<120px`) recall from `0.1850` to `0.2314` (`+4.64%`) and medium recall from `0.5673` to `0.5981`, but slightly reduced large-person recall (`0.8390 -> 0.8080` from tile-edge truncation before cross-scale NMS) and overall `AP@0.50` (`0.6157 -> 0.6079`), while slowing CPU inference **3.90x** (`459.11 ms` vs `117.60 ms` per frame).
3. **Production Default Retained:** Single-pass `imgsz=1280, conf=0.20`. `SlicedYolov8Detector` is kept cleanly as an opt-in offline/high-density diagnostic tool rather than forced into real-time defaults.

---

## 3. Tracker Ablation on Tuning Sequence (`MOT20-01`, 429 Frames, `1280px conf=0.20`)

| Tracker Configuration | MOTA | MOTP | IDF1 | HOTA_50 | DetA_50 | AssA_50 | IDSW | Frag | MT | ML | Count MAE | Count Bias | Tracker Latency (ms/f) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_bytetracker_iou` (single-stage) | 0.4654 | 0.7553 | 0.4104 | 0.4609 | 0.5717 | 0.3715 | 764 | 646 | 26 | 12 | **6.042** | -5.958 | 2.613 |
| `twostage_m3_default_grace0` (`high=0.40, new=0.45, grace=0`) | 0.4990 | **0.7703** | 0.5379 | 0.5253 | 0.5340 | 0.5168 | **148** | **269** | 22 | 21 | 13.494 | -13.494 | 3.036 |
| `twostage_m4_tuned_thresh_grace0` (`high=0.30, new=0.30, grace=0`) | 0.5083 | 0.7659 | **0.5414** | 0.5404 | 0.5557 | **0.5256** | 232 | 368 | 23 | 19 | 11.210 | -11.210 | 3.408 |
| `twostage_m4_tuned_thresh_grace2` (`high=0.30, new=0.30, grace=2`) | **0.5102** | 0.7625 | 0.5396 | **0.5418** | 0.5647 | 0.5197 | 216 | 304 | 25 | 17 | 9.273 | -9.273 | 2.930 |
| `twostage_m4_tuned_thresh_grace4` (`high=0.30, new=0.30, grace=4`) | 0.5030 | 0.7603 | 0.5367 | 0.5406 | **0.5661** | 0.5161 | 219 | 272 | **27** | **16** | 7.821 | -7.769 | **2.583** |

On `MOT20-01` (`SAHI 960` detections), `twostage_m4_tuned_thresh_grace2` achieved `HOTA_50 = 0.5339`, `MOTA = 0.5124`, `IDF1 = 0.5533`, `IDSW = 191`, `Count MAE = 7.662`.

---

## 4. Regression & Cross-Sequence Verification (`MOT20-02` 1-500 & `PETS09-S2L1` 1-795)

The `MOT20-01`-tuned candidates were evaluated without further tuning on `MOT20-02` (frames `1-500`) and `PETS09-S2L1` (frames `1-795`):

| Sequence | Configuration | MOTA | IDF1 | HOTA_50 | DetA_50 | AssA_50 | IDSW | MT | ML | Count MAE | Count Bias | Det FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MOT20-02 (1-500)` | `1280 + twostage_m3_default_grace0` | 0.5617 | 0.5749 | 0.5606 | 0.5954 | 0.5278 | **99** | 21 | 12 | 7.946 | -7.946 | 9.41 |
| `MOT20-02 (1-500)` | `1280 + twostage_m4_tuned_grace0` | 0.5796 | 0.5217 | 0.5416 | 0.6201 | 0.4731 | 157 | 25 | 11 | 6.000 | -5.988 | 9.41 |
| `MOT20-02 (1-500)` | `1280 + twostage_m4_tuned_grace2` | **0.5857** | 0.5236 | 0.5459 | **0.6306** | 0.4725 | 152 | **30** | **9** | 4.590 | -4.518 | 9.41 |
| `MOT20-02 (1-500)` | `sahi_960 + twostage_m4_tuned_grace2` | 0.5788 | **0.5991** | **0.5788** | 0.6280 | **0.5335** | 128 | 29 | **9** | **3.908** | **-3.844** | 2.42 |
| `PETS09-S2L1 (1-795)` | `1280 + twostage_m3_default_grace0` | **0.8480** | **0.7792** | **0.7928** | **0.8637** | 0.7277 | 23 | 16 | 0 | **0.319** | **+0.070** | — |
| `PETS09-S2L1 (1-795)` | `1280 + twostage_m4_tuned_grace0` | 0.8398 | 0.7755 | 0.7887 | 0.8573 | 0.7255 | **22** | 16 | 0 | 0.384 | +0.142 | — |
| `PETS09-S2L1 (1-795)` | `1280 + twostage_m4_tuned_grace2` | 0.8252 | 0.7701 | 0.7858 | 0.8476 | **0.7285** | **22** | 16 | 0 | 0.452 | +0.366 | — |

---

## 5. Scientific Trade-Offs & Conclusions

1. **Dense Occlusion Recovery vs. Identity Precision:** Lowering `track_high_thresh=0.30, new_track_thresh=0.30` and adding `occlusion_grace_frames=2` substantially raises dense MOTA (`0.4990 -> 0.5102` on `MOT20-01`, `0.5617 -> 0.5857` on `MOT20-02`), raises `Mostly Tracked` pedestrians (`21 -> 30` on `MOT20-02`), and slashes tracker undercount MAE by **31.3%** (`13.494 -> 9.273` on `MOT20-01`) and **42.2%** (`7.946 -> 4.590` on `MOT20-02`). However, admitting lower-confidence tracks `[0.30, 0.45)` trades off more ID switches (`148 -> 216` on `MOT20-01`, `99 -> 152` on `MOT20-02`).
2. **Sparse Scene Sensitivity (`PETS09-S2L1`):** Emitting Kalman-propagated tracks for 2 missing frames (`grace=2`) increases false persistence on sparse scene exits, raising `Count MAE` from `0.319` (`Bias +0.070`) to `0.452` (`Bias +0.366`) and dropping MOTA from `0.8480` to `0.8252`.
3. **Engineering Consequence for M4.3:** Keeping `TwoStageByteTracker` identity persistence strict (`grace=0`) preserves clean sparse-scene MOTA/IDF1 (`0.848` / `0.779` on `PETS09-S2L1`), whereas recovering dense-scene pedestrian counts should be evaluated separately in M4.3 via **orphan-detection gated hybrid counting** rather than emitting speculative un-detected ghost tracks for 2+ frames across all scenes.
