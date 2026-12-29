# CrowdDNA M5 — Experiment Results & Held-Out Validation

All numbers below come directly from GPU benchmark executions on `NVIDIA GeForce RTX 5050 Laptop GPU` (`PyTorch 2.11.0+cu128`, `TrackEval 1.3.0`) and live full-stack runs.

---

## 1. End-to-End Summary: Before (M4) vs Frozen M5

### 1A. Controlled Same-Frame Comparison (`sample_rate = 5`, Identical Frame Indices)

| Sequence | Configuration | Eval Frames | Mean GT | Mean Pred | Raw Det MAE | Final Count MAE | WAPE (%) | Det Recall | Det AP@50 | TrackEval MOTA | TrackEval IDF1 | TrackEval HOTA | IDSW | IDSW/100f | IDSW/1k GT | Unique IDs (Pred/GT) | Infer Wall (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MOT20-01`** (dev) | **M4 Baseline** (`yolov8n@640 c=0.50 iou_basic sr=5`) | 86 | 46.30 | 10.45 | 35.85 | 35.85 | 77.42% | 0.2238 | 0.2272 | 0.1811 | 0.2336 | 0.2273 | 163 | — | — | 206 / 74 | 2.25s (38.3) |
| **`MOT20-01`** (dev) | **M5 Frozen Discrete** (`yolov8s@1600 c=0.12 botsort sr=5`) | 86 | 46.30 | **30.12** | **6.17** | **16.19** | **34.96%** | **0.6341** | **0.6061** | **0.4553** | **0.5165** | **0.4149** | **158** | 183.72 | 39.68 | **90 / 74** | 4.60s (18.7) |
| **`MOT20-02`** (held-out) | **M4 Baseline** (`yolov8n@640 c=0.50 iou_basic sr=5`) | 557 | 55.60 | 11.77 | 43.83 | 43.83 | 78.83% | 0.2027 | 0.2056 | 0.1592 | 0.1877 | 0.1647 | 1,196 | — | — | 1484 / 270 | 21.46s (25.9) |
| **`MOT20-02`** (held-out) | **M5 Frozen Discrete** (unmodified defaults, `sr=5`) | 557 | 55.60 | **33.38** | **12.97** | **22.25** | **40.02%** | **0.5925** | **0.5649** | **0.4292** | **0.4861** | **0.3773** | **678** | 121.72 | 21.89 | **485 / 270** | 26.35s (21.1) |
| **`MOT20-03`** (held-out) | **M4 Baseline** (`yolov8n@640 c=0.50 iou_basic sr=5`) | 481 | 130.35 | 14.30 | 116.05 | 116.05 | 89.03% | 0.1014 | 0.1083 | 0.0795 | 0.1035 | 0.0889 | 1,297 | — | — | 1769 / 697 | 16.33s (29.5) |
| **`MOT20-03`** (held-out) | **M5 Frozen Discrete** (unmodified defaults, `sr=5`) | 481 | 130.35 | **93.83** | **15.79** | **36.56** | **28.05%** | **0.6726** | **0.6404** | **0.5297** | **0.6180** | **0.4111** | **687** | 142.83 | 10.96 | **950 / 697** | 29.11s (16.5) |

### 1B. Production Cadence (`sample_rate = 3`) & All 3 Counting Modes Across MOT20 & PETS2009 Control

| Sequence | Mode (`sr = 3`) | Eval Frames | Mean GT | Mean Pred | Count MAE | RMSE | WAPE (%) | Bias | Det Recall | AP@50 | TE MOTA | TE IDF1 | TE HOTA | IDSW | IDSW/100f | IDSW/1k GT | Unique IDs (Pred/GT) | Infer Wall (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MOT20-01`** (dev) | `discrete_tracking` | 143 | 46.27 | 31.94 | 14.34 | 14.74 | 30.98% | -14.34 | 0.6406 | 0.6149 | 0.4835 | 0.5801 | 0.4551 | 140 | 97.90 | 21.16 | 107 / 74 | 7.75s (18.5) |
| **`MOT20-01`** (dev) | `hybrid` | 143 | 46.27 | **39.27** | **7.29** | **8.45** | **15.76%** | **-7.00** | 0.6406 | 0.6149 | 0.4835 | 0.5801 | 0.4551 | 140 | 97.90 | 21.16 | 107 / 74 | 25.54s (5.6) |
| **`MOT20-01`** (dev) | `standalone_density` | 143 | 46.27 | 39.26 | 7.30 | 8.47 | 15.77% | -7.01 | — | — | — | — | — | — | — | — | 0 / 74 | 24.07s (5.9) |
| **`MOT20-02`** (held-out) | `discrete_tracking` | 928 | 55.60 | 35.36 | 20.29 | 25.41 | 36.50% | -20.24 | 0.5919 | 0.5648 | 0.4559 | 0.4979 | 0.3855 | 615 | 66.27 | 11.92 | 508 / 270 | 45.41s (20.4) |
| **`MOT20-02`** (held-out) | `hybrid` | 928 | 55.60 | **42.90** | **12.76** | **14.82** | **22.94%** | **-12.70** | 0.5919 | 0.5648 | 0.4559 | 0.4979 | 0.3855 | 615 | 66.27 | 11.92 | 508 / 270 | 179.76s (5.2) |
| **`MOT20-02`** (held-out) | `standalone_density` | 928 | 55.60 | 42.04 | 13.56 | 15.36 | 24.39% | -13.56 | — | — | — | — | — | — | — | — | 0 / 270 | 144.46s (6.4) |
| **`MOT20-03`** (held-out) | `discrete_tracking` | 802 | 130.40 | **98.40** | **32.05** | **38.93** | **24.58%** | **-32.00** | 0.6735 | 0.6404 | 0.5396 | 0.6279 | 0.4217 | 923 | 115.09 | 8.83 | 1069 / 698 | 47.87s (16.8) |
| **`MOT20-03`** (held-out) | `hybrid` *(safe fallback)* | 802 | 130.40 | **98.40** | **32.05** | **38.93** | **24.58%** | **-32.00** | 0.6735 | 0.6404 | 0.5396 | 0.6279 | 0.4217 | 923 | 115.09 | 8.83 | 1069 / 698 | 158.86s (5.0) |
| **`MOT20-03`** (held-out) | `standalone_density` | 802 | 130.40 | 56.49 | 73.91 | 79.57 | 56.68% | -73.91 | — | — | — | — | — | — | — | — | 0 / 698 | 115.12s (7.0) |
| **`PETS09 S2.L1`** (`35f` clip) | `discrete_tracking` | 12 | 3.92 | **3.50** | **0.58** | **0.87** | **14.89%** | **-0.42** | 0.9362 | 0.8679 | 0.5532 | 0.7191 | 0.4898 | 4 | — | — | 6 / 5 | 1.13s (10.6) |
| **`PETS09 S2.L1`** (`35f` clip) | `hybrid` *(gated clean)* | 12 | 3.92 | **3.50** | **0.58** | **0.87** | **14.89%** | **-0.42** | 0.9362 | 0.8679 | 0.5532 | 0.7191 | 0.4898 | 4 | — | — | 6 / 5 | 1.89s (6.3) |
| **`PETS09 S2.L1`** (`35f` clip) | `standalone_density` | 12 | 3.92 | 11.02 | 7.11 | 7.14 | 181.47% | +7.11 | — | — | — | — | — | — | — | — | 0 / 5 | 1.36s (8.8) |
| **`PETS09 S2.L1`** (`795f` full) | `discrete_tracking` | 265 | 5.62 | **5.38** | **0.53** | **0.84** | **9.46%** | **-0.24** | 0.9557 | 0.9160 | 0.6591 | 0.4853 | 0.4286 | 54 | — | — | 58 / 19 | 12.02s (22.0) |
| **`PETS09 S2.L1`** (`795f` full) | `hybrid` *(gated clean)* | 265 | 5.62 | **5.38** | **0.53** | **0.84** | **9.46%** | **-0.24** | 0.9557 | 0.9160 | 0.6591 | 0.4853 | 0.4286 | 54 | — | — | 58 / 19 | 41.85s (6.3) |
| **`PETS09 S2.L1`** (`795f` full) | `standalone_density` | 265 | 5.62 | 12.52 | 6.90 | 6.97 | 122.71% | +6.90 | — | — | — | — | — | — | — | — | 0 / 19 | 31.84s (8.3) |

**Key Domain Generalization Findings (`hybrid` vs `standalone_density`):**
- On extreme oblique ultra-dense `MOT20-03` (`130.4` GT/f), standalone ShanghaiTech CSRNet severely undercounted (`56.49`, `MAE = 73.91`, `WAPE = 56.68%`), whereas gated `hybrid` retained the superior `98.40` BoT-SORT count (`MAE = 32.05`) without dragging tracking accuracy down.
- Conversely, on sparse `PETS2009 S2.L1` (`5.62` GT/f), `standalone_density` hallucinated `+122.71%` excess heads (`12.52`), whereas gated `hybrid` cleanly suppressed the density branch and matched `discrete_tracking` identically (`5.38`, `MAE = 0.532`, `WAPE = 9.46%`).

---

## 2. Phase B — Detector Architecture, Resolution, Threshold & SAHI Ablations (`MOT20-01`, `sr=5`)

| Config | Model | `imgsz` | `conf` | `nms_iou` | `min_vis` | Precision | Recall | F1 | AP@50 | Raw MAE | Det ms/f | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline M4 | `yolov8n.pt` | 640 | 0.50 | 0.70 | 0.00 | 0.9922 | 0.2238 | 0.3652 | 0.2272 | 35.85 | 24.36 | 70.5 |
| `yolov8n_sz1280_c15` | `yolov8n.pt` | 1280 | 0.15 | 0.70 | 0.00 | — | — | — | — | 9.78 | — | 159.8 |
| `yolov8s_sz1280_c15_iou60` | `yolov8s.pt` | 1280 | 0.15 | 0.60 | 0.00 | 0.8299 | 0.5932 | 0.6919 | 0.5747 | 11.84 | 27.8 | 352.3 |
| `yolov8m_sz1280_c15_iou60` | `yolov8m.pt` | 1280 | 0.15 | 0.60 | 0.00 | — | — | — | — | 14.98 | — | 585.2 |
| `yolov8l_sz1280_c15_iou60` | `yolov8l.pt` | 1280 | 0.15 | 0.60 | 0.00 | — | — | — | — | 15.91 | — | 741.0 |
| `yolov8x_sz1280_c15_iou60` | `yolov8x.pt` | 1280 | 0.15 | 0.60 | 0.00 | — | — | — | — | 14.01 | — | 1020.5 |
| `yolov9c_sz1280_c15_iou60` | `yolov9c.pt` | 1280 | 0.15 | 0.60 | 0.00 | 0.8960 | 0.5671 | 0.6946 | 0.5505 | 15.74 | 55.89 | 698.6 |
| `sahi_yolov8s_960x960_c25` | `yolov8s.pt` | SAHI | 0.25 | 0.70 | 0.00 | 0.8509 | 0.5530 | 0.6703 | 0.5301 | 14.98 | 92.10 | 304.9 |
| `yolov8s_sz1600_c15_iou65` | `yolov8s.pt` | 1600 | 0.15 | 0.65 | 0.00 | 0.7849 | 0.6205 | 0.6931 | 0.5985 | 8.09 | 41.99 | 302.3 |
| `yolov8s_sz1920_c15_iou65` | `yolov8s.pt` | 1920 | 0.15 | 0.65 | 0.00 | 0.7681 | 0.6396 | 0.6980 | 0.6092 | 6.33 | 42.85 | 441.8 |
| `yolov8s_sz1920_c10_iou65` | `yolov8s.pt` | 1920 | 0.10 | 0.65 | 0.00 | 0.7165 | 0.6652 | 0.6899 | 0.6313 | 3.33 | 42.09 | 485.6 |
| Visibility breakdown (`vis >= 0.25`) | `yolov8s.pt` | 1280 | 0.15 | 0.65 | 0.25 | 0.8073 | **0.8042** | 0.8057 | 0.7775 | 4.86 | 25.38 | 219.9 |
| Visibility breakdown (`vis >= 0.50`) | `yolov8s.pt` | 1280 | 0.15 | 0.65 | 0.50 | 0.7684 | **0.8994** | 0.8288 | 0.8685 | 13.67 | 26.05 | 264.5 |
| Visibility breakdown (`vis >= 0.25`) | `yolov8s.pt` | 1920 | 0.15 | 0.65 | 0.25 | 0.7467 | **0.8552** | 0.7973 | 0.8217 | 10.13 | 41.78 | 485.2 |

**Selection Decision:** Direct `yolov8s.pt` @ `imgsz=1600`, `conf=0.12`, `nms_iou=0.65` outperformed SAHI (`92.1 ms/f`, F1 `0.6703`) in both speed and AP@50, and outperformed larger COCO `yolov8m/l/x` checkpoints that suffered steeper confidence degradation on dense small pedestrians while using `2–3×` more VRAM. Note that on non-heavily-occluded pedestrians (`visibility >= 0.25`), recall reaches `80.4–85.5%`.

---

## 3. Phase C — Tracker Architecture & Sampling Rate Ablations (`MOT20-01`)

| Tracker | Detector Config | `sample_rate` | Raw MAE | Trk MAE | TE MOTA | TE IDF1 | TE HOTA | IDSW | Frag | Unique IDs (Pred/GT) | Elapsed (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iou_basic` (`ByteTracker`) | `yolov8s@1600 c=0.15` | 5 | 8.09 | 8.09 | 0.3373 | 0.4051 | 0.3662 | 456 (490) | 323 | **773 / 74** | 4.44s (19.4) |
| `two_stage_bytetrack` (`h=0.22 n=0.15 m=0.85`) | `yolov8s@1600 c=0.12` | 5 | 6.17 | 18.05 | 0.4141 | 0.4952 | 0.3889 | 151 | 216 | 111 / 74 | 4.15s (20.7) |
| `two_stage_bytetrack` (`h=0.22 n=0.15 m=0.85`) | `yolov8s@1600 c=0.12` | 3 | 5.59 | 15.82 | 0.4608 | 0.5487 | 0.4238 | 142 | 285 | 121 / 74 | 6.96s (20.5) |
| `two_stage_bytetrack` (`h=0.22 n=0.15 m=0.85`) | `yolov8s@1600 c=0.12` | 1 | 5.78 | 13.40 | 0.4821 | 0.5255 | 0.4268 | 177 | 498 | 171 / 74 | 21.45s (20.0) |
| `BoTSORT` (`h=0.20 n=0.20 b=45 m=0.85`) | `yolov8s@1280 c=0.12` | 3 | 8.98 | 17.76 | 0.4602 | 0.5345 | 0.4277 | 164 | 251 | 113 / 74 | 6.76s (21.2) |
| `BoTSORT` (`h=0.20 n=0.20 b=45 m=0.85`) | `yolov8s@1600 c=0.12` | 5 | 6.17 | 17.52 | 0.4463 | 0.5158 | 0.4068 | 179 | 210 | 102 / 74 | 4.05s (21.2) |
| **`BoTSORT` (`h=0.20 n=0.20 b=45 m=0.85`)** | **`yolov8s@1600 c=0.12`** | **3** | **5.59** | **15.34** | **0.4810** | **0.5768** | **0.4514** | **165** | **269** | **112 / 74** | **7.40s (19.3)** |
| `BoTSORT` (`h=0.20 n=0.20 b=45 m=0.85`) | `yolov8s@1600 c=0.12` | 2 | 5.73 | 14.08 | 0.4965 | 0.5665 | 0.4518 | 186 | 334 | 119 / 74 | 11.10s (19.4) |
| `BoTSORT` (`h=0.20 n=0.20 b=45 m=0.85`) | `yolov8s@1920 c=0.12` | 3 | 4.32 | 13.43 | 0.4903 | 0.5859 | 0.4537 | 189 | 305 | 120 / 74 | 8.30s (17.2) |

*(Final frozen `BoTSORT` configuration: `track_high_thresh=0.16, track_low_thresh=0.10, new_track_thresh=0.14, track_buffer=45, match_thresh=0.88, fuse_score=False, gmc_method="none"`, scoring `MAE = 14.34, TE MOTA = 0.4835, TE IDF1 = 0.5801, TE HOTA = 0.4551, IDSW = 140, uIDs = 107 / 74` at `sr=3` in `7.75s` detection+tracking.)*

### 3B. Detector-to-Tracker Attrition Dissection & BoT-SORT Ablation (`MOT20-01`, `sr=3`)

Dissecting `h=0.20, n=0.20, m=0.85, fuse_score=True` (`143` frames, `6,617` GT boxes) showed raw detections (`5,859` = `40.97/f`) dropped to `4,423` (`30.93/f`) activated output tracks due to `786` (`5.50/f`) in `[0.12, 0.20)` rejected by `new_track_thresh=0.20`, `775` (`5.42/f`) held unconfirmed, and `1,459` (`10.20/f`) in `lost_stracks` (Frame 0: `raw=30 -> out=23`):

| Ablation (`MOT20-01`, `sr=3`) | Params (`h / n / m / fuse`) | Trk Mean | Trk MAE | WAPE (%) | Precision | Recall | TE MOTA | TE IDF1 | TE HOTA | IDSW | Unique IDs | Wall (s) | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cur_h20_n20_fuseT` | `0.20 / 0.20 / 0.85 / True` | 30.93 | 15.34 | 33.16% | 0.8923 | 0.5696 | 0.4810 | 0.5768 | 0.4514 | 138 | 112 | 7.08s | Baseline BoT-SORT |
| `abl_h18_n15_fuseT` | `0.18 / 0.15 / 0.85 / True` | 31.01 | 15.27 | 32.99% | 0.8918 | 0.5703 | 0.4816 | 0.5774 | 0.4532 | 136 | 112 | 6.97s | Marginal gain |
| `abl_h15_n12_fuseT` | `0.15 / 0.12 / 0.85 / True` | 30.71 | 15.57 | 33.64% | 0.8978 | 0.5694 | 0.4851 | 0.5745 | 0.4505 | 136 | 118 | 6.63s | More frag (`224`) |
| `abl_h16_n14_fuseF` | `0.16 / 0.14 / 0.85 / False` | 30.76 | 15.52 | 33.53% | 0.8975 | 0.5702 | 0.4851 | 0.5739 | 0.4506 | 139 | 116 | 6.59s | Fewer IDs at `m=0.88` |
| `abl_h14_n12_fuseF_m88` | `0.14 / 0.12 / 0.88 / False` | 32.13 | 14.15 | 30.57% | 0.8796 | 0.5830 | 0.4828 | 0.5786 | 0.4551 | 136 | 110 | 6.46s | **Rejected** (`FP 455 -> 528`) |
| **`h16_n14_fuseF_m88` (Frozen)** | **`0.16 / 0.14 / 0.88 / False`** | **31.94** | **14.34** | **30.98%** | **0.8830** | **0.5815** | **0.4835** | **0.5801** | **0.4551** | **140** | **107** | **7.75s** | **Selected & Frozen** |

---

## 4. Phase D — CSRNet Resolution Sweep & Counting Mode Verification

### CSRNet Target Resolution Sweep (`MOT20-01`, `sr=5`)

| `target_resolution` | Mean Pred | Mean GT | MAE | RMSE | WAPE (%) | Bias | Latency (ms/f) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(640, 360)` (M4 default) | 32.89 | 46.30 | 13.70 | 15.04 | 29.59% | -13.41 | 55.85 |
| `(960, 540)` | 37.14 | 46.30 | 9.33 | 10.43 | 20.14% | -9.17 | 89.98 |
| **`(1280, 720)` (M5 default)** | **39.21** | **46.30** | **7.45** | **8.62** | **16.09%** | **-7.09** | **135.35** |
| `None` (`1920×1080` native) | 43.82 | 46.30 | 5.27 | 5.80 | 11.39% | -2.49 | 244.28 |
| Blank black frame (`(1280, 720)`) | 2.63 | 0.00 | 2.63 | — | — | +2.63 | — |

### Sparse Control Verification (`pets09_s2l1_real_sample.mp4`, 35 frames @ 7.0 FPS, `sr=3`)
- Both `discrete_tracking` (`1.09s`) and `hybrid` (`2.61s`) returned **identical** outputs on `12` sampled frames (`0.0s .. 4.714s`, `6` cumulative IDs, `mean_track_count = 4.5`, `mean_hybrid_count = 2.417`), confirming gated hybrid blending introduces zero empty/sparse background bias.

---

## 5. Live Full-Stack & Browser Acceptance (`http://127.0.0.1:8000`)

End-to-end submission and 8-scenario live Chrome browser QA against the built FastAPI + React production server (`http://127.0.0.1:8000`) verified all core workflows with **0 console errors and 0 unexpected HTTP failures**:
- **Persisted M5 `MOT20-01.mp4` audit (`66155eaf-e35e-48bc-9f2f-3f1e03589988`, `discrete_tracking`):** `143` frames (`17.04s` span, `effective_fps=8.3333`), `mean_pred_count = 31.76`, `MAE = 14.52`, `unique_pred_identities = 117`, TrackEval on exported `predictions_mot.txt`: `MOTA = 0.4841, IDF1 = 0.5652, HOTA = 0.4478, TP = 3,836`.
- **8-Scenario Browser Closure Matrix:**
  1. `/`, `/models` hardware/artifact diagnostics (`CUDA 12.8`, RTX 5050 `sm_120`, `4/4` local artifacts).
  2. Upload error rejection (`invalid_file.txt` client block; `corrupt_fake_video.mp4` clean FFprobe failure state).
  3. Sparse real scene `pets09_s2l1_real_sample.mp4` (`discrete_tracking`, job `2ae815b3...`, Peak `3`, `6` IDs, `CALIBRATION_REQUIRED` gating, `Explain Evidence`, `<video>` scrubbing, CSV/JSON/MOT `200 OK`).
  4. Sequential `mot20_01_sample_60f.mp4` in `hybrid` (`b9609ddf...`, `DENSITY_ASSISTED_HYBRID`, Peak `38`, CSRNet `37.7`, MOT `26,240 B`).
  5. Sequential `mot20_01_sample_60f.mp4` in `standalone_density` (`e78d0db6...`, `STANDALONE_DENSITY`, Peak `38`).
  6. Sequential held-out `mot20_02_sample_150f.mp4` (`hybrid`, `4facd76c...`, Peak `37`, CSRNet `34.6`, `60` IDs, H.264 playback).
  7. Mid-flight job cancellation on `MOT20-01.mp4` (`a15dd5ea...`, `DELETE /jobs/{id}` -> `cancelled`).
  8. Pre-M5 M4 legacy job `?job_id=0d66b091-b940-4c00-85bf-1cad258f51fd` cleanly rendering `LEGACY PRE-M5 RECORD (LIMITED PROVENANCE)` and `MOT Export Unavailable` (zero `404` fetches).

---

## 6. End-to-End Runtime, Memory & CPU Fallback Profiling (`MOT20-01.mp4`)

Full `CrowdFlowPipeline.run()` profiling (including annotated video rendering & FFmpeg libx264 H.264 transcoding, `17.16s` clip, `143` sampled frames @ `sr=3`):

| Run | Mode | Elapsed (s) | Realtime Factor | E2E FPS | RSS Start -> End (MB) | RSS Delta (MB) | Peak GPU VRAM (MB) |
|---|---|---:|---:|---:|---|---:|---:|
| `m5_discrete_cold` | `discrete_tracking` | 37.454 | 0.458x | 3.818 | 742.93 -> 1543.43 | +800.50 | 302.32 |
| `m5_discrete_warm` | `discrete_tracking` | 38.308 | 0.448x | 3.733 | 1537.52 -> 1570.78 | +33.26 | 345.51 |
| `m5_hybrid_warm` | `hybrid` | 56.792 | 0.302x | 2.518 | 1564.84 -> 1695.02 | +130.18 | 1139.48 |
| `m5_standalone_density_warm` | `standalone_density` | 58.841 | 0.292x | 2.430 | 1689.09 -> 1695.75 | +6.66 | 1183.89 |

- **Post-GC Memory Stability:** `1689.82 MB` RSS after GC + `torch.cuda.empty_cache()` across all 4 sequential runs (no leak).
- **CPU Fallback Latency:** `Yolov8Detector(model_path="yolov8s.pt", imgsz=1600, device="cpu")` averaged `316.1 ms/frame` (`3.164 fps`, `~8.5×` slower than RTX 5050 GPU detection at `37.36 ms/frame`).
