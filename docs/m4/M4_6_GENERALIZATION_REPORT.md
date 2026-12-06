# M4.6 Multi-Scene Generalization & Domain Shift Report

**Experiment ID:** `EXP-M4-6-GENERALIZATION-001`  
**Artifact:** [`data/experiments/m4/m4_6_generalization.json`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/experiments/m4/m4_6_generalization.json)  
**Hardware / Device:** CPU (`yolov8n.pt`, `imgsz=1280`, `conf=0.20`, `batch_size=16`, `TwoStageByteTracker(high=0.30, low=0.10, new=0.30, grace=2)`)  
**Date:** 2026-11-29  

> **Metric Clarification:** `HOTA_50` is single-threshold `sqrt(DetA_50 * AssA_50)` at IoU `0.50`, not official TrackEval multi-threshold HOTA (`0.05..0.95`).

---

## 1. Split Classification & Availability Matrix

Pursuant to [`M4_DATASET_REGISTER.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/docs/m4/M4_DATASET_REGISTER.md), no external cross-dataset archives were synthesized or substituted. All available local sequences were partitioned by explicit holdout semantics:

| Sequence / Dataset | Split Classification | Scene Characteristics | Execution Status |
| --- | --- | --- | --- |
| `PETS09-S2L1` (`401-795`) | **Temporal Holdout (Same Camera)** | Outdoor sparse calibrated campus (`768x576`, `7 FPS`, `Mean GT 5.71`) | **EVALUATED (395f)** |
| `MOT20-01` (`1-429`) | **In-Domain Tuning Corridor** | Indoor medium-dense corridor (`1920x1080`, `25 FPS`, `Mean GT 38.44`) | **EVALUATED (429f)** |
| `MOT20-02` (`1-500`) | **M3 Regression Benchmark (Ingress)** | Indoor dense hall ingress (`1920x1080`, `25 FPS`, `Mean GT 33.92`) | **EVALUATED (500f)** |
| `MOT20-02` (`1501-2000`) | **Temporal Peak Density Shift** | Indoor extreme peak density (`1920x1080`, `25 FPS`, `Mean GT 56.62`) | **EVALUATED (500f)** |
| `town_centre` | Dataset Holdout (Calibrated Street) | Outdoor high-street `1080p` calibrated | **`NOT_RUN` (Archive not downloaded)** |
| `mall` | Dataset Holdout (Perspective Count) | Indoor shopping mall (`2,000f`, head points) | **`NOT_RUN` (Archive not downloaded)** |
| `mot17` (`04`, `09`) | Sequence Holdout (Indoor/Outdoor) | Multi-view Surveillance HD | **`NOT_RUN` (Archive not downloaded)** |
| `shanghaitech_part_b` | Dataset Holdout (Static Crowd) | Dense street head points (`716` images) | **`NOT_RUN` (Archive not downloaded)** |
| `MOT20-03` & `MOT20-05` | Environment / Night Glare Holdouts | Outdoor street & night scenes | **`NOT_RUN` (Only MOT20-01/02 locally extracted)** |

---

## 2. Empirical Generalization & Regime-Shift Results

| Metric | `PETS09-S2L1` (`401-795`, Sparse Temporal Holdout) | `MOT20-01` (`1-429`, Dense Tuning) | `MOT20-02` (`1-500`, Dense Ingress) | `MOT20-02` (`1501-2000`, Extreme Peak Shift) |
| --- | ---: | ---: | ---: | ---: |
| Mean GT Pedestrians/Frame | 5.71 | 38.44 | 33.92 | **56.62** |
| Detection Precision | 0.8459 | 0.8158 | 0.8404 | 0.8681 |
| Detection Recall | **0.9472** | 0.6340 | 0.6974 | **0.4579** (`-23.95%` vs Ingress) |
| Detection AP@0.50 | **0.9103** | 0.6157 | 0.6669 | **0.4408** (`-22.61%` vs Ingress) |
| MOTA | **0.8483** | 0.5087 | 0.5860 | **0.3916** (`-19.44%`) |
| IDF1 | **0.8780** | 0.5384 | 0.5287 | 0.4763 |
| `HOTA_50` | **0.8430** | 0.5406 | 0.5480 | 0.4746 |
| ID Switches | 12 | 216 | 150 | 185 |
| Strict Track (`grace=2`) Count MAE | 0.359 | 9.368 | 4.596 | 25.352 |
| Strict Track Signed Bias | +0.289 | -9.368 | -4.524 | -25.352 |
| Hybrid Count MAE | 0.433 | 9.023 | 4.404 | **25.084** (`MAPE 44.33%`) |
| Hybrid Pearson $r$ | **0.9338** | 0.7480 | 0.4435 | 0.6916 |
| CPU FPS (`batch=16`) | 6.66 | 8.53 | 9.11 | 8.47 |

---

## 3. Domain-Shift & Saturation Failure Analysis

1. **Detection Saturation Envelope (`MOT20-02` Ingress vs. Peak):**
   - When crowd size escalated +67% from `33.92` (`1-500`) to `56.62` (`1501-2000`) within the **exact same camera view**, pretrained COCO `yolov8n.pt` hit an occlusion saturation ceiling at `~31.5` predicted boxes (`Mean Pred = 31.54` vs `29.60` at Ingress).
   - Consequently, Recall dropped from `0.6974` to `0.4579`, AP@0.50 dropped from `0.6669` to `0.4408`, MOTA fell from `0.5860` to `0.3916`, and Hybrid Count MAE exploded from `4.404` to `25.084` (`-25.084` Bias).
2. **Sparse Overcounting Sensitivity Re-Confirmed on Temporal Holdout:**
   - On `PETS09-S2L1_401_795`, `TwoStageByteTracker(grace=2)` alone reached `0.359` MAE with `+0.289` positive Bias (exceeding the `+0.20` sparse threshold from `M4_EXPERIMENT_PROTOCOL.md`), whereas M4.3 showed `grace=0` holds `Bias = +0.070` (`MAE = 0.319`). This validates the M4.3 design choice of gating orphan/grace recovery strictly on `bbox_coverage_proxy >= 0.10`.
3. **Cross-Dataset Generalization Gap (Honest Verdict):**
   - Only intra-sequence temporal holdout (`PETS09-S2L1 401-795`), extreme density regime shift (`MOT20-02 1501-2000`), and sequence comparison (`MOT20-01` vs `MOT20-02`) could execute against real pixels on disk.
   - True unseen cross-camera / cross-dataset generalization remains **`NOT_RUN`** for `MOT17`, `Oxford Town Centre`, `Mall`, `ShanghaiTech Part B`, `MOT20-03`, and `MOT20-05` until those official archives are downloaded into `data/raw/`.
