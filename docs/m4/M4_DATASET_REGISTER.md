# CrowdDNA Milestone M4 — Dataset Register & Provenance Specification

**Document ID:** `M4-DATASET-REGISTER-002` (Revised Post-Audit)  
**Date:** November 16, 2026  
**Status:** Approved Specification  
**Workspace:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  

---

## 1. Master Dataset Matrix

| Dataset Identifier | Canonical Source URL | License Type | Modality | Sequences in Corpus | Total Frames | Resolution | FPS | Camera Perspective | Physical Calibration Available |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`pets2009`** | `http://www.cvg.reading.ac.uk/PETS2009/a.html` | U. Reading Academic | Video / BBox / World | 3 (S2L1, S2L2, S2L3) | 1,471 | 768x576 | 7.0 | Outdoor campus concourse, 8 cameras | **YES (3D Metric $[K\|R\|t]$)** |
| **`mot20`** | `https://motchallenge.net/data/MOT20/` | CC BY-NC-SA 3.0 | Video / BBox / ID | 4 (01, 02, 03, 05) | 6,649 | 1920x1080 | 25.0 | Indoor exhibition hall & night street | **NO (Image-Space Only)** |
| **`mot17`** | `https://motchallenge.net/data/MOT17/` | CC BY-NC-SA 3.0 | Video / BBox / ID | 2 (04, 09) | 1,575 | Varied HD | 30.0 | Elevated plaza (04) & street crossing (09)| **NO (Image-Space Only)** |
| **`town_centre`**| `https://www.robots.ox.ac.uk/ActiveVision/` | Academic Research | Video / BBox / Traj | 1 | 2,200 | 1920x1080 | 25.0 | Outdoor high-street shopping corridor | **YES (3D Metric $[K\|R\|t]$)** |
| **`mall`** | `https://homepages.inf.ed.ac.uk/rbf/CCAL/` | Academic Research | Video / Head Point | 1 | 2,000 | 640x480 | <2.0 | Indoor shopping mall overhead CCTV | **NO (Perspective Map Only)**|
| **`shanghaitech`**| `https://github.com/desenzhou/ShanghaiTechDataset` | Academic Research | Static Images / Head Point| 716 | 716 | 768x1024 | N/A | Metropolitan pedestrian street | **NO (Image-Space Only)** |

---

## 2. Modality & Metric Boundaries

To maintain scientific integrity, evaluation metrics are strictly partitioned by annotation modality:

1. **Bounding-Box Modality (`PETS2009`, `MOT20`, `MOT17`, `Town Centre`):**
   - Ground truth includes `(x1, y1, x2, y2)` and `track_id`.
   - Permitted Metrics: AP@0.50, Precision, Recall, F1, CLEAR-MOT (MOTA, MOTP, IDSW, Frag), IDF1, `HOTA_50`.
2. **Point-Annotated Modality (`Mall`, `ShanghaiTech Part B`):**
   - Ground truth contains only head center points `(u, v)` without bounding box dimensions.
   - Bounding-box IoU cannot be calculated.
   - Permitted Metrics: Continuous Scalar Count MAE, RMSE, Signed Bias, Pearson $r$, and perspective-scaled radius Hungarian matching.
3. **Calibration Boundaries:**
   - **Full 3D Metric Calibration (`PETS2009`, `Town Centre`):** Camera projection matrix $[K | R | t]$ allows ground plane projection $(Z_w = 0)$ to compute physical density in $\text{ped/m}^2$ and speed in $\text{m/s}$.
   - **Perspective Map Only (`Mall`):** Provides expected pedestrian pixel height as a function of vertical coordinate. Supports perspective-weighted counting, but **cannot** compute square-meter physical density.
   - **Uncalibrated (`MOT20`, `MOT17`, `ShanghaiTech`):** Strictly restricted to image-space proxies (`density_mode: IMAGE_PROXY`, bounding-box coverage ratio $\sigma_r$).

---

## 3. Corrected Leak-Free Data Partitioning

Every split is explicitly categorized into its true methodological class:

```
[M4 Benchmark Corpus]
       │
       ├── 1. IN-DOMAIN TUNING (Hyperparameter calibration & filter tuning)
       │     ├── MOT20-01 (Frames 1–429) ── [Dense Corridor Tuning]
       │     ├── PETS09-S2L1 View 001 (Frames 1–400) ── [Temporal Half: Sparse Tracking Tuning]
       │     └── Mall Dataset (Frames 1–1,000) ── [Temporal Half: Counting Filter Calibration]
       │
       ├── 2. REGRESSION & COMPARATIVE BENCHMARKS (Direct comparison to frozen M3 baseline)
       │     ├── PETS09-S2L1 View 001 (Frames 401–795) ── [Temporal Holdout: M3 Sparse Regression Gate]
       │     └── MOT20-02 (Frames 1–500, Ingress) ── [Sequence Segment: M3 Dense Regression Benchmark]
       │
       ├── 3. INTRA-DATASET HOLDOUTS (Evaluates environmental & viewpoint variation within dataset families)
       │     ├── PETS09-S2L2 (Frames 1–436) ── [Sequence Holdout: Higher Density Campus Concourse]
       │     ├── PETS09-S2L1 Views 002–008 ── [Camera Holdout: Multi-View Perspective Invariance]
       │     ├── MOT17-04 (Frames 1–1,050) ── [Sequence Holdout: Elevated Night Plaza]
       │     ├── MOT17-09 (Frames 1–525) ── [Sequence Holdout: Ground-Level Street Crossing]
       │     └── Mall Dataset (Frames 1,001–1,500) ── [Temporal Holdout: Mid-Sequence Counting Validation]
       │
       └── 4. HELD-OUT TEST CORPUS (Blind zero-shot evaluation; zero tuning permitted)
             ├── Oxford Town Centre (Frames 1–2,200) ── [Dataset Holdout: Calibrated Street Corridor]
             ├── MOT20-03 (Frames 1–2,405) ── [Environment Holdout: Outdoor Shopping Street]
             ├── MOT20-05 (Frames 1–3,315) ── [Domain Shift Holdout: Outdoor Night Artificial Glare]
             ├── Mall Dataset (Frames 1,501–2,000) ── [Temporal Holdout: Long-Term CCTV Drift Test]
             └── ShanghaiTech Part B (Test Split, 316 images) ── [Dataset Holdout: Blind Static Counting]
```

---

## 4. Cryptographic Registry & Archive Hashes

In accordance with strict provenance governance, official SHA-256 hashes reflect actual locally verified archives. Because `PETS2009` and `MOT20` exist on disk only as extracted subsets under `data/raw/` (no original `.zip` archives on disk), and external M4 datasets are not yet downloaded locally, zero archive SHA-256 digests are fabricated:

- `pets2009`: `"UNVERIFIED_PENDING_ARCHIVE_HASH"` (`PARTIALLY_AVAILABLE` — extracted `S2_L1_View_001` 795f + `S2_L2_View_001` 436f under `data/raw/pets2009/`)
- `mot20`: `"UNVERIFIED_PENDING_ARCHIVE_HASH"` (`PARTIALLY_AVAILABLE` — extracted `MOT20-01` 429f + `MOT20-02` 2,782f under `data/raw/mot20/`)
- `mot17`: `"UNVERIFIED_PENDING_DOWNLOAD"` (Adapter + manifest implemented; archive not yet downloaded)
- `town_centre`: `"UNVERIFIED_PENDING_DOWNLOAD"` (Adapter + manifest implemented; archive not yet downloaded)
- `mall`: `"UNVERIFIED_PENDING_DOWNLOAD"` (Adapter + manifest implemented; archive not yet downloaded)
- `shanghaitech_part_b`: `"UNVERIFIED_PENDING_DOWNLOAD"` (Adapter + manifest implemented; archive not yet downloaded)
- `nygc`: `"UNVERIFIED_PENDING_DOWNLOAD"` (Adapter registered; external video not downloaded)

Zero raw media files shall be checked into Git. Sequence-level manifests are persisted under [`data/manifests/m4/`](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/data/manifests/m4).
