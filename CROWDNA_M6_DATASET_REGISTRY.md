# CrowdDNA M6 — Dataset Registry & Partitioning Protocol

**Registry Source:** [`crowdflow_dna/benchmark/dataset_registry.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/dataset_registry.py) (`data/manifests/m6_dataset_registry.json`, outside Git).

---

## 1. Anti-Leakage Partitioning Policy

To eliminate temporal autocorrelation leakage across consecutive video frames:
- **Split Unit:** Partition strictly by **independent video sequence / experiment / scenario seed**, never by random frame shuffling.
- **Development (`dev`):** `MOT20-01` (indoor transit concourse) + Controlled Physics Scenarios (`14` types, seeds `101, 102`, `SPLIT_PHYSICS["dev"]`).
- **Validation (`val`):** `MOT20-02` (outdoor ingress), `PETS2009 S2.L2` (moderate qualitative check) + Controlled Scenarios (`14` types, seeds `201, 202`, `SPLIT_PHYSICS["val"]`).
- **Held-Out (`held_out`):** `MOT20-03` (nighttime extreme oblique), `MOT20-05` (bidirectional dense street), `Mall Dataset` (counting reference) + Controlled Scenarios (`14` types, seeds `301, 302, 303`, `SPLIT_PHYSICS["held_out"]`).
- **Calibration Reference (`calibration_ref`):** `PETS2009 S2.L1 View_001` (4 surveyed fit GCPs vs 4,472 disjoint Tsai camera-model-derived 3D foot checkpoints across 795 frames).

---

## 2. Dataset Inventory, Licensing & Suitability Matrix

### 2A. Locally Verified Datasets (Inspected on Disk)

| Dataset | Partition | Citation / URL | License | Format & Spec | Spatial Calibration | Suitable Evaluations | Unsupported Claims |
|---|---|---|---|---|---|---|---|
| **`MOT20-01`** | `dev` | Dendorfer et al. (2020), `arXiv:2003.09003`, `https://motchallenge.net/data/MOT20/` | CC BY-NC-SA 3.0 | 429f, `1920x1080`, `25 FPS`, 9-col GT | None (Mode A `px`) | Count, 2D occupancy (sum vs union), `px/s`, `1 - Phi`, counterflow, error propagation | Physical $\text{ped/m}^2$, `m/s`, safety/panic labels |
| **`MOT20-02`** | `val` | Dendorfer et al. (2020) | CC BY-NC-SA 3.0 | 2,782f, `1920x1080`, `25 FPS`, 9-col GT | None (Mode A) | Same trajectory proxies on outdoor plaza ingress | Same + unverified bottleneck onset |
| **`MOT20-03`** | `held_out` | Dendorfer et al. (2020) | CC BY-NC-SA 3.0 | 2,405f, `1173x880`, `25 FPS`, 9-col GT | None (Mode A, steep oblique) | Extreme nighttime occlusion & recall ceilings | Close-range kinematic behavior on unboxed heads |
| **`MOT20-05`** | `held_out` | Dendorfer et al. (2020) | CC BY-NC-SA 3.0 | 3,315f, `1654x1080`, `25 FPS`, 9-col GT | None (Mode A) | Overlap inflation audit (`sum` vs `union`), bidirectional polar disorder false-alert analysis | Physical speed/density, crush labels |
| **`PETS2009 S2.L1 View_001`** | `calibration_ref` | Ferryman & Shahrokni (2009), DOI `10.1109/PETS-WINTER.2009.5399556` | Univ. of Reading Academic | 795f, `768x576`, `7 FPS`, 10-col 3D GT + `View_001.xml` | **YES** (3D ground $X_w, Y_w$ in meters + Tsai camera XML) | Mode B DLT held-out checkpoint error, calibrated speed (`m/s`), sparse control | Dense congestion, bottlenecks, flow breakdown |
| **`PETS2009 S2.L2 View_001`** | `val` (qualitative) | Ferryman & Shahrokni (2009) | Univ. of Reading Academic | 436f, `768x576`, `7 FPS`, `det.txt` (no local `gt.txt`) | Shares `View_001.xml` geometry | Moderate crossing crowd UI walkthroughs | Quantitative GT scoring (local `gt.txt` absent) |
| **`Mall Dataset`** | `held_out` | Chen et al. (BMVC 2012), CUHK | Academic Research Only | 2,000f, `640x480`, `~2 FPS`, `mall_gt.mat` | Perspective ROI mask only | Frame headcount WAPE (mean `31.16` heads) | Velocity, trajectories, counterflow, disorder (no track IDs) |
| **`CrowdDNA M6 Scenarios`** | `dev` / `val` / `held_out` | Deterministic physics suite (`scenarios.py`) | Repository MIT | 9 scenarios × multi-seed trajectories | Exact synthetic scale by construction | Mathematical & behavioural condition verification | Optical occlusion, real human behavior |

### 2B. External Literature Datasets (Documented Reference Coverage)

| Dataset | Citation & Source | License | Calibration | Suitability & Why Not Downloaded Unnecessarily |
|---|---|---|---|---|
| **`MOT17`** | Milan et al. (2016), `arXiv:1603.00831` | CC BY-NC-SA 3.0 | Uncalibrated (mixed moving cameras) | Static-camera velocity proxies break on moving-camera sequences; MOT20 + PETS2009 already cover static CCTV benchmarks locally (`~5.5 GB` skipped). |
| **`ETH / UCY`** | Pellegrini et al. (ICCV 2009, `10.1109/ICCV.2009.5459260`); Lerner et al. (CGF 2007, `10.1111/j.1467-8659.2007.01089.x`) | Academic Research | Author homographies $H$ (`obsmat.txt`) | Overhead/oblique trajectory points (no bounding boxes in GT); ideal future external metric trajectory extension. |
| **`FZ Jülich Archive`** | Boltes, Holl & Seyfried (`https://ped.fz-juelich.de/da/`, DOI `10.34735/ped.da`) | CC BY 4.0 (per experiment) | Photogrammetric overhead meters | Gold-standard bottleneck & fundamental-diagram lab trajectories; overhead laboratory views differ visually from CCTV detector domain. |
| **`UMN Unusual Crowd`** | Mehran, Oyama & Shah (CVPR 2009, `10.1109/CVPR.2009.5206641`) | Univ. of Minnesota Academic | Uncalibrated | Acted radial dispersion clips (`Normal/Abnormal` binary labels only, no bbox tracks). |
| **`ShanghaiTech / WorldExpo'10 / NWPU / UCSD / UCF`** | Zhang et al. (CVPR 2016, `10.1109/CVPR.2016.70`), etc. | Academic Research | Perspective ROI in WorldExpo'10 only | Still images (`ShanghaiTech`, `NWPU`, `UCF-QNRF`) cannot evaluate any temporal or velocity indicator; excluded from behavioural validation. |

---

## 3. Reproducible Preparation & CLI Verification

External media archives (`data/raw/`, `data/jobs/`, `MOT20`) and generated videos remain strictly outside Git via `.gitignore`. Reproduce the verified dataset registry manifest locally with:

```powershell
python -m crowdflow_dna.benchmark.scientific_cli run-all
```

This writes `data/manifests/m6_dataset_registry.json` (verifying `local_exists` for every path) alongside the lightweight tracked summary manifest [`crowdflow_dna/benchmark/manifests/m6_validation_summary.json`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/manifests/m6_validation_summary.json).
