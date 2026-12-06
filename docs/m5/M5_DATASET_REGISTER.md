# CrowdDNA M5 — Official Dataset Register & Provenance Catalog

**Document Identifier:** `CROWDNA-M5-REG-001`  
**Milestone:** M5 Scientific Validation & Deployment Readiness  
**Status:** Certified Read-Only Catalog  
**Authority:** Principal Data Architect & Scientific Evaluation Lead  
**Audit Reference Commit:** `a55794114746f1366b456281db47735815a5368e`

---

## 1. Executive Summary & Legal Compliance

The CrowdDNA evaluation framework integrates benchmark datasets representing diverse crowd densities, camera viewpoints, optical challenges, and annotation granularities. In strict adherence to scientific reproducibility and academic licensing compliance, CrowdDNA establishes an explicit dataset provenance catalog.

All datasets are cataloged with official canonical sources, intellectual property licenses, physical calibration availability, native spatiotemporal characteristics, and local filesystem verification status.

---

## 2. Master Dataset Register

| Dataset Name | Source Canonical URL | License Type | Calibrated | Resolution | Native FPS | Total Sequences | Total Frames | Local Status | Annotation Types |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MOT20** | `https://motchallenge.net/data/MOT20/` | CC BY-NC-SA 3.0 | None | $1920 \times 1080$ | 25.0 | 8 (4 train, 4 test) | 13,414 | **PARTIALLY AVAILABLE** | `bbox`, `track_id` |
| **PETS 2009** | `http://www.cvg.reading.ac.uk/PETS2009/a.html` | Univ. Reading Academic License | Metric 3D Metadata | $768 \times 576$ | 7.0 | 8 | 10,000 | **PARTIALLY AVAILABLE** | `bbox`, `track_id`, `3d_world`, `head_point` |
| **MOT17** | `https://motchallenge.net/data/MOT17/` | CC BY-NC-SA 3.0 | None | $1920 \times 1080$ | 30.0 | 14 (7 train, 7 test) | 11,235 | **UNVERIFIED PENDING DOWNLOAD** | `bbox`, `track_id` |
| **Town Centre** | `https://www.robots.ox.ac.uk/ActiveVision/...` | Oxford Academic Research | Metric 3D Metadata | $1920 \times 1080$ | 25.0 | 1 | 4,500 | **UNVERIFIED PENDING DOWNLOAD** | `bbox`, `head_bbox`, `track_id` |
| **Mall Dataset** | `https://personal.ie.cuhk.edu.hk/~ccloy/...` | QMUL / CUHK Academic | Perspective Map | $640 \times 480$ | 2.0 | 1 | 2,000 | **UNVERIFIED PENDING DOWNLOAD** | `head_point` |
| **ShanghaiTech B** | `https://github.com/desenzhou/...` | Academic Research Use | None | $1024 \times 768$ | 0.0 (Static) | 716 | 716 | **UNVERIFIED PENDING DOWNLOAD** | `head_point` |
| **NYGC** | `http://mmlab.ie.cuhk.edu.hk/projects/...` | CUHK Academic Agreement | None | $720 \times 480$ | 25.0 | 1 | 50,010 | **UNVERIFIED PENDING DOWNLOAD** | `track_id`, `trajectory` |

---

## 3. Local Physical Assets Audit (`data/raw/`)

A forensic inventory of local storage (`C:\Users\piyus\Downloads\CrowdDNA-M4\data\raw`) confirms the presence of 4,471 files totaling 1.47 GB:

### 3.1 MOT20 Extracted Sequences
- **`data/raw/mot20/train/MOT20-01`**:
  - Image directory: `img1/` (Frames `000001.jpg` to `0001331.jpg`, exactly 1,331 frames).
  - Ground truth: `gt/gt.txt` (1,331 frames, 14,028 annotations).
  - Sequence Info: `seqinfo.ini` ($1920 \times 1080$, 25 fps).
  - Scene profile: High-density indoor exhibition hallway with pedestrian grouping.
- **`data/raw/mot20/train/MOT20-02`**:
  - Image directory: `img1/` (Frames `000001.jpg` to `0002782.jpg`, exactly 2,782 frames).
  - Ground truth: `gt/gt.txt` (2,782 frames, 102,683 annotations).
  - Sequence Info: `seqinfo.ini` ($1920 \times 1080$, 25 fps).
  - Scene profile: Extreme-density indoor commercial hall, dense pedestrian clusters ($>50$ ped/frame during frames 1501–2000).

### 3.2 PETS 2009 Extracted Sequences & Calibration
- **`data/raw/pets2009/S2_L1_View_001`**:
  - Frames: `000001.jpg` to `000795.jpg` (795 frames, $768 \times 576$, 7 fps).
  - Ground truth: `data/raw/pets2009/gt/gt.txt` (795 frames, 4,646 detections).
  - Video file: `data/raw/pets2009/pets09_s2l1_real_sample.mp4` (verified real video asset).
  - Calibration: `data/raw/pets2009/View_001.xml` (official Tsai 3D camera intrinsic and extrinsic parameters).
  - Scene profile: Outdoor walking campus, sparse-to-medium density flow, multi-directional crossing.
- **`data/raw/pets2009/S2_L2_View_001`**:
  - Extracted sequence with `det/`, `img1/`, and `seqinfo.ini`.
  - Scene profile: Medium density dynamic flow.

---

## 4. Integrity and Provenance Verification Standards

1. **Cryptographic Integrity**:
   - Any raw archive ingested into `data/raw/` must match its published SHA-256 hash. Where official archives are partially extracted or distributed across institutional servers, the status is cataloged as `UNVERIFIED_PENDING_ARCHIVE_HASH` rather than inventing an ungrounded checksum.
2. **Strict Scientific Honesty**:
   - External datasets not stored on the local testbed (`mot17`, `town_centre`, `mall`, `shanghaitech_part_b`, `nygc`) are explicitly cataloged as `UNVERIFIED_PENDING_DOWNLOAD`.
   - Never fabricate benchmark results, mock annotations, or synthetic data distributions for missing datasets. Downstream cross-dataset evaluation reports these sequences truthfully as `NOT_RUN (DATASET_NOT_PRESENT_LOCALLY)`.
3. **Fail-Closed Calibration Enforcement**:
   - Only `PETS 2009` and `Town Centre` provide authoritative geometric camera parameters.
   - For all uncalibrated sequences (`MOT20`, `MOT17`, `Mall`, `ShanghaiTech`, `NYGC`), CrowdDNA mandates Mode A execution (`IMAGE_PROXY`), emitting normalized proxy metrics (`count`, `ped/kpx^2`, `px/s`) while strictly suppressing SI metric derivations (`m/s`, $\text{ped/m}^2$).
