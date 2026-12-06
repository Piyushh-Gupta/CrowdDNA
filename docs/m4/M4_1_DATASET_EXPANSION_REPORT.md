# CrowdDNA M4.1 — Dataset Expansion & Provenance Report

**Document ID:** `M4-1-DATASET-REPORT-001`  
**Date:** November 29, 2026  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M4`  
**Branch:** `feat/m4-real-world-validation`  
**Status:** **Implemented, Unit Tested, Smoke Tested (External Downloads Pending Network/License Provisioning)**  

---

## 1. Delivered Dataset Infrastructure

### 1.1 Schema & Modality Separation (`crowdflow_dna/dataset/schemas.py`)
- Added `DatasetAvailabilityStatus` enumeration explicitly tracking all seven readiness states: `AVAILABLE_AND_VERIFIED`, `DOWNLOADED_NOT_VERIFIED`, `UNVERIFIED_PENDING_DOWNLOAD`, `UNAVAILABLE`, `ACCESS_RESTRICTED`, `LICENSE_RESTRICTED`, and `PARTIALLY_AVAILABLE`.
- Added `PointAnnotation` and extended `FrameAnnotationDTO` with `head_points` and `annotation_modality` (`bbox` vs `head_point` vs `trajectory`). Point-annotated datasets (`Mall`, `ShanghaiTech`) emit empty `tracks=[]` and **never** invent bounding boxes or tracking identities.
- Extended `DatasetManifest` with `calibration_level` (`none`, `perspective_map`, `metric_3d_metadata`), `availability_status`, and `local_extraction_path`.

### 1.2 Registry Audit (`crowdflow_dna/dataset/registry.py`)
- Eliminated unverified historical archive checksums that lacked local archive files on disk.
- Standardized archive hashes as `UNVERIFIED_PENDING_ARCHIVE_HASH` (for locally extracted sequences without original `.zip` archives) or `UNVERIFIED_PENDING_DOWNLOAD` (for unacquired corpora). `DatasetRegistry.verify_archive()` rejects unverified placeholders cleanly.

### 1.3 Implemented Dataset Adapters (`crowdflow_dna/dataset/adapters/`)
- **Implemented & Tested:**
  - `MOT17Adapter` ([mot17.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/dataset/adapters/mot17.py)): Parses MOT17 CSVs and `seqinfo.ini` metadata cleanly.
  - `TownCentreAdapter` ([town_centre.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/dataset/adapters/town_centre.py)): Parses 12-column Oxford Town Centre CSVs, filters `bodyValid`, supports `.avi`/`.mp4` streams.
  - `MallDatasetAdapter` ([mall.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/dataset/adapters/mall.py)): Parses `mall_gt.mat` (cell/struct arrays) and JSON into `head_point` modality without fabricating bounding boxes.
  - `ShanghaiTechAdapter` ([shanghaitech.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/dataset/adapters/shanghaitech.py)): Parses `GT_IMG_*.mat` `image_info` nested structs as static (`timestamp_s=0.0`) point annotations.
  - Updated `PETS2009Adapter.validate_integrity()` ([pets2009.py](file:///C:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/dataset/adapters/pets2009.py)) to recognize local `gt/gt.txt` and `S2_L1_View_001/` layout.
- **Exported Manifests:** Generated per-dataset JSON manifests under `data/manifests/m4/` and consolidated `data/manifests/m4_validation_manifest.json`.

---

## 2. Dataset Availability & Honesty Matrix

| Dataset | Availability Status | Local Disk Assets Verified | License Status | Archive SHA-256 Status | Evaluation Modality |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **`pets2009`** | `PARTIALLY_AVAILABLE` | `S2_L1_View_001` (795 frames + `gt/gt.txt` + `View_001.xml`), `S2_L2_View_001` (436 frames + `det/det.txt`, no GT) | U. Reading Academic License | `UNVERIFIED_PENDING_ARCHIVE_HASH` (no zip archive locally) | Bounding Box + Track ID + Camera XML |
| **`mot20`** | `PARTIALLY_AVAILABLE` | `MOT20-01` (429 frames + `gt/gt.txt`), `MOT20-02` (2,782 frames + `gt/gt.txt`) | CC BY-NC-SA 3.0 | `UNVERIFIED_PENDING_ARCHIVE_HASH` (no zip archive locally) | Bounding Box + Track ID |
| **`mot17`** | `UNVERIFIED_PENDING_DOWNLOAD` | Not downloaded locally | CC BY-NC-SA 3.0 | `UNVERIFIED_PENDING_DOWNLOAD` | Bounding Box + Track ID (Fixture tested) |
| **`town_centre`** | `UNVERIFIED_PENDING_DOWNLOAD` | Not downloaded locally | Oxford Academic Research | `UNVERIFIED_PENDING_DOWNLOAD` | Bounding Box + Track ID (Fixture tested) |
| **`mall`** | `UNVERIFIED_PENDING_DOWNLOAD` | Not downloaded locally | Academic Research (QMUL / CUHK) | `UNVERIFIED_PENDING_DOWNLOAD` | Head Point Count Only (Fixture tested) |
| **`shanghaitech_part_b`** | `UNVERIFIED_PENDING_DOWNLOAD` | Not downloaded locally | Academic Research | `UNVERIFIED_PENDING_DOWNLOAD` | Head Point Static Count Only (Fixture tested) |
| **`nygc`** | `UNVERIFIED_PENDING_DOWNLOAD` | Not downloaded locally | CUHK Academic Agreement | `UNVERIFIED_PENDING_DOWNLOAD` | Trajectory / Track ID |

---

## 3. Test Verification

Executed `python -m pytest tests/datasets/ -v`:
- **Passed:** 24 / 24 tests (`test_dataset_adapters.py`, `test_dataset_registry.py`, `test_m4_adapters.py`).
- **Real-Data Smoke Tests Passed:** Verified genuine local ingestion of `data/raw/pets2009` (795 frames) and `data/raw/mot20/train/MOT20-01` (429 frames).
- **Blocked / Not Run:** Live inference evaluation on `mot17`, `town_centre`, `mall`, and `shanghaitech_part_b` is marked `BLOCKED (PENDING LOCAL DOWNLOAD)` because raw media archives are not present on disk and require external academic license acquisition / ~8+ GB downloads.
