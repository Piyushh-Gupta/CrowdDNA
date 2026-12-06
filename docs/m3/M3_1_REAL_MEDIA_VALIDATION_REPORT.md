# CrowdDNA M3.1 Real Media Validation Report
**Dataset Sequence:** PETS 2009 — S2_L1 View 001 (`PETS09-S2L1`)  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`  
**Final Status Verdict:** **`READY FOR ANNOTATION PILOT`**

---

## 1. Executive Summary

This independent validation report certifies the acquisition, structural verification, decoding integrity, camera calibration parsing, and temporal window extraction of authentic research footage from the **PETS 2009 benchmark** (`PETS09-S2L1`, View 001) for the CrowdDNA M3.1 annotation and calibration pilot.

All 795 genuine JPEG frames have been acquired from the official MOTChallenge repository via byte-range streaming, decoded into 3-channel BGR image arrays, verified for natural numerical ordering, and validated against the authentic Tsai camera calibration metadata (`View_001.xml`). The standardized 30 non-overlapping temporal windows (10 frames each, 1.43 s @ 7.0 FPS) were extracted and validated against physical files on disk. The test suite passed with 752 passing tests, 9 skipped, and 0 failures.

---

## 2. Git Safety & Worktree Baseline

Prior to and following media acquisition and validation, repository integrity was strictly verified:

- **Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3` (isolated M3 worktree; original CrowdDNA and M2 worktrees were untouched).
- **Branch:** `feat/m3-real-world-intelligence`
- **HEAD Commit:** `a55794114746f1366b456281db47735815a5368e`
- **Tracked Modifications:** All 24 modified tracked files from PR #107 preserved intact.
- **Data Isolation:** All raw media and calibration files were staged under `data/raw/pets2009/`, which is ignored by `.gitignore` (line 42: `data/`), ensuring zero repository pollution.
- **Operations Guard:** Zero commits, zero pushes, zero PRs, zero merges, and zero branch switches performed.

---

## 3. Dataset Provenance, Licensing & Acquisition

### 3.1 Source Repositories
1. **Media Source:** Official MOTChallenge 2D MOT 2015 Benchmark (`MOT15.zip`)  
   - **URL:** `https://motchallenge.net/data/MOT15.zip`
   - **Host:** Technical University of Munich (TUM) Computer Vision Group
   - **Archive Size:** 1,310,994,213 bytes (1.22 GB total, 11,418 files)
   - **Access Wall:** Open access (HTTP 200, Range requests supported, no login required)
   - **Target Sequence:** `MOT15/train/PETS09-S2L1/img1/` (795 JPEG frames)
   - **Acquisition Range:** Bytes 5,270,193 to 103,563,436 (98,293,243 bytes / ~93.74 MB)
2. **Camera Calibration Source:** `crowdbotp/OpenTraj` (Autonomous Systems Lab / CrowdBot EU Project)  
   - **URL:** `https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/PETS-2009/data/calibration/View_001.xml`
   - **Asset:** Authentic University of Reading Tsai Camera Model (`View_001.xml`, 529 bytes)

### 3.2 Licensing and Academic Compliance
- **PETS 2009 Terms:** Available for non-commercial academic research use. Mandatory citation:
  > J. Ferryman and A. Shahrokni, "PETS2009: Dataset and Challenge," *IEEE International Workshop on Performance Evaluation of Tracking and Surveillance*, 2009.
- **MOT15 Terms:** Open research benchmark under academic citation agreement:
  > L. Leal-Taixé, A. Milan, I. Reid, S. Roth, K. Schindler, "MOTChallenge 2015: Towards a Benchmark for Multi-Target Tracking," *arXiv:1504.01942*, 2015.
- **Compliance Verdict:** The CrowdDNA M3.1 pilot is strictly non-commercial academic benchmarking and fully complies with dataset terms.

---

## 4. Physical Media Verification & Cryptographic Hashes

### 4.1 Sequence Inventory & File Metrics
- **Directory:** `data/raw/pets2009/S2_L1_View_001`
- **Total JPEG Frames:** 795 images (`000001.jpg` through `000795.jpg`)
- **Ordering:** Verified natural numerical sorting (`_natural_sort_key`)
- **Native Frame Rate:** 7.0 FPS (verified in `seqinfo.ini`)
- **Total Sequence Duration:** 113.57 seconds ($\approx 1\text{ min } 53.57\text{ s}$)
- **Frame Resolution:** $768 \times 576$ pixels (Width = 768, Height = 576)
- **Colour Format:** 3 channels, BGR (OpenCV default), uint8 (pixel intensity range: 0–255)

### 4.2 Cryptographic Hashes (SHA-256)
| File | Size (Bytes) | SHA-256 Checksum |
|---|---|---|
| `data/raw/pets2009/View_001.xml` | 529 | `e87d5e90a9c35ae2d5d41a09c03ce79e8a07fee44369f983c6d39a9ffea3de76` |
| `000001.jpg` (Start Frame) | 126,527 | `fbd1ca7d996bb244adcfc1abb6026f1a5dbee37619549e90a957c830a4e762e7` |
| `000400.jpg` (Mid Frame) | 123,059 | `7354d992f26b24ab587dc1655d116f77ac483b91345789256922d51642e2bc9b` |
| `000795.jpg` (End Frame) | 120,683 | `60d36be26394cea08398fc06b616ccfd091ac1277dff92df26f253398191e74f` |

### 4.3 Frame Image Inspection
Representative frames were decoded into NumPy arrays using `PETS2009Adapter.load_frame()`:
- **Frame 1 (`000001.jpg`):** Shape `(576, 768, 3)`, dtype `uint8`, min `0`, max `255`, mean intensity `112.81`.
- **Frame 400 (`000400.jpg`):** Shape `(576, 768, 3)`, dtype `uint8`, min `0`, max `255`, mean intensity `112.68`.
- **Frame 795 (`000795.jpg`):** Shape `(576, 768, 3)`, dtype `uint8`, min `0`, max `255`, mean intensity `111.68`.

No frame corruptions, truncated headers, or invalid pixel buffers were encountered.

---

## 5. Camera Calibration Verification (Tsai Model)

The authentic camera calibration file `View_001.xml` was parsed using `PETS2009Adapter.parse_calibration_xml()`:

### 5.1 Geometry & Sensor Parameters
- **Camera Identifier:** `View_001`
- **Resolution:** $768 \times 576$ px
- **Sensor Cell Counts:** $N_{cx} = 795.0$, $N_{fx} = 752.0$
- **Pixel Spacing:** $dx = 4.85 \times 10^{-3}\text{ mm}$, $dy = 4.65 \times 10^{-3}\text{ mm}$
- **Calculated Spacing:** $dpx = 5.127327 \times 10^{-3}\text{ mm}$, $dpy = 4.65 \times 10^{-3}\text{ mm}$

### 5.2 Intrinsic Calibration
- **Focal Length ($f$):** $5.554918\text{ mm}$
- **Optical Principal Point ($c_x, c_y$):** $(324.2215, 282.5665)\text{ px}$
- **Scale Factor ($s_x$):** $1.093786$
- **Radial Distortion ($\kappa_1$):** $0.005111\text{ mm}^{-2}$

### 5.3 Extrinsic Calibration (World-to-Camera Transformation)
- **Translation Vector ($t_x, t_y, t_z$):** $(828.732, -3175.480, 35469.299)\text{ mm}$
- **Euler Angles ($r_x, r_y, r_z$):** $(2.040546, -0.893377, -0.430561)\text{ rad}$

This calibration metadata provides complete metric ground-plane projection parameters for physical distance and crowd density calculations in M3.1.

---

## 6. Pilot Temporal Sliding Window Extraction

The standardized M3.1 pilot protocol dictates non-overlapping 10-frame sliding windows at sequence native frame rate (7.0 FPS). Using `PETS2009Adapter.extract_temporal_windows()`, 30 non-overlapping temporal windows were extracted:

- **Window Size:** 10 frames ($1.43\text{ s}$)
- **Stride:** 10 frames
- **Target Count:** 30 windows (`W0000` to `W0029`)
- **Total Span Covered:** 300 frames (Frame 0 to Frame 299; $0.00\text{ s}$ to $42.71\text{ s}$)

### 6.1 Extracted Window Schedule Table
| Index | Window ID | Start Frame | End Frame | Start Time (s) | End Time (s) | Duration (s) | FPS |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 00 | `PETS09-S2L1_F000000_F000009_W0000` | 0 | 9 | 0.00 | 1.29 | 1.43 | 7.0 |
| 01 | `PETS09-S2L1_F000010_F000019_W0001` | 10 | 19 | 1.43 | 2.71 | 1.43 | 7.0 |
| 02 | `PETS09-S2L1_F000020_F000029_W0002` | 20 | 29 | 2.86 | 4.14 | 1.43 | 7.0 |
| 03 | `PETS09-S2L1_F000030_F000039_W0003` | 30 | 39 | 4.29 | 5.57 | 1.43 | 7.0 |
| 04 | `PETS09-S2L1_F000040_F000049_W0004` | 40 | 49 | 5.71 | 7.00 | 1.43 | 7.0 |
| 05 | `PETS09-S2L1_F000050_F000059_W0005` | 50 | 59 | 7.14 | 8.43 | 1.43 | 7.0 |
| 06 | `PETS09-S2L1_F000060_F000069_W0006` | 60 | 69 | 8.57 | 9.86 | 1.43 | 7.0 |
| 07 | `PETS09-S2L1_F000070_F000079_W0007` | 70 | 79 | 10.00 | 11.29 | 1.43 | 7.0 |
| 08 | `PETS09-S2L1_F000080_F000089_W0008` | 80 | 89 | 11.43 | 12.71 | 1.43 | 7.0 |
| 09 | `PETS09-S2L1_F000090_F000099_W0009` | 90 | 99 | 12.86 | 14.14 | 1.43 | 7.0 |
| 10 | `PETS09-S2L1_F000100_F000109_W0010` | 100 | 109 | 14.29 | 15.57 | 1.43 | 7.0 |
| 11 | `PETS09-S2L1_F000110_F000119_W0011` | 110 | 119 | 15.71 | 17.00 | 1.43 | 7.0 |
| 12 | `PETS09-S2L1_F000120_F000129_W0012` | 120 | 129 | 17.14 | 18.43 | 1.43 | 7.0 |
| 13 | `PETS09-S2L1_F000130_F000139_W0013` | 130 | 139 | 18.57 | 19.86 | 1.43 | 7.0 |
| 14 | `PETS09-S2L1_F000140_F000149_W0014` | 140 | 149 | 20.00 | 21.29 | 1.43 | 7.0 |
| 15 | `PETS09-S2L1_F000150_F000159_W0015` | 150 | 159 | 21.43 | 22.71 | 1.43 | 7.0 |
| 16 | `PETS09-S2L1_F000160_F000169_W0016` | 160 | 169 | 22.86 | 24.14 | 1.43 | 7.0 |
| 17 | `PETS09-S2L1_F000170_F000179_W0017` | 170 | 179 | 24.29 | 25.57 | 1.43 | 7.0 |
| 18 | `PETS09-S2L1_F000180_F000189_W0018` | 180 | 189 | 25.71 | 27.00 | 1.43 | 7.0 |
| 19 | `PETS09-S2L1_F000190_F000199_W0019` | 190 | 199 | 27.14 | 28.43 | 1.43 | 7.0 |
| 20 | `PETS09-S2L1_F000200_F000209_W0020` | 200 | 209 | 28.57 | 29.86 | 1.43 | 7.0 |
| 21 | `PETS09-S2L1_F000210_F000219_W0021` | 210 | 219 | 30.00 | 31.29 | 1.43 | 7.0 |
| 22 | `PETS09-S2L1_F000220_F000229_W0022` | 220 | 229 | 31.43 | 32.71 | 1.43 | 7.0 |
| 23 | `PETS09-S2L1_F000230_F000239_W0023` | 230 | 239 | 32.86 | 34.14 | 1.43 | 7.0 |
| 24 | `PETS09-S2L1_F000240_F000249_W0024` | 240 | 249 | 34.29 | 35.57 | 1.43 | 7.0 |
| 25 | `PETS09-S2L1_F000250_F000259_W0025` | 250 | 259 | 35.71 | 37.00 | 1.43 | 7.0 |
| 26 | `PETS09-S2L1_F000260_F000269_W0026` | 260 | 269 | 37.14 | 38.43 | 1.43 | 7.0 |
| 27 | `PETS09-S2L1_F000270_F000279_W0027` | 270 | 279 | 38.57 | 39.86 | 1.43 | 7.0 |
| 28 | `PETS09-S2L1_F000280_F000289_W0028` | 280 | 289 | 40.00 | 41.29 | 1.43 | 7.0 |
| 29 | `PETS09-S2L1_F000290_F000299_W0029` | 290 | 299 | 41.43 | 42.71 | 1.43 | 7.0 |

Every single frame referenced by all 30 windows (300 consecutive frames, `000001.jpg` to `000300.jpg`) was checked on disk: 100% exist, are readable, and uncorrupted.

---

## 7. Automated Test Suite and Code Quality Results

1. **Targeted Subsystem Tests:**
   - Command: `python -m pytest tests/test_annotation_workflow.py tests/test_annotation_agreement.py tests/datasets/test_dataset_adapters.py -v`
   - Result: **28 passed in 0.22s**.
   - Includes new dedicated real-media test `test_pets2009_real_media_validation_if_available`.

2. **Full Repository Test Suite:**
   - Command: `python -m pytest -q`
   - Result: **752 passed, 9 skipped, 0 failed in 34.31s**.
   - Zero test regressions across backend, calibration, feature extraction, model baselines, pipeline integration, and annotation modules.

3. **Static Linting & Code Standards:**
   - Command: `ruff check crowdflow_dna/dataset/adapters/pets2009.py tests/datasets/test_dataset_adapters.py`
   - Result: **Passed with 0 errors / 0 warnings**.

---

## 8. Final Verdict & Next Steps

```
========================================================================
FINAL VERDICT: READY FOR ANNOTATION PILOT
========================================================================
```

- **Dataset Acquisition:** Fully verified without requiring credentials or payment.
- **Media Decoding:** 795 real frames valid ($768 \times 576$, 3-channel BGR, uint8).
- **Camera Calibration:** Fully verified authentic University of Reading Tsai model.
- **Pilot Windows:** 30 non-overlapping 10-frame windows verified against physical files.
- **Test Integrity:** 752 passing tests, clean Ruff checks.

The repository is fully unblocked and ready for immediate human annotator onboarding and double-blind annotation pilot execution in Phase M3.1.
