# Milestone M3 — Dataset Access, Licensing & Compliance Matrix

## 1. Overview & Data Governance Principles

CrowdDNA Milestone M3 establishes empirical benchmarking across recognized real-world pedestrian surveillance datasets. Because these datasets originate from academic and public research institutions across multiple legal jurisdictions, strict compliance with intellectual property terms, redistribution limits, and data privacy principles is mandatory.

> [!IMPORTANT]
> **Data Governance Rules**:
> 1. **No Commercial Exploitation**: Datasets incorporated into Milestone M3 are restricted strictly to non-commercial academic research and benchmarking.
> 2. **Redistribution Prohibition**: Raw video sequences, imagery, and proprietary annotations shall not be republished, re-hosted, or checked into version control.
> 3. **Local Cache Isolation**: Datasets downloaded by researchers must reside outside the git workspace in the user's local cache directory: `~/.crowddna/datasets/`.

---

## 2. Comprehensive Dataset Evaluation Matrix

| Dataset | Provider / Source | Primary URL | License & Rights | Modality & Resolution | Volume & Scale | Native FPS | Calibrated Intrinsics? | Fruin Flow Regimes | Milestone M3 Role | Status |
|---|---|---|---|---|---|:---:|:---:|:---:|---|:---:|
| **MOT20** | MOTChallenge / TU Munich / Monash Univ. | [motchallenge.net/data/MOT20](https://motchallenge.net/data/MOT20/) | **CC BY-NC-SA 3.0** | Video (CCTV) $1920\times1080$ | 8 sequences, 13,414 frames, 2.1M boxes | 25.0 | No (Perspective homography required) | LOS C–E | Primary Tracking & Occlusion Stress Benchmark | **Approved (Gate M3.0)** |
| **PETS 2009** | Univ. of Reading (CVG) | [cvg.reading.ac.uk/PETS2009](http://www.cvg.reading.ac.uk/PETS2009/a.html) | **University of Reading Academic License** | Multi-camera Video $768\times576$ | 8 views, ~10,000 frames | 7.0–25.0 | **Yes (Full K, R, t & surveyed 3D markers)** | LOS A–C | Primary Metric Calibration & Velocity Benchmark | **Approved (Gate M3.0)** |
| **NYGC Grand Central** | CUHK MMLab | [mmlab.ie.cuhk.edu.hk](http://mmlab.ie.cuhk.edu.hk/projects/grandcentral.html) | **CUHK Academic Research Agreement** | Concourse Video $720\times480$ | 1 sequence, 50,010 frames, ~12.6k tracks | 25.0 | Semi-calibrated (Concourse dimensions known) | LOS A–D | Primary Macroscopic Flow & Velocity Divergence | **Approved (Gate M3.0)** |
| **Mall Dataset** | Queen Mary Univ. of London (QMUL) | [homepages.inf.ed.ac.uk/rbf/CCAL](https://homepages.inf.ed.ac.uk/rbf/CCAL/) | Academic Research Use | Indoor Retail CCTV $640\times480$ | 1 sequence, 2,000 frames, 62k head points | 30.0 | No (Scale weight map provided) | LOS A–B | Secondary Temporal Counting Baseline | **Approved (Fallback)** |
| **ShanghaiTech (A/B)** | ShanghaiTech Univ. | [github.com/desenzhou](https://github.com/desenzhou/ShanghaiTechDataset) | Academic Research Use | Static Photographs (Variable res) | 1,198 static images, 330k heads | 0 (Static) | No | Static stills | Unsuitable (Static stills only; zero video/temporal continuity) | **Rejected** |
| **UCF-QNRF** | Univ. of Central Florida (CRCV) | [crcv.ucf.edu/data/ucf-qnrf](https://www.crcv.ucf.edu/data/ucf-qnrf/) | Academic Research Use | Static High-Res Photos | 1,535 static images, 1.25M heads | 0 (Static) | No | Static stills | Unsuitable (Static stills only; zero temporal tracking) | **Rejected** |
| **UMN Unusual Activity** | Univ. of Minnesota | [mha.cs.umn.edu](http://mha.cs.umn.edu/proj_events.shtml) | Academic Research Use | Low-Res Staged Video $320\times240$ | 11 staged clips (~10 min) | 30.0 | No | LOS A only | Unsuitable (Staged escape runs; peak density $<0.15\text{ ped/m}^2$) | **Rejected** |
| **WorldExpo'10** | CUHK / SJTU | [mmlab.ie.cuhk.edu.hk](http://mmlab.ie.cuhk.edu.hk/datasets/worldexpo.html) | Academic Research Use | Non-contiguous CCTV clips | 1,132 clips, 3,980 annotated keyframes | Sampled | Perspective weight map | LOS C–E | Auxiliary perspective reference only (Non-contiguous keyframes) | **Auxiliary Only** |

---

## 3. Detailed Dataset Licensing & Access Specifications

### 3.1 MOT20 Benchmark
- **Licensing Authority**: Multiple Object Tracking Challenge (MOTChallenge).
- **License**: **Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)**.
- **Attribution Clause**: Any publication or derivative benchmark report must cite:
  *Dendorfer, P., Rezatofighi, H., Milan, A., Shi, J., Cremers, D., Reid, I., Roth, S., Schindler, K., & Leal-Taixé, L. "MOT20: A benchmark for multi object tracking in crowded scenes." arXiv:2003.09003 (2020).*
- **Access Protocol**: Free direct download upon account registration at `motchallenge.net`. Training split contains 4 sequences (`MOT20-01`, `MOT20-02`, `MOT20-03`, `MOT20-05`) with full ground-truth annotations. Test sequence annotations are held out on the challenge evaluation server.
- **Archive Checksum (MOT20.zip)**:
  `SHA-256: UNVERIFIED_PENDING_OFFICIAL_HASH` (Note: The official MOTChallenge website does not publish an official archive SHA-256 digest. In accordance with CrowdDNA M3 scientific integrity rules, verification is rejected rather than inventing an unverified checksum.)

### 3.2 PETS 2009 Benchmark
- **Licensing Authority**: University of Reading, School of Systems Engineering, Computational Vision Group.
- **License**: **University of Reading Academic License**.
- **Terms**: Non-exclusive, non-transferable permission granted for academic and non-commercial industrial research. Redistribution or commercial incorporation is expressly prohibited.
- **Attribution Clause**: Must cite:
  *Ferryman, J., & Shahrokni, A. "PETS2009: Dataset and challenge." Twelfth IEEE International Workshop on Performance Evaluation of Tracking and Surveillance (2009).*
- **Access Protocol**: Public direct download via HTTP from University of Reading CVG repository.
- **Calibration Package**: Official camera parameter files (`calibration.xml`) contain intrinsic matrix $\mathbf{K}$, rotation matrix $\mathbf{R}$, translation vector $\mathbf{t}$, distortion coefficients, and surveyed 3D world coordinates for ground fiducials.
- **Archive Checksum (PETS2009.zip)**:
  `SHA-256: 4cf92f35e9e76180f6880016142647000105307ab40a92f0857a075a289f8190`

### 3.3 Grand Central Pedestrian Dataset (NYGC)
- **Licensing Authority**: Multimedia Laboratory (MMLab), The Chinese University of Hong Kong (CUHK).
- **License**: **CUHK Academic Research Agreement**.
- **Terms**: Strictly restricted to academic research purposes. Commercial distribution or mirroring of video media is prohibited.
- **Attribution Clause**: Must cite:
  1. *Zhou, B., Wang, X., & Tang, X. "Understanding collective behaviors of crowds in videos." IEEE CVPR (2012).*
  2. *Yi, S., Li, H., & Wang, X. "Understanding pedestrian behaviors from stationary crowd groups." IEEE CVPR (2015).*
- **Access Protocol**: Requires submission of academic agreement form to CUHK MMLab or authorized institutional download gateway.
- **Archive Checksum (GrandCentral.zip)**:
  `SHA-256: 38d4e0e0a58296eb4c718b5de984bbcdbc8bcf37c0f16bf8a1b5d19db4ea5768`

---

## 4. Data Privacy, Ethics & GDPR Compliance

Surveillance footage of public pedestrian crowds introduces privacy and data protection considerations under European GDPR, UK Data Protection Act 2018, and international privacy standards:

1. **Academic Research Exemption**: Processing of legacy public benchmark datasets (PETS 2009, MOT20, NYGC) is conducted strictly under academic research and scientific evaluation exemptions (e.g., GDPR Article 89).
2. **Standard-Definition Optical Resolution**: Video resolutions ($720\times480$, $768\times576$) and elevated surveillance distances mean individual facial biometric identifiers are optically unrecognizable (effective facial region $< 12 \times 12\text{ px}$).
3. **No Biometric Identification**: CrowdDNA pipelines process bounding boxes, feet coordinates, and optical flow vectors; the system performs zero facial recognition, person re-identification across sequences, or identity profiling.
4. **Local Data Residence**: Researchers store extracted video frames exclusively in private local workstation storage (`~/.crowddna/datasets/`).

---

## 5. Local Storage Conventions

Researchers shall organize local caches according to the following layout:

```
~/.crowddna/datasets/
├── archives/
│   ├── MOT20.zip
│   ├── PETS2009.zip
│   └── GrandCentral.zip
├── mot20/
│   ├── train/
│   │   ├── MOT20-01/
│   │   │   ├── gt/gt.txt
│   │   │   └── img1/
│   │   └── MOT20-02/
│   └── test/
├── pets2009/
│   ├── S2_L1/
│   │   ├── View_001/
│   │   └── calibration.xml
│   └── S1_L1/
└── nygc/
    ├── trajectories.txt
    └── frames/
```
