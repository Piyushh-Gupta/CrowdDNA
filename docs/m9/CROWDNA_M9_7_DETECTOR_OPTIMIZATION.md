# M9.7C detector and fixed-sampling experiments

## Registered comparisons

Development screening uses source frames 91–270 (stride three) on MOT20-01, MOT20-02 and PETS S2_L1. The first 90 frames stay a historical diagnostic. Locked validation uses all stride-three observations from frame 91 onward on MOT20-03 and -05, after the shortlist is saved. The M9.7A gates are unchanged.

- Test 1280 and 1920 px against frozen 1600 px. Separately test left/right tiles with 20% full-width overlap, the frozen per-tile thresholds, coordinate translation and clipping, and stable global confidence-ordered IoU .65 NMS capped at 1,000 boxes. Separately swap the detector checkpoint to official COCO YOLOv8n or YOLOv8m at 1600 px. All other arms use the frozen YOLOv8s checkpoint. In all cases retain frozen BoT-SORT .88 and CUDA FP32.
- Rank all arms on development. A ranking guard requires each development group to stay within the locked AP50, discrete WAPE, HOTA and IDF1 loss margins. Then prefer a detector meeting the dense raw WAPE or AP50 improvement threshold. Rank ties by mean dense AP50 gain, then raw WAPE. If none passes the development screen, the leading arm proceeds as a diagnostic comparison with frozen, with its misses recorded. This rank rule is for the development shortlist. The locked validation decision uses the existing gates.
- Sampling diagnostics use actual frozen detector outputs on native frames 1–270 for PETS and 91–270 for MOT20-02. Compare native stride one, stride two, all three phases of stride three, and stride six. Use source frame indices and timestamps as recorded, compare measured counts on exact intersections, and report empty intersections. Score each grid against separately sampled ground truth and use the native box-trajectory crossing oracle for confirmation timing. This diagnostic does not select a sampling default.
- Keep box-oracle and historical crossing diagnostics separate from independent manual acceptance. Combine the isolated shortlisted detector with the previously isolated .92 tracker only as a locked diagnostic, without choosing it as a replacement if either isolated component misses a gate. Do not tune on locked results.

## Detector provenance and development ranking

The frozen YOLOv8s checkpoint is the M9.7A artifact (`268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d`). The alternative YOLOv8n and YOLOv8m COCO detection checkpoints were downloaded from the official Ultralytics v8.1.0 asset release. Their sizes matched GitHub asset metadata, 6,534,387 and 52,117,635 bytes, and their local SHA-256 digests are pinned before deserialization. YOLOv8n is `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95` (asset 144705711). YOLOv8m is `6c25b0b63b1a433843f06d821a9ac1deb8d5805f74f0f38772c7308c5adc55a5` (asset 144705654). These are COCO model-size alternatives under Ultralytics' published AGPL-3.0 or Enterprise terms, evaluated locally without redistributing checkpoints. [Official asset release](https://github.com/ultralytics/assets/releases/tag/v8.1.0) · [YOLOv8 model and licensing documentation](https://docs.ultralytics.com/models/yolov8/)

| Rank | Arm | Station Δ raw / discrete WAPE (pp) | Station Δ AP50 | PETS Δ discrete WAPE (pp) | Development guards |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Two tiles at 1600 | −1.17 / −11.06 | +.0283 | +2.71 | Fail |
| 2 | Full frame 1920 | −3.55 / −4.10 | +.0178 | +3.69 | Fail |
| 3 | YOLOv8n at 1600 | −2.69 / −0.16 | −.0074 | +5.67 | Fail |
| 4 | YOLOv8m at 1600 | +8.44 / +8.31 | −.0246 | −1.48 | Fail |
| 5 | Full frame 1280 | +7.98 / +8.17 | −.0316 | +1.72 | Fail |

Count WAPE pools the two station clips by annotated people. AP50 and tracking metrics average the two sequences equally. Two tiles gained .0053 HOTA and .0015 IDF1 in the station group. On PETS its AP50 edged up from .9162 to .9173 while false positives increased from 77 to 84. Across the station clips, two tiles reduced detector misses from 1,855 to 1,629 and increased false positives from 1,127 to 1,824. AP50 and raw WAPE tell different parts of the story because raw count errors can cancel. Tiles became the sole diagnostic shortlist entry. Neither single-image resolution change nor checkpoint swap advanced to locked validation.

## Fixed cadence and phase

The native detector caches matched M9.7B boxes exactly on all 90 shared PETS and 60 shared MOT20-02 source frames. The native box oracle has 11 PETS events and one MOT20-02 event in the tested windows. Each grid's observed crossings were compared to the native oracle with ±3 source frames, same direction and a .035 normalized window along the gate's dominant axis. Oracle delay is the median signed confirmation lag among matched oracle events.

| Stride / phase | PETS oracle matched / median lag frames | PETS raw / discrete WAPE | PETS tracked oracle F1 | MOT20-02 discrete WAPE |
| --- | ---: | ---: | ---: | ---: |
| 1 / 0 | 11 / 0 | 12.23% / 7.48% | .533 | 21.46% |
| 2 / 0 | 11 / 0 | 12.84% / 6.78% | .625 | 23.10% |
| 3 / 0 | 11 / 1 | 13.77% / 13.95% | .625 | 24.07% |
| 3 / 1 | 11 / 1 | 11.19% / 18.29% | .308 | 24.97% |
| 3 / 2 | 11 / 1 | 11.74% / 16.55% | .167 | 24.14% |
| 6 / 0 | 9 / 2 | 15.05% / 52.33% | .000 | 31.20% |

On the exact 90 shared PETS frames, native and stride-three discrete WAPE were 7.33% and 13.95%. On 45 shared PETS frames, stride two and three were 6.45% and 14.34%. Alternate stride-three phases shared no exact frames with phase zero. Their per-grid values are useful for diagnosing sampling sensitivity. On the single MOT20-02 oracle event, all grids except stride six matched. The direct-JPEG PETS historical labels yielded F1 .400, .667 and .857 for native, stride two and stride-three phase zero, respectively. The compressed historical M7 baseline had F1 .400 at stride three. The JPEG and video decoder inputs are different benchmarks. Extra measured frames improved some count comparisons but did not consistently recover manually identified crossings. The results support keeping stride three and its existing phase in production while evaluating cadence on more independent footage.

## Locked night validation

| Source | Detector / tracker | Raw / discrete WAPE | AP50 | HOTA / IDF1 | Box-oracle TP / FP / FN |
| --- | --- | ---: | ---: | ---: | ---: |
| MOT20-03, 772 observations | Frozen | 12.28% / 24.92% | .6396 | .4204 / .6269 | 83 / 107 / 148 |
| MOT20-03 | Tiles / .88 | 7.97% / 21.52% | .6121 | .3817 / .5486 | 73 / 109 / 158 |
| MOT20-03 | Tiles / .92 | 7.97% / 19.01% | .6121 | .3811 / .5469 | 78 / 111 / 153 |
| MOT20-05, 1,075 observations | Frozen | 19.06% / 36.13% | .5656 | .3374 / .4578 | 70 / 149 / 161 |
| MOT20-05 | Tiles / .88 | 6.16% / 28.28% | .5776 | .3043 / .3997 | 80 / 178 / 151 |
| MOT20-05 | Tiles / .92 | 6.16% / 24.37% | .5776 | .2995 / .3889 | 82 / 221 / 149 |
| Both | Frozen | 16.84% / 32.45% | .6026 | .3789 / .5423 | 153 / 256 / 309 |
| Both | Tiles / .88 | 6.76% / 26.06% | .5948 | .3430 / .4741 | 153 / 287 / 309 |
| Both | Tiles / .92 | 6.76% / 22.61% | .5948 | .3403 / .4679 | 160 / 332 / 302 |

The isolated detector meets the dense raw WAPE gain criterion. It misses AP50 noninferiority (−.0078 across the group), HOTA (−.0359) and IDF1 (−.0682). The combination lowers WAPE further but increases tracking errors. Box-oracle F1 was .351 frozen, .339 for tiles and .335 for the combination. The 95% paired block-bootstrap interval was −11.74 to −8.22 pp for raw WAPE, −7.14 to −5.62 pp for tiled discrete WAPE, and −10.60 to −9.06 pp for combined discrete WAPE. This resamples 150-source-frame (six-second) blocks within each scene, with 2,000 draws and seed 97. It measures within-split variability. Acceptance across independent cameras remains pending.

| Ground-truth visibility on both night scenes | Frozen FN → tiles FN | Frozen nearby FP → tiles nearby FP |
| --- | ---: | ---: |
| Below .50 | 83,617 → 76,164 | 23,845 → 37,048 |
| .50 to below .80 | 19,914 → 20,359 | 10,217 → 20,779 |
| At least .80 | 14,776 → 15,874 | 7,978 → 17,600 |
| Unassigned FP (no active GT overlap ≥.10) | — | 5,787 → 10,889 |

FP visibility refers to the best overlapping active annotation at IoU ≥.10. It is a proximity diagnostic. Ignore matches are excluded by the frozen AP50 rules. Duplicate-like FP (IoU ≥.50 with an active annotation already claimed) rose from 7,404 to 15,190. Better count WAPE can coexist with worse localization and identities when extra detections compensate for misses. Frozen AP50 and tracking scores reproduced M9.7B on the full locked inputs, and validation image manifests matched the baseline bytes.

## Offline runtime and scientific evidence

Each historical 30-observation workload ran in a fresh process with one warm-up and three measured repetitions on the RTX 5050 Laptop GPU. Wall time and frame P95 are medians across the repetitions. Peak allocated and reserved memory come from PyTorch. Process memory is the highest sampled WDDM dedicated usage.

| Workload | Arm | Wall (s) | Frame P95 (ms) | Peak allocated / reserved / process (MiB) |
| --- | --- | ---: | ---: | ---: |
| MOT20-02 | Frozen | 4.044 | 61.68 | 388 / 494 / 604 |
| MOT20-02 | 1280 | 3.669 | 48.51 | 308 / 336 / 446 |
| MOT20-02 | 1920 | 4.292 | 58.80 | 486 / 562 / 672 |
| MOT20-02 | YOLOv8n | 3.572 | 44.31 | 232 / 294 / 404 |
| MOT20-02 | YOLOv8m | 5.254 | 80.24 | 620 / 646 / 756 |
| MOT20-02 | Tiles | 6.590 | 136.37 | 711 / 1,246 / 1,356 |
| MOT20-03 | Frozen | 3.024 | 67.59 | 345 / 418 / 528 |
| MOT20-03 | Tiles | 4.490 | 123.27 | 345 / 418 / 528 |
| MOT20-03 | Tiles / .92 | 4.502 | 114.59 | 345 / 418 / 528 |
| MOT20-05 | Frozen | 4.542 | 108.39 | 390 / 494 / 604 |
| MOT20-05 | Tiles | 6.344 | 159.38 | 693 / 1,210 / 1,320 |
| MOT20-05 | Tiles / .92 (resumed) | 11.692 | 305.99 | 691 / 1,210 / 1,320 |
| PETS2009 (resumed) | Frozen | 3.022 | 76.93 | 389 / 494 / 604 |
| PETS2009 (resumed) | Tiles | 5.470 | 191.53 | 389 / 494 / 604 |

Tiling exceeded both 110% offline latency limits on all four paired workloads and exceeded the 115% PyTorch memory margin on MOT20-02 and -05. The MOT20-05 combined run is reported separately because it resumed in a later session than its reference. The two PETS arms ran together in that later session. On the historical MOT20-03 crossing window, tiling improved the score from 2 TP / 2 FP / 4 FN to 3 / 2 / 3 (F1 .400 → .545) with either tracker. On historical PETS, tiling moved from 1 / 0 / 3 to 2 / 0 / 2 (F1 .400 → .667). The locked box-oracle results measure the longer, disjoint windows above. Candidate tracks also changed scientific indicator states with the engine, thresholds and experimental labels unchanged. For isolated tiling, MOT20-05 occupancy agreement was 6.7% and accumulation agreement was 78.9% on eligible frozen states. This short comparison documents output differences. Scientific acceptance remains open.

## Configuration decision

Keep full-frame YOLOv8s at 1600 px, BoT-SORT .88, and stride three with its current phase. No detector arm passed the sparse and dense guards. Tiling and the combined arm lowered dense count error, but failed locked association and AP50 gates. The existing evaluator continued to require measured, consecutive observations for crossing and dwell. Independent held-out cameras and reviewed crossing labels are still unavailable. Candidate live first-result, sustained single-stream VRAM and receipt-to-display acceptance remain unverified.

## Reproduce

Use the maintained CUDA interpreter and API overlay selected by `start.ps1`. Download the two official v8.1.0 alternative checkpoints into the local weights directory above. The capture runner verifies fixed SHA-256 digests. Use fresh output directories for recapture and profile runs. The selector writes a development evidence hash into the shortlist before locked capture.

```powershell
$gpu = (Resolve-Path '..\CrowdDNA\.venv-gpu\Scripts\python.exe').Path
$env:PYTHONPATH = "$(Resolve-Path data/m9/runtime-api);$(Get-Location)"
$env:PYG_HOME = (Resolve-Path data/m7/pyg-cache).Path
$captureArgs = @('--mot-root','../MOT20/MOT20/train','--pets-images','data/raw/pets2009/S2_L1_View_001','--weights','data/m97c/weights')
$scoreArgs = @('--baseline','data/m97b','--mot-root','../MOT20/MOT20/train','--pets-gt','data/raw/pets2009/gt/gt.txt',
  '--manual-mot','data/m96/integrity/heldout-hand-labels.json','--manual-pets','data/m96/completion/real-footage-validation.json',
  '--shortlist','data/m97c/shortlist.json')
& $gpu -m scripts.capture_m97c_detectors --phase development @captureArgs --out data/m97c/development
& $gpu -m scripts.score_m97c_detectors --phase development @scoreArgs --cache data/m97c/development --out data/m97c/development.json
& $gpu -m scripts.capture_m97c_detectors --phase validation @captureArgs --shortlist data/m97c/shortlist.json --out data/m97c/validation
& $gpu -m scripts.score_m97c_detectors --phase validation @scoreArgs --cache data/m97c/validation --out data/m97c/validation.json
& $gpu -m scripts.capture_m97c_detectors --phase native @captureArgs --out data/m97c/native
& $gpu -m scripts.score_m97c_detectors --phase native @scoreArgs --cache data/m97c/native --out data/m97c/sampling.json
& $gpu -m scripts.profile_m97c_detector --candidate tiles --clip data/m7/clips/MOT20-05.mp4 --historical data/m97/frozen --weights data/m97c/weights --out data/m97c/profiles/MOT20-05-tiles
```

The profile example runs one combination per fresh process, with one warm-up and three measured repeats. Use the same clip with `--candidate frozen` for the reference. Use `--tracker bot_match_092` for the combined diagnostic. Caches, checkpoint downloads, profile artifacts and raw matching results remain local under `data/m97c/`. The frozen shortlist SHA-256 was `805678826a8493287396f893c3958f2e6cd97e8849498febdcc943431d3ec960`. The validation and final sampling SHA-256 digests were `7690787debb7cc4deb939973c740fe18078e2350edf3e253d6358e5a209e6146` and `200a023374cbe38c97f06f91add2c93ea4f7260e8094cf11cf25189d4faa774d`. [Locked perception protocol](CROWDNA_M9_7_PERCEPTION_BASELINE_AUDIT.md) · [Tracker experiments](CROWDNA_M9_7_TRACKER_OPTIMIZATION.md)
