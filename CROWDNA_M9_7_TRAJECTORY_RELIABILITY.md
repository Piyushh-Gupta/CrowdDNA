# M9.7D trajectory continuity and crossing reliability

## Registered comparison

Develop on MOT20-01, MOT20-02 and PETS S2_L1 View 001, source frames 91–540 or end if earlier. Reuse the verified stride-three M9.7B detector cache and preserve frames 1–90 as a historical regression. Locked validation is all cached frames 91 onward on MOT20-03 and -05. The M9.7A acceptance thresholds remain fixed.

Compare four independent changes to BoT-SORT. The two confirmation arms change only the third-pass cost limit from .70 to .65 or .78. The motion arm adds a first-pass penalty capped at .08 based on the latest two consecutive assigned detector boxes. The reconnect arm relabels a newly confirmed identity only with measured endpoints and a mutually unique spatial match. It uses two consecutive prior detector assignments, at most two intervening missing observations, predicted-box IoU ≥.50 and ≥.10 separation from competing matches on both sides. Predictions only rank candidates. Every emitted box comes from an actual current tracker observation, and an invalid or missing source frame resets all temporary identity state. The unchanged operational evaluator clears per-person crossing and dwell state through an unsupported observation.

Rank arms that satisfy the existing WAPE and HOTA/IDF1 loss margins in both development groups ahead of those that miss. Within each tier, rank by box-oracle crossing F1 change averaged equally across the station and PETS groups, followed by IDF1 and dwell MAE. Carry the top arm into locked validation as a diagnostic if a development gate fails. Independent human-reviewed crossings still govern acceptance. The shortlist has no access to the two night split metrics.

Use the existing manually bracketed historical windows for a separate crossing and dwell check. The long-window box oracle follows the fixed M9.7B/M9.7C gates. Long-window dwell is a diagnostic using consecutive visible GT footpoints inside a gate-centered band and the production dwell evaluator on position-matched identities. It does not establish the human-reviewed dwell requirement.

## Development ranking and failure attribution

| Rank | Arm | Station Δ WAPE (pp) / HOTA / IDF1 | PETS Δ WAPE (pp) / HOTA / IDF1 | Station / PETS Δ proxy crossing F1 | Development guards |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Bounded reconnection | 0.00 / +.0001 / +.0004 | 0.00 / +.0054 / +.0165 | .000 / .000 | Pass |
| 2 | Confirm at .78 | −1.97 / −.0016 / −.0126 | −4.62 / +.0153 / +.0140 | .000 / .000 | Fail |
| 3 | Confirm at .65 | +1.12 / −.0014 / −.0104 | +2.43 / −.0052 / +.0002 | .000 / −.063 | Fail |
| 4 | Measured-motion penalty | +0.40 / −.0051 / −.0122 | +0.24 / +.0003 / +.0013 | .000 / −.063 | Fail |

The station WAPE comparison pools by reference-person observations. Tracking and crossing deltas average its two sequences. Frozen held exactly the original M7 historical tracker rows. The shortlist retained bounded reconnection only. It linked one post-gap identity on MOT20-01 and one on PETS in the development windows. Neither changed a crossing or dwell value.

The PETS black-coat trace reproduced tentative IDs 14, 16 and 18 at frames 19, 22 and 25. The target first became visible at frame 28. Even with the .78 confirmation limit, IDs 14 and 16 were rejected before confirmation and the target was still first visible at 28. At frames 34 and 37 there was no visible target match. At 40 a different recovered ID matched the target. A new tentative ID at 52 still failed to confirm after the detection ambiguity at 55. This separates confirmation failure at the gate from post-occlusion reassignment. Motion history exists only after measured observations, so the motion penalty cannot repair the missing evidence in those windows.

The historical PETS reference, both confirmation arms and reconnection each scored 1 TP / 0 FP / 3 FN (100% precision, 25% recall, .400 F1). The motion arm scored 0 / 0 / 4. PETS's one historical dwell interval uses the frozen track's position as its start anchor, and its observed duration error was under .001 s for frozen and reconnect and .857 s for both confirmation variants. These historical cases are outside development ranking.

## Locked validation

Frozen and bounded reconnection produced the same accuracy metrics. Neither night clip yielded an accepted reconnection. The table uses source-time measurements and the fixed M9.7A scoring rules. Both night clips use bounding-box oracles. Their scores are diagnostic.

| Sequence | TP / FP / FN | Precision / Recall / F1 | Observed dwell MAE (s) | WAPE | HOTA / IDF1 | ID switches / fragments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT20-03, 772 observations | 83 / 107 / 148 | 43.68% / 35.93% / .394 | .307 over 218 intervals | 24.92% | .4204 / .6269 | 900 / 3,717 |
| MOT20-05, 1,075 observations | 70 / 149 / 161 | 31.96% / 30.30% / .311 | .649 over 309 intervals | 36.13% | .3374 / .4578 | 2,322 / 7,338 |
| Pooled crossings | 153 / 256 / 309 | 37.41% / 33.12% / .351 | — | — | — | — |

Long-window dwell uses visible GT footpoints at visibility ≥.50, at least four consecutive sampled observations, and a gate-centered band of ±.07. Observed dwell credits time only between adjacent valid points from the same measured identity. Start anchors are matched one-to-one for each start frame within .030 normalized distance. Missing anchors are scored at zero measured duration (20/218 and 63/309). This preserves the denominator and avoids discarding the hardest tracks. The two historical MOT20 scenes retain the prior 4 TP / 2 FP / 5 FN (F1 .533) and five continuously observable dwell intervals with MAE 0 s for both arms. The paired 150-source-frame block bootstrap yielded [0, 0] pp for both WAPE differences. The locked association gain requirement remains unmet.

Measured prior endpoints and newly confirmed endpoints co-occurred on 521 observations of MOT20-03 and 882 of MOT20-05. Across those observations, no pair reached the .50 predicted-box IoU floor. The ambiguity margin never became the deciding rejection rule. The diagnostic counts endpoint availability before any identity transfer.

Cached tracker P95 was 9.63 ms frozen versus 9.95 ms reconnect on MOT20-03 and 13.74 ms versus 18.25 ms on MOT20-05. Median replay wall times were 5.75 versus 6.21 s and 12.19 versus 14.34 s. This times tracker and measurement preparation on cached arrays, separately from the fresh-process offline wall and frame-stage profile. The denser replay exceeded the 10% margin on both measures. Raw AP50 stayed fixed with the identical cached detections (.6396 and .5656 in M9.7B/C).

## Offline runtime and scientific evidence

Each 30-observation M7 workload used a fresh RTX 5050 Laptop GPU process, one warm-up and three measured repeats. Detector rows matched the corresponding archived detections exactly in all 24 executions. Wall and frame P95 values are the medians of the three measured repeats. Memory columns are peak PyTorch allocation, PyTorch reserve and sampled WDDM process dedicated usage.

| Workload | Frozen wall (s) / P95 (ms) | Reconnect wall (s) / P95 (ms) | Peak MiB, both arms |
| --- | ---: | ---: | ---: |
| MOT20-03 | 5.375 / 133.40 | 4.148 / 80.59 | 345 / 418 / 528 |
| MOT20-05 | 5.130 / 87.87 | 5.258 / 93.93 | 390 / 494 / 604 |
| PETS2009 | 3.293 / 104.95 | 3.707 / 114.75 | 389 / 494 / 604 |

The PETS wall median rose 12.6% and missed the 10% limit in this profile. Both night workloads stayed within the paired offline margin. All eligible scientific indicator states and calibration outputs matched in the nine measured candidate/reference pairs. This comparison covers the historical clips and the short offline memory profile. Sustained and live acceptance remain open.

## Independent held-out registration

Two prospects were reserved without opening frames for tuning or running inference. `MOT17-09-DPM-raw` is the official sparse street preview, 525 frames at 30 fps and 960×540. Downloaded SHA-256 is `44472faa5643b173fa9b0d4837d3018cd1f5c4a3f13ab4bc9f865cf552022f9d`. `MOT20-06` is the separate dense daytime test site, 1,008 original JPEGs at 25 fps and 1920×734. Its ordered frame/content SHA-256 is `49113cfec1beb38fdcf4f7f6d0550e62ad2098867e7a74ec43b1b3c26eafb185`. Source descriptions and the published approximate densities, 10.1 and 205.9 people per frame, informed the choice. The sparse copy is downscaled compared with the dataset listing. [MOT17 official archive](https://motchallenge.net/data/MOT17/) · [MOT20 official archive](https://motchallenge.net/data/MOT20/)

The local manifest `data/m97d/held-out/manifest.json` registers site groups, frame ranges, provenance, hashes, reference revision and annotation requirements. A custodian and two independent reviewers are still unavailable. No confirmation of repeated crossings, occlusion, gate brackets, dwell endpoints or 30-event coverage is possible yet. Both recordings remain unscored. A qualified held-out evaluation needs the reviewed labels and a frozen baseline scored with the custodian first.

## Configuration decision and reproduction

Keep frozen BoT-SORT .88 with its .70 confirmation pass, the frozen detector and fixed stride three. Bounded reconnection met the development guardrails but produced no locked gain. The detector, calibration gates, scientific thresholds, measurement evaluator, UI and security remained in place. Candidate live latency and sustained single-stream VRAM remain unverified. Promotion also requires independent human-reviewed crossings and dwell.

Use the CUDA-enabled interpreter and local API overlay selected by `start.ps1`. The two score commands use the M9.7B cache and preserve the split order. The profile example uses one fresh process and a warm-up plus three measured runs. Run it with `--trajectory-arm frozen` for the comparator.

```powershell
$gpu = (Resolve-Path '..\CrowdDNA\.venv-gpu\Scripts\python.exe').Path
$env:PYTHONPATH = "$(Resolve-Path data/m9/runtime-api);$(Get-Location)"
$env:PYG_HOME = (Resolve-Path data/m7/pyg-cache).Path
$scoreArgs = @('--cache','data/m97b','--historical','data/m97/frozen','--mot-root','../MOT20/MOT20/train',
  '--pets-gt','data/raw/pets2009/gt/gt.txt','--manual-mot','data/m96/integrity/heldout-hand-labels.json',
  '--manual-pets','data/m96/completion/real-footage-validation.json','--shortlist','data/m97d/shortlist.json')
& $gpu -m scripts.score_m97d_trajectory --phase development @scoreArgs --out data/m97d/development.json
& $gpu -m scripts.score_m97d_trajectory --phase validation @scoreArgs --out data/m97d/validation.json
& $gpu -m scripts.profile_m97b_tracker --trajectory-arm bounded_reconnect --clip data/m7/clips/MOT20-05.mp4 --historical data/m97/frozen --out data/m97d/profiles/MOT20-05-bounded_reconnect
```

Evidence and footage stay local in `data/m97d/`. SHA-256 digests for the shortlist, validation output and registration manifest are `77a7d679b2d9e0ab49675ab3ec083089c30f2b8ac00fbc32b6b8248be90dcbfe`, `a0343f69618d6ee7774bd3e32ff9f6ca2cc16896558861b3526ef48a19b5b4e8` and `8f36261b41be5ec007e14181e20ad7e1b9fc9b382a6ccad1a4b945f18f63016e`. [M9.7A protocol](CROWDNA_M9_7_PERCEPTION_BASELINE_AUDIT.md) · [M9.7B attribution](CROWDNA_M9_7_TRACKER_OPTIMIZATION.md) · [M9.7C detector and sampling](CROWDNA_M9_7_DETECTOR_OPTIMIZATION.md)
