# M9.7A perception baseline audit

## Frozen reproduction

Fifteen fresh GPU runs on 11 December 2026, 23:34–23:35 IST, used develop `1b7fc75bf591cb4ce0346e61fb5e06b633943056`. Three discrete-tracking runs per clip processed 30 observations at source frames 1, 4, …, 88 from the existing 90-frame M7 clips. MOT20 runs at 25 fps and PETS S2_L1 View 001 at 7 fps. Each run matched its archived M7 reference exactly for raw detections, tracked MOT rows, and the full timeline including counts and scientific states. The table uses one copy of the identical accuracy output per clip. Timing and memory use all repeats.

The actual runtime was YOLOv8s, PyTorch CUDA FP32, batch 1, 1600 px, confidence 0.12, NMS IoU 0.65, maximum 1,000 detections. BoT-SORT used high/low/new thresholds 0.16/0.10/0.14, buffer 45, match 0.88 and score fusion off. The GPU was an RTX 5050 Laptop GPU with driver 592.27 and 8,151 MiB. PyTorch was 2.11.0+cu128, Ultralytics 8.1.29, TrackEval 1.3.0, SciPy 1.17.1 and OpenCV 5.0.0.93. YOLOv8s weights matched the M7 manifest SHA-256 `268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d`. [M7 performance manifest](../../crowdflow_dna/benchmark/manifests/m7_performance_summary.json)

| Sequence | Raw WAPE | Discrete WAPE | Detector AP50 | TrackEval HOTA / IDF1 | Detector FP / FN | TrackEval ID switches / fragments | Frame P95 ms | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT20-01 | 7.95% | 24.73% | .6689 | .5525 / .7137 | 225 / 338 | 5 / 25 | 53.87 | 388 / 494 |
| MOT20-02 | 6.32% | 19.97% | .6763 | .5663 / .7307 | 223 / 336 | 10 / 22 | 60.70 | 433 / 508 |
| MOT20-03 | 4.50% | 11.32% | .7401 | .5654 / .7792 | 517 / 570 | 22 / 52 | 72.76 | 564 / 634 |
| MOT20-05 | 21.23% | 41.02% | .5779 | .4520 / .6126 | 749 / 2,542 | 73 / 163 | 62.42 | 694 / 760 |
| PETS2009 | 13.07% | 15.69% | .9092 | .4729 / .6383 | 26 / 8 | 12 / 11 | 45.69 | 825 / 886 |

WAPE divides the sum of absolute frame errors by the sum of reference people. AP50 uses confidence-ranked raw detections and the existing ignore handling. TrackEval uses aligned tracked boxes, with HOTA averaged over localization thresholds. Frame P95 is the median of each run's profiled frame-processing P95, excluding source decode and final encode. Median end-to-end job times in table order were 4.65, 4.11, 3.13, 3.57 and 1.81 s. VRAM is the maximum PyTorch allocator peak across runs in the shared benchmark process, where workspaces and reserved pools can persist across clips. The measurements cover short CFR clips processed offline in one process. [TrackEval](https://github.com/JonathonLuiten/TrackEval) · [M7 benchmark scope](../m7/CROWDNA_M7_BENCHMARK_RESULTS.md)

## Failure analysis

- **Dense detection and occlusion.** The one-to-one IoU ≥0.50 diagnostic on the four MOT20 clips missed 2,546/4,505 (56.5%) low-visibility annotations below 0.50, 730/3,234 (22.6%) at 0.50–<0.80, and 486/3,405 (14.3%) at ≥0.80. These are annotation visibility bands. On MOT20-05, 1,237 of 1,688 low-visibility misses still had a best box IoU of 0.10–<0.50 and 248 competed for a box at ≥0.50. Lower detection thresholds alone cannot resolve localization or shared-box conflicts.
- **False positives and count cancellation.** The published FP table uses confidence-ranked AP matching. A separate one-to-one overlap diagnostic classified 479 MOT20-05 unmatched boxes as subthreshold overlap, 170 as duplicate or assignment conflict, 84 as low/no overlap with active people, and 440 as overlaps with ignored annotations. It does not visually establish whether a low-overlap box represents background or an unannotated person. MOT20-03 raw count averaged +2.3 people despite 517 FP and 570 FN under AP matching. Overcounts and undercounts can cancel. On MOT20-05 raw bias was −45.1 people and the final discrete estimate averaged −87.1. The tracker lacked an IoU ≥0.50 match in 702 MOT20-05 person-observations where a detector match existed. Table ID switches and fragments are TrackEval outputs. A separate geometry-only pairing diagnostic found 54 GT IDs with multiple matched track IDs and 104 with internal match gaps on that clip.
- **PETS crossing attribution.** Ran the production finite-line evaluator with the existing signpost endpoints and deadband (0.008 normalized units). The table follows reference ID 19 through the three black-coat windows. Box-to-person association uses IoU ≥0.30 solely for this diagnostic.

| Evidence fed to production evaluator | Crossing confirmation frames |
| --- | --- |
| Native GT footpoints | 25, 40, 53 |
| GT footpoints on production stride 3 | 25, 40, 55 |
| Detector boxes with oracle identity, independent best IoU | 25, 43, 55 |
| Detector boxes with oracle identity, scene-wide one-to-one association | 25, 43 |
| Actual tracker IDs / tracker boxes relabeled with oracle ID while preserving gaps | None in either run |

At the first crossing, high-overlap detections at 19, 22 and 25 had no track match. The second has weak/missing detector overlap at 31/34, missing tracking at 34/37 and an ID change from 18 to 3. The detector's source-40 confirmation shifts to 43 near the deadband. At the third, a detector box remained at frame 52 (IoU .560) while the best track IoU was .088. At 55 the best detector box overlaps the target (.518) but is assigned away by one-to-one matching. This explains why the earlier independent best-IoU method recovered a third detector-only crossing and the stricter method did not. Three oracle crossings survive stride 3, with a two-frame delay on the last. Neither identity relabeling nor changing the matching scorer restores missing tracked observations. The evaluator correctly declines transitions across unknown gaps. Individual attribution is specific to this short clip. [M9.6 operational validation and annotation provenance](CROWDNA_M9_6_OPERATIONAL_VALIDATION.md)

| Existing manual label set, rescored against fresh tracks | TP / FP / FN | Precision / Recall / F1 |
| --- | ---: | ---: |
| PETS signpost | 1 / 0 / 3 | 100.0% / 25.0% / 40.0% |
| MOT20-01 gate | 2 / 0 / 1 | 100.0% / 66.7% / 80.0% |
| MOT20-03 gate | 2 / 2 / 4 | 50.0% / 33.3% / 40.0% |
| Both MOT20 gates | 4 / 2 / 5 | 66.7% / 44.4% / 53.3% |

The two MOT20 gates stay below every M9.6 crossing requirement, including its 10-event minimum. Five ambiguous brackets were outside scored labels and contained no unmatched predictions. The M9.6 dwell result remains evidence for five continuously observable intervals, with no new dwell or field claim from these runs.

## Experiment protocol

**Splits.** Group by site, camera, recording and overlapping activity before exposing labels. All past M5–M9.6 footage and reports have already been seen. For M9.7 candidate work, use the MOT20-01/02 station group and PETS S2_L1/S2_L2 View 001 as development. PETS S2_L2 can enter metrics once its annotations are verified. Reserve the MOT20-03 and -05 night sequences together as locked validation. The first 90 frames of each reported clip stay a historical regression suite. Use the remaining annotated validation footage for the locked decision and never move sequence chunks or related cameras between partitions. The held-out test is a separately acquired, custodian-locked set of at least two previously unreviewed site/camera groups, one sparse with repeated or occluded crossings and one dense with sustained occlusion. Before any candidate run, register recording IDs, source ranges, hashes, fps, site grouping, label reviewers and scorer version, and score the frozen baseline with the custodian. No such held-out set was verified for M9.7A. The official MOT20 test split may supplement qualitative failure review. Its evaluation service is closed, so it cannot substitute for an independently labeled holdout. [MOT20 authors’ split description](https://arxiv.org/abs/2003.09003) · [MOTChallenge archive](https://motchallenge.net/data/MOT20/)

**Paired runs.** Cache all candidate-independent boxes by model/config hash, decoder and exact source frame. Record weights, options, source/GT fingerprints, frame maps, device, versions and seed where supported. Run frozen versus one change at a time on identical CFR frames, fixed stride three and exact timestamps. Keep zero-person and unsuccessful frames visible. A dropped/invalid frame is a missing measurement and breaks continuity. Report its rate separately. Re-score sampling diagnostics on exact intersections and report the native-frame oracle, effective sample coverage and confirmation delay. Report per-sequence and per-group results and sequence/block uncertainty. Avoid treating adjacent frames as independent. Score raw detections and tracked output separately with existing MOT ignore rules and TrackEval. Two reviewers independently label finite-line direction, source frame brackets, position, ambiguity and observed endpoints before consensus. Match each prediction and label at most once. Separate ambiguous intervals and require zero unsupported gap, jitter or endpoint crossings.

| Candidate acceptance on locked validation and one-time holdout | Gate |
| --- | --- |
| Final discrete count WAPE | No group worsens more than 1.0 percentage point. A detector candidate must improve dense-group raw WAPE by ≥2.0 points or AP50 by ≥.02. |
| Raw detector AP50 | No group drops more than .005. Report dense visibility bins, ignored overlaps, and FP/FN alongside AP50. |
| TrackEval HOTA and IDF1 | No group drops more than .01 on either. An association candidate must gain ≥.02 on HOTA or IDF1, or ≥.10 absolute crossing F1 in the locked validation. |
| Crossings | Precision ≥90%, recall ≥80%, F1 ≥85%. Require at least 30 scored events across at least two site/camera groups for the final gate, with both directions and repeated crossings. Report TP/FP/FN per site. The M9.6 controlled invariants and observed-dwell MAE ≤0.50 s remain in force. |
| Latency | Paired profiled P95 and median offline wall time each ≤110% of frozen, per workload. Separately retain warm first-result ≤2 s and supported fixed replay receipt-to-display P95 <500 ms on the same device. Use initialized one-stream runs, at least 3 timed repetitions, and ≥100 steady browser observations per replay. |
| VRAM | Paired peak allocated and reserved each ≤115% of frozen, and process peak <80% of usable device VRAM during load and a sustained single-stream run. Warm and reset counters per scenario in fresh processes, record allocated/reserved and device-level usage separately, and reject OOM or CPU fallback. |

Lock gates before seeing any candidate results. Pause selection if a group or held-out gate is missing. Keep calibration gating, experimental labels, fixed sampling and scientific evidence behavior identical. Candidate changes to scientific numeric inputs require the existing M6–M9.6 regression checks and separately reported evidence effects.

**Prioritized experiments for later phases.**

1. Replay identical frozen detections through the current tracker and one tracker-only comparator, starting with the repository's existing TwoStageByteTracker. Separate birth/confirmation, association and post-occlusion gaps using cached rows and explicit reject/match logs. Use detector-oracle-ID with one-to-one assignment as a diagnostic upper bound under that matching rule.
2. Run the same detector at fixed alternate stride or phase diagnostically and compare with the full-cadence oracle and same-frame tracking outputs. Characterize whether additional measured observations resolve specific gaps before evaluating any deployment cost. No interpolation across unknown observation gaps.
3. Test the frozen detector with tiled inference and explicit merge/NMS on development scenes as a small-box and crowd-overlap hypothesis. Compare one licensed, provenance-checked person detector only after the fixed-tracker experiment. Keep detector resolution, input policy or model as one independent comparison at a time.
4. Combine the best detector and tracker variants only after isolated validation, then run the held-out test once. Include sparse guardrails for false positives and the sustained live/VRAM gates.

## Reproduce

Use the maintained `start.ps1` GPU interpreter and dependency overlay with the repository root on `PYTHONPATH`. The benchmark requires the M7 clips/assets and the local public training annotations. Preserve the archived M7 references. Pick a new output directory if the first one already exists.

```powershell
$gpu = (Resolve-Path '..\CrowdDNA\.venv-gpu\Scripts\python.exe').Path
$env:PYTHONPATH = "$(Resolve-Path data/m9/runtime-api);$(Get-Location)"
$env:PYG_HOME = (Resolve-Path data/m7/pyg-cache).Path
& $gpu scripts/benchmark_m7.py --source . --out data/m97/frozen --profile --repetitions 3 --mode discrete_tracking data/m7/clips/MOT20-01.mp4 data/m7/clips/MOT20-02.mp4 data/m7/clips/MOT20-03.mp4 data/m7/clips/MOT20-05.mp4 data/m7/clips/PETS2009.mp4
& $gpu -m scripts.audit_m97_perception --runs data/m97/frozen --m7-reference data/m7/m7-final --mot-root ../MOT20/MOT20/train --pets-gt data/raw/pets2009/gt/gt.txt --manual-mot data/m96/integrity/heldout-hand-labels.json --manual-pets data/m96/completion/real-footage-validation.json --out data/m97/baseline.json
```

Raw output stays local in `data/m97/`. `frozen/runs.jsonl` contains clip hashes and profiling metrics, each capture contains runtime metadata, and `baseline.json` contains per-repeat scores, parity and bracket evidence. SHA-256 for the run log and baseline, respectively, is `66441f34105976dda5cee144fb0bb5a7d987d364b2e1436df9f0c177f1e7529a` and `221b196090829aa1c3cb3a3087c7182aebe6015486fb8597b785d32a579063fa`.
