# M9.7B tracker optimization evidence

The M9.7A acceptance thresholds and splits govern this audit. This file records the development shortlist rule, tracker-only experiments, and the evidence for the final disposition.

## Experiment design

- Development uses MOT20-01/02 and PETS S2_L1 View 001. Validation uses MOT20-03/05. The scored windows in both phases start at source frame 91 and use the original stride-three phase through the end. Frames 1–90 are a separate historical regression, including the existing manually bracketed gates. PETS S2_L2 stays outside scoring because matching annotations were unavailable. Validation JPEGs may be cached before the shortlist since capture has no tracker or annotation feedback.
- Compare frozen BoT-SORT, the existing production-path TwoStageByteTracker wrapper with zero extrapolation grace, and BoT-SORT with one change at a time. The changes are high confidence .16 → .14, association cost limit .88 → .84 or .92, lost buffer 45 → 60, and score fusion off → on. Retain detector settings, stride, clocks and all other tracker settings. The ByteTrack wrapper comparison changes the Kalman state and cost together. The BoT-SORT fusion toggle isolates the cost component.
- Development ranking uses both guardrail families. First rank configurations that satisfy the per-sequence WAPE, HOTA and IDF1 noninferiority margins from M9.7A. Rank by the average of HOTA and IDF1 changes across the station group and the PETS group, giving each group equal weight. Use WAPE as the tie-breaker. Carry the highest-ranked BoT-SORT change and the existing TwoStage comparator into locked validation as diagnostic comparisons. A development ranking does not constitute acceptance.
- Score human crossings only on the existing historical brackets. For the locked-night clips, use a separate bounding-box oracle diagnostic at the registered fixed gates in the runner. It matches the same directional event within one sampled interval and .035 normalized horizontal units of the oracle. Those box-derived events do not substitute for independently reviewed crossing labels.
- During development, an identical result after toggling the BoT-SORT fusion flag prompted a source audit. The pinned Ultralytics implementation fuses scores unconditionally. Keep the toggle as a negative control. Add direct IoU cost as a development-only experiment so the operational effect of fusion can be tested separately. An exact no-op control is ineligible for the shortlist.

## Development rankings

The short M7 parity clips reproduced all frozen tracking rows exactly on the same cached detections. The longer JPEG inputs use the frozen YOLOv8s CUDA FP32 detector, 1600 px, confidence .12, NMS .65, batch 1 and stride three. The detector weights, decoding path and source-image hashes are recorded in the caches. The longer JPEG scores should be compared within this audit since the historical inputs were compressed clips.

| Rank | Configuration | Mean Δ HOTA/IDF1 | Mean Δ WAPE (pp) | Development guardrails |
| ---: | --- | ---: | ---: | --- |
| 1 | BoT-SORT association cost .92 | +.0196 | −1.22 | Pass |
| 2= | Frozen BoT-SORT .88 | .0000 | 0.00 | Reference |
| 2= | BoT-SORT fusion flag on | .0000 | 0.00 | Exact no-op control |
| 4 | BoT-SORT high confidence .14 | −.0014 | +0.11 | Pass |
| 5 | BoT-SORT lost buffer 60 | −.0021 | −0.03 | Pass |
| 6 | BoT-SORT direct IoU cost | +.0070 | −4.85 | Fail, MOT20-02 IDF1 −.0131 |
| 7 | TwoStageByteTracker | −.0255 | +0.75 | Fail, count and association guardrails |
| 8 | BoT-SORT association cost .84 | −.0374 | +5.94 | Fail, count and association guardrails |

The table gives the station and PETS groups equal weight. The .92 change improved WAPE by 2.42, 2.05 and 0.21 points on MOT20-01, MOT20-02 and PETS respectively. Its strongest changes were on PETS, with HOTA +.0267 and IDF1 +.0467. Both the .92 change and the unfused IoU diagnostic improved the existing PETS manual score from 1 TP / 0 FP / 3 FN to 3 TP / 0 FP / 1 FN (F1 .857). TwoStageByteTracker reproduced the frozen PETS crossing score.

## Failure attribution

- **Birth and confirmation.** In the PETS black-coat window, frozen BoT-SORT's matched detections at frames 19, 22 and 25 had confidences .850, .858 and .787. They seeded successive tentative IDs 14, 16 and 18. Each prior tentative ID was rejected the next observation, and ID 18 was first visible at frame 28. This is a confirmation failure despite strong detector support. The .92 arm had a continuously visible match to ID 1 across frames 19–28.
- **Association and recovery.** Frozen ID 18 was lost at frame 34. One-to-one detector matching was absent at 31 and 34, and the target was assigned to tentative ID 26 at 37. It matched a recovered ID 3 at 40. At frame 52 the target's .840 detection seeded tentative ID 31 as ID 3 was lost. Frame 55 lacked unique detector support and ID 31 was rejected. Identity bookkeeping can retain internal recovery candidates but the evaluator requires measured consecutive support. The regression fixture confirms both wrappers can restore an ID after one observed empty frame without outputting a box in that frame. An invalid/missing source interval resets replay identity and blocks a crossing across the gap.
- **Effective score cost.** Ultralytics 8.1.29 calls score fusion unconditionally for both distance functions. The pinned behavior is verified by the identical development outputs and a regression that checks the cost matrix. The .92 setting changes the main cost limit from .88 to .92. It leaves the implementation's .50 second pass and .70 confirmation cutoffs intact. A larger cost limit admits more matches in the main pass. The IoU-only comparison shows that eliminating fusion can improve count coverage while losing identity accuracy.

## Historical manual crossings

| Gate | Frozen TP / FP / FN | .92 TP / FP / FN | TwoStage TP / FP / FN | Frozen → .92 F1 |
| --- | ---: | ---: | ---: | ---: |
| MOT20-01 | 2 / 0 / 1 | 2 / 0 / 1 | 2 / 0 / 1 | .800 → .800 |
| MOT20-03 | 2 / 2 / 4 | 3 / 1 / 3 | 2 / 2 / 4 | .400 → .600 |
| PETS signpost | 1 / 0 / 3 | 3 / 0 / 1 | 1 / 0 / 3 | .400 → .857 |

The two MOT20 gates together reached 83.3% precision, 55.6% recall and .667 F1 with .92. PETS precision was 100% and recall was 75%, below the 80% recall floor. These are previously reviewed windows in the historical regression partition. The independent crossing gate remains open.

## Locked night validation

| Sequence | Tracker | WAPE | HOTA / IDF1 | ID switches / fragments | Tracker P95 ms | Box-oracle TP / FP / FN | Proxy F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT20-03 (772 observations) | Frozen | 24.92% | .4204 / .6269 | 900 / 3,717 | 31.91 | 83 / 107 / 148 | .394 |
| MOT20-03 | BoT-SORT .92 | 22.92% | .4259 / .6341 | 972 / 3,911 | 33.79 | 90 / 108 / 141 | .420 |
| MOT20-03 | TwoStageByteTracker | 25.60% | .4035 / .5927 | 917 / 3,839 | 34.30 | 81 / 106 / 150 | .388 |
| MOT20-05 (1,075 observations) | Frozen | 36.13% | .3374 / .4578 | 2,322 / 7,338 | 10.86 | 70 / 149 / 161 | .311 |
| MOT20-05 | BoT-SORT .92 | 33.44% | .3422 / .4662 | 2,522 / 7,775 | 10.40 | 78 / 166 / 153 | .328 |
| MOT20-05 | TwoStageByteTracker | 37.00% | .3215 / .4321 | 2,418 / 7,639 | 9.08 | 71 / 136 / 160 | .324 |

Group WAPE pools absolute count errors and reference people across both sequences. It was 32.45% frozen, 29.99% for .92 and 33.26% for TwoStageByteTracker. Group HOTA and IDF1 use equal sequence weights. For .92 they rose by .0052 and .0078, short of the .02 improvement threshold. The box-oracle crossing F1 rose from .351 to .372, and .92 added 272 ID switches and 631 fragments. TwoStageByteTracker lost .0164 HOTA and .0300 IDF1 relative to frozen, exceeding both .01 loss limits. Raw AP50 was identical for all comparisons (.6396 on MOT20-03 and .5656 on MOT20-05) because every tracker received the same boxes. The matching process included all valid sampled frames, plus failed-observation reporting. The cache had zero invalid observations in the scored night windows. Tracking metrics use TrackEval 1.3.0. Tracker P95 measures update time in cached replay, separate from the offline pipeline profile below.

## Runtime and scientific evidence

The offline profile used the RTX 5050 Laptop GPU and the pinned Ultralytics 8.1.29 implementation. The environment used the repository's SciPy assignment fallback in place of native LAP. Each table cell shows median job wall seconds and median profiled frame P95 milliseconds across three warm runs. The detector outputs exactly matched the archived M7 boxes in all 36 executions including warm-ups. An unrelated GPU workload overlapped the night-clip profiles. Shared device measurements reached 96% utilization with 5,359 MiB in use. This limits attribution of the MOT20-03 latency miss to the tracker alone.

| Historical workload | Frozen wall / P95 | .92 wall / P95 | TwoStage wall / P95 | Peak allocated / reserved / process MiB |
| --- | ---: | ---: | ---: | ---: |
| MOT20-03 | 5.907 / 174.04 | 8.435 / 214.14 | 8.000 / 204.24 | 344.92 / 418 / 527.5 |
| MOT20-05 | 10.479 / 252.84 | 10.320 / 250.76 | 7.935 / 216.21 | 390.45 / 494 / 603.5 |
| PETS2009 | 1.800 / 42.07 | 1.667 / 38.97 | 1.703 / 38.86 | 432.28 / 508 / 617.5 |

MOT20-03 exceeded the 110% wall and P95 limits for both alternatives in the first profile. After device utilization returned to 0% at idle, a reversed-order MOT20-03 repeat measured frozen at 2.685 s / 58.26 ms and .92 at 2.708 s / 57.74 ms. Both measures met the paired margin in the quiet repeat. Allocations, reservations and WDDM dedicated process peaks were identical between configurations in the original short profiles. The sustained single-stream VRAM, warm browser first-result and live receipt-to-display gates remain unverified for the candidates.

The offline runs also fed candidate tracks into the frozen science pipeline. In the paired historical M7 state comparison, .92 yielded 96.6% divergence agreement on MOT20-03, 6.7% occupancy and 84.2% accumulation agreement on MOT20-05, and 58.6% counter-flow and 65.5% divergence agreement on PETS. These percentages compare states on eligible frozen frames, with only 30 sampled frames per clip. Different measured track inputs changed the states, while the calibration gates, algorithms and experimental labels stayed fixed. Candidate scientific parity remains open.

## Configuration decision

Retain production BoT-SORT with association cost limit .88. Keep .92 as the leading experimental configuration. Its count improvement and partial crossing gains came with more identity switches and fragmentation, and it missed the locked association improvement requirement. TwoStageByteTracker failed the association loss guardrails. Independent held-out footage and consensus crossing labels are still pending. Promotion requires the existing held-out, scientific and live-runtime gates.

## Reproduce

Use the maintained GPU interpreter and API overlay configured in `start.ps1`. Each capture and profile destination should be fresh. The development-only direct-IoU arm ran separately after the fusion flag investigation. Detection caches, per-frame rejection traces and profile artifacts are stored locally under `data/m97b/`. Source JPEGs and annotations remain in their existing dataset directories. The results are scoped to the cache digests and the archived reference inputs from M9.7A.

```powershell
$gpu = (Resolve-Path '..\CrowdDNA\.venv-gpu\Scripts\python.exe').Path
$env:PYTHONPATH = "$(Resolve-Path data/m9/runtime-api);$(Get-Location)"
$env:PYG_HOME = (Resolve-Path data/m7/pyg-cache).Path
& $gpu -m scripts.cache_m97b_detections --mot-root ../MOT20/MOT20/train --pets-images data/raw/pets2009/S2_L1_View_001 --out data/m97b
$benchmarkArgs = @('--cache', 'data/m97b', '--historical', 'data/m97/frozen',
  '--mot-root', '../MOT20/MOT20/train', '--pets-gt', 'data/raw/pets2009/gt/gt.txt',
  '--manual-mot', 'data/m96/integrity/heldout-hand-labels.json',
  '--manual-pets', 'data/m96/completion/real-footage-validation.json')
& $gpu -m scripts.benchmark_m97b_tracker --phase development @benchmarkArgs --out data/m97b/development.json
& $gpu -m scripts.benchmark_m97b_tracker --phase validation --candidate bot_match_092 --candidate two_stage @benchmarkArgs --out data/m97b/validation.json
foreach ($scene in @('MOT20-03', 'MOT20-05', 'PETS2009')) {
    foreach ($candidate in @('frozen', 'bot_match_092', 'two_stage')) {
        & $gpu -m scripts.profile_m97b_tracker --candidate $candidate --clip "data/m7/clips/$scene.mp4" --historical data/m97/frozen --out "data/m97b/profiles/$scene-$candidate"
    }
}
```

The locked step uses the development shortlist. The profile runner starts a fresh process per scenario, warms once and times three offline repeats. It verifies that raw detections exactly match their corresponding archived cache for every repeat. PyTorch allocation and reserve peaks are distinct from the Windows WDDM sampled dedicated process usage. The results were scored on 12 December 2026 IST. SHA-256 for `shortlist.json` is `6226e20b7e60c53b92ddab32fd6b10ad9ff44a2e2c6e2b03998d55280ba83b27`. The `validation.json` digest is `a66553a1d63e683b7780cf8a71c55906e1d57f4edc13b7a4b30f267007c93501`.
