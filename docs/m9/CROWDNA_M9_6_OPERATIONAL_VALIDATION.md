# M9.6 operational validation

## Measurement integrity gates

The PETS signpost sequence is the diagnostic set. The held-out set uses other camera scenes and stays out of evaluator tuning. A crossing matches one labeled transition in the correct direction within its annotated frame window. Each prediction and label can match once. Ambiguous intervals are reported separately from scored labels. Crossing acceptance requires at least 10 scored held-out crossings across two scenes, precision ≥90%, recall ≥80%, and F1 ≥85%. Dwell acceptance requires MAE ≤0.50 s across at least five observed intervals with visible endpoints. The controlled gap and endpoint fixtures require zero false crossings, and censored dwell is scored only over its observed interval.

## Controlled ground truth

| Fixture | Expected and observed |
| --- | --- |
| Two vertical finite lines, two tracking positions per timestamp | An interior trajectory crosses each line once in each direction. A second trajectory passing both infinite line extensions produces zero counts. |
| Boundary jitter inside the deadband | Jitter produces zero extra transitions for the lines and zone. |
| Track approaches near a line endpoint and goes around it | Zero crossings, even though a chord between the first and last track points would intersect the segment. |
| Restricted polygon and known 100 ms source steps | One entry, one exit and 0.30 observed person-seconds. |
| Capacity at one person with two visible tracks | One capacity alert while above capacity. An occluded track and an observation gap produce zero inferred crossings or dwell intervals across the unknown period. |
| Simple and self-intersecting polygons | A simple concave polygon passes validation. A self-intersecting polygon is rejected. |

Tests feed explicit ground-truth track positions to the production backend evaluator. They establish geometry and elapsed-time semantics given those positions. Camera, detector, identity assignment, perspective, occlusion and sampling can introduce additional measurement error. Person-seconds are totals across visible, continuously observed tracks. First sighting inside a restricted zone produces a presence alert. Entry and exit rate windows cover the last 60 seconds of the source-aligned session clock.

## Manually reviewed real footage

Reviewed frames 1–88 of PETS2009 S2_L1 View 001 at the existing three-frame sampling cadence. The contact sheets mark the finite gate at pixel x=440 from y=185 to y=365, along with the yellow zone and gate deadband. Visual footwear positions bracketed the crossing windows before comparison with the frozen M7 MOT tracks through the production M9.6 evaluator.

| Case | Manual observation | Evaluator outcome |
| --- | --- | --- |
| Pedestrian in blue jeans by the pole | A to B between frames 19–22 | Matched at frame 22 |
| Repeated pedestrian in a black coat | A to B at frames 22–25, B to A at 37–43, A to B at 49–58 | Missed all three windows. The signpost and overlapping people interrupted track continuity. Some samples were inside the deadband |
| Right-censored subject with a white bag | Visible within the zone from frames 61–88, a 3.857 s observed interval | 3.857 s measured for the matched track. Error was below 0.001 s over the selected interval |

The short clip yielded one match, three misses, and zero unmatched predicted crossings in the earlier review. The manually bracketed transitions near occlusion are less certain than the clear crossing. The dwell figure covers one observed interval. Field crossing reliability remains open.

### PETS diagnosis

| Input for the black-coat subject | Confirmed crossing frames | Finding |
| --- | --- | --- |
| Dataset track at native cadence | 25, 40, 53 | All three manually bracketed transitions survive the evaluator |
| Dataset track at production stride three | 25, 40, 55 | Sampling delayed the last confirmation by two source frames |
| Frozen detector boxes matched to the dataset identity at IoU ≥0.30 | 25, 43, 55 | Detector evidence survives all three windows. Near-boundary evidence delayed the middle confirmation by one sampled observation relative to the sampled oracle |
| Frozen tracked boxes | None | No associated track at the first gate bracket. The second has overlap below the match threshold at frames 34 and 37 and changes from track 18 to 3. The third loses the association at frame 52 and resumes under track 18 |
| Matched tracking boxes relabeled with the oracle identity, preserving missing samples | None | Renaming fragments cannot create observations in missing intervals |

The deadband remained 0.008 normalized units. The comparison retains the frozen detector, tracker, and sampling configuration. Consecutive observations now establish the finite intersection directly, including an exact on-line sample. Missing observations still break continuity.

### Held-out scoring

MOT20-01 is an indoor station concourse. MOT20-03 is an outdoor night scene with exposure changes and overlapping pedestrians. Manually bracketed crossings were compared with frozen discrete-tracking output using one-to-one frame, direction and position matching. Five ambiguous brackets were recorded separately. None contained an unmatched prediction. Dwell intervals were observed windows selected by a visual footpoint anchor before evaluating the corresponding track.

| Held-out scene | TP | FP | FN | Precision | Recall | F1 | Dwell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MOT20-01 | 2 | 0 | 1 | 100.0% | 66.7% | 80.0% | Two intervals, 0.000 s MAE |
| MOT20-03 | 2 | 2 | 4 | 50.0% | 33.3% | 40.0% | Three intervals, 0.000 s MAE |
| Combined | 4 | 2 | 5 | 66.7% | 44.4% | 53.3% | Five intervals, 0.000 s MAE |

All crossing thresholds missed, including the 10-event minimum. The five selected dwell windows met the dwell gate. They were continuously observable portions and provide limited evidence about full visits or heavy occlusion. The held-out scenes were scored without threshold tuning.

Scored annotations — `data/m96/completion/real-footage-validation.json` (local evidence; not tracked) · Contact sheet 1 — `data/m96/completion/pets-annotation-1.jpg` (local evidence; not tracked) · Contact sheet 2 — `data/m96/completion/pets-annotation-2.jpg` (local evidence; not tracked) · Contact sheet 3 — `data/m96/completion/pets-annotation-3.jpg` (local evidence; not tracked)

PETS diagnostic tracks and stages — `data/m96/integrity/pets-diagnosis.json` (local evidence; not tracked) · Held-out manual labels — `data/m96/integrity/heldout-hand-labels.json` (local evidence; not tracked) · Held-out scoring — `data/m96/integrity/heldout-results.json` (local evidence; not tracked)

## Clock and safety boundaries

- Replay live-session differences use source PTS when provided by the capture path. Webcam and network stream fallback uses the workstation receipt clock. Offline source replay aligns sampled source indices with nominal FPS and requires CFR for dependable frame alignment.
- Browser receipt-to-paint starts at the workstation’s decoded frame receipt and excludes transport and camera sensor delay. Lossy browser or recorder delivery has no bearing on measurement. Invalid or skipped source observations fail closed for continuity.
- Capacity, restricted-zone and counting evidence refer to operator geometry. Experimental CrowdDNA indicators retain the M6–M9.5 labels and calibration safeguards. Fixed sampling remains the default. Adaptive sampling failed M8 matched-frame parity and experimental notifications remain gated.
- Archived files, report generation and authentication continue through the original endpoints. The upload preview is deliberately lossy. The final inference result keeps its complete timeline, tracked boxes and outputs.
- Camera pause and recovery invalidate track continuity. Server runs retain the geometry revision and clock. Playback or seeking does not change measurement.
