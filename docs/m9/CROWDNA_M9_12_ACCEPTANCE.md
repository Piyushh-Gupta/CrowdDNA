# CrowdDNA M9.12 Predictive Intelligence & Anomaly Detection

## Closure scope

Predictive analytics extrapolates observed pedestrian occupancy at horizons of 5 to 30 seconds. The forecaster and anomaly indicators remain experimental. The existing deployment classifiers use synthetic or heuristic Fruin regime labels and are outside this validation. No perception configuration or model weights changed.

- Each invalid sample, source-time break, replay or tracking-epoch change, and geometry revision ends a continuity segment. Forecasts use only the latest valid contiguous history. The timeline breaks at the same boundaries. The anomaly baseline is causal and restarts with the segment.
- The authenticated analysis endpoint identifies completed uploads, historical recordings, active live telemetry, stale telemetry and unavailable telemetry. Paused or stale live observations lose current forecasts and anomalies. Stopped unrecorded sessions have no historical forecast. Recorded artifacts remain available through owner-scoped access.
- Predictive alert rules use camera-scene observations and require fixed sampling with explicit experimental-notification opt-in. Create and edit reject unsupported zone-specific rules, and the evaluator skips persisted rules with obsolete zone scopes. Analysis still supports a requested zone when authoritative occupancy exists.
- The predictive workspace cancels in-flight queries on source or parameter changes and checks response provenance before display. The benchmark groups results by input, sequence, split and horizon, with sample counts and empirical coverage.

## Forecast evaluation

The original 1 Hz experiment reported 71.4% and 83.8% interval coverage. That experiment used a different evaluator. The closure benchmark supersedes those numbers for the deployed predictor.

`python -m scripts.benchmark_m912_predictive --output data/m912-closure/paired-evaluation.json` runs the production job feature adapter, 30-point history window, `forecast_short_horizon()` and its deployed empirical residual-quantile intervals. Add `--pair SEQUENCE FIRST_GT_FRAME JOB_JSON` for each independently aligned, locally owned detector clip. Ground-truth inputs follow the deployed stride of three at the native source FPS. Each target comes from the independent annotation count at its matching source frame. Chronological holdouts score origins in the second half. Cross-sequence comparisons score after local causal warm-up, with Ridge fit only on other sequences. The deployed statistical forecaster has no cross-sequence training. Metrics include every supported 5, 10, 15, 20, 25 and 30 second horizon. The CLI JSON retains dataset, input, split, horizon, sample size, MAE, RMSE, sMAPE, and empirical PI80/PI95 coverage. Rows with no eligible origins have null metrics.

Ground-truth inputs cover MOT20-01, MOT20-02, MOT20-03, MOT20-05 and PETS2009-S2L1. The detector-estimate inputs use retained completed MOT20-05 and PETS2009-S2L1 clips. The 1,050-frame MOT20 clip runs at 25 FPS and the 315-frame PETS clip at 7 FPS. Both align from annotation frame 1, with decoded-frame checks at the start, middle and end. Detector scores measure combined perception and forecast error. Raw evidence stays local. The authenticated app benchmark exposes the ground-truth run.

| Model | Chronological ground-truth samples | MAE (people) | RMSE (people) | sMAPE | PI80 coverage | PI95 coverage |
|---|---:|---:|---:|---:|---:|---:|
| Deployed damped Holt | 6,456 | 22.726 | 32.444 | 22.37% | 12.9% | 17.9% |
| Last-value persistence | 6,456 | 18.395 | 23.271 | 19.71% | — | — |
| Damped linear trend | 6,456 | 29.556 | 42.860 | 28.04% | — | — |

The paired run scored 16,878 distinct input, sequence, origin and horizon windows across the two splits. Of 282 report rows, 239 have eligible windows. The following chronological 5-second results show the variation across datasets and input types. Coverage is empirical. The nominal levels are labels for the heuristic bands.

| Dataset and input | Samples | MAE (people) | RMSE (people) | sMAPE | PI80 coverage | PI95 coverage |
|---|---:|---:|---:|---:|---:|---:|
| MOT20-01 annotations | 30 | 3.914 | 5.340 | 7.68% | 26.7% | 40.0% |
| MOT20-02 annotations | 422 | 7.612 | 9.091 | 12.09% | 7.8% | 11.4% |
| MOT20-03 annotations | 359 | 12.915 | 16.694 | 8.27% | 14.2% | 16.4% |
| MOT20-05 annotations | 511 | 9.999 | 12.662 | 5.24% | 13.5% | 20.0% |
| PETS2009-S2L1 annotations | 121 | 0.794 | 0.977 | 17.54% | 63.6% | 88.4% |
| MOT20-05 detector estimates | 134 | 82.913 | 86.120 | 53.16% | 0.0% | 0.0% |
| PETS2009-S2L1 detector estimates | 41 | 1.029 | 1.448 | 20.54% | 61.0% | 73.2% |

## Verification

- The full backend suite passed 1,086 tests with the retained model checkpoint. Ruff 0.3.2 passed. The production frontend build passed, all 181 Vitest tests passed, and Oxlint reported the 14 existing warnings with zero errors.
- Independent review verified the deployed benchmark path and found legacy cadence and predictive alert eligibility gaps. Focused regressions cover legacy completed jobs, fixed and adaptive archive cadence, epoch and geometry boundaries, invalid observations, ownership, unsupported scopes, notification opt-in and delayed workspace responses.
- On 25 December 2026 IST, authenticated Edge QA exercised real MOT20-05 replay through loopback RTSP, archive selection, source switching, pause, and stop. Live analysis produced forecasts at 5, 10 and 15 seconds from a 24-observation history. The paused source retained 27 historical observations with no current forecast. The stopped unrecorded source reported unavailable. The screen recording and screenshots are in `data/m912-closure/qa-20261225-180658/`.
- Browser QA on the final workspace confirmed the legacy stride-three archive retained all 147 observations, showed five discontinuities and produced an experimental forecast from 28 trailing valid samples. Desktop and fresh 390 px dark-theme loads showed separate chart headings with no page overflow. Screenshots and tested source hashes are in `data/m912-closure/qa-20261225-180956/`.

## Limitations

The prediction bands substantially under-cover, and persistence has lower pooled error on these chronological holdouts. The clips validate occupancy extrapolation only. Safety outcomes, behavioral warning validity, and camera transfer beyond the paired clips remain unverified. Uncalibrated motion and density explanations describe image-space proxies. A source with too little contiguous history has insufficient data.
