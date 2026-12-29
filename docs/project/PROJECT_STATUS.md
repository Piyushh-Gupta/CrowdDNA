# Project status

> Current engineering baseline: M9.17 corrections at `fb48c1a`, as documented in the [acceptance report](../m9/CROWDNA_M9_17_CORRECTIONS_ACCEPTANCE.md). This status summarizes recorded evidence, not an independent rerun or deployment certification.

## Completed phases

- Foundations and M1–M6: ingestion, perception, tracking, graph/temporal research, API, measurement, validation and runtime foundations.
- M7–M8: operational integration and local live monitoring.
- M9: engineering implementation of authenticated product workflows, alerts, forecasting, queues, historical investigation, simulation, administration and evidence-grounded assistant, including corrective acceptance.

## Current phase

Documentation organization after M9 engineering closure. The maintained application is the React and FastAPI workstation on `develop`. See [README](../../README.md) and [M9 progress](../m9/M9_PROGRESS.md). The `main` branch is reserved for stable, verified releases.

## Remaining phases

- Fresh-clone, CPU/GPU and first-run local release verification.
- Outstanding live LLM provider validation using an authorized provider or local runtime.
- M10: controlled deployment and operational acceptance.
- M11: independent scientific validation and stable release.

## Implementation progress

The current engineering evidence is indexed in the [M9 milestone index](../m9/README.md). Earlier milestones are preserved under [M2](../m2/), [M3](../m3/), [M4](../m4/), [M5](../m5/), [M6](../m6/), [M7](../m7/) and [M8](../m8/).

## Roadmap progress

See the [current roadmap](ROADMAP.md) for the remaining sequence. Prior plans are kept in the [archive](../archive/).

## Production readiness

The M9.17 correction acceptance recorded 1,201 backend and 208 frontend tests passing, plus Ruff, frontend lint/build and three-role Windows browser QA. These results apply to the documented environment and commit. They do not establish public deployment readiness or independent scientific validity.

## Known technical debt

- Forecast interval calibration is pending; last-value persistence is the deployed default. Forecasts remain experimental.
- Field validation, external held-out datasets, independent human annotations and real-world queue accuracy remain incomplete.
- Live provider verification is pending; deterministic evidence synthesis is the safe default.
- Fresh-machine installation and hardware-specific dependency compatibility must be verified before deployment.
- Image-space proxies must not be represented as physical density or speed without valid calibration; simulation is synthetic.

## Future milestones

M10 and M11 remain pending. CrowdDNA must not be used as the sole basis for crowd-safety decisions. See the [roadmap](ROADMAP.md) and [scientific evidence in the README](../../README.md#engineering-and-scientific-evaluation).
