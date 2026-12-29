# CrowdDNA documentation

[Project README](../README.md) · [Current status](project/PROJECT_STATUS.md) · [Roadmap](project/ROADMAP.md)

Start with the README for the maintained local workstation, screenshots, setup and scientific boundaries. This index separates current guidance from milestone evidence and older engineering records.

## Start here

| Need | Where to look |
|---|---|
| Install, run and explore the product | [README quick start](../README.md#quick-start) |
| Maintain accounts, cameras, storage, backup and assistant providers | [M9 operations guide](operations/CROWDNA_M9_OPERATIONS_GUIDE.md) |
| Understand current progress and pending work | [Project status](project/PROJECT_STATUS.md) · [Roadmap](project/ROADMAP.md) |
| Understand the system and model design | [README architecture](../README.md#architecture) · [Foundational architecture](architecture/ARCHITECTURE.md) · [Decisions](architecture/DECISIONS.md) |
| Find recent validation evidence | [M9 evidence index](m9/README.md) · [M9.17 corrections](m9/CROWDNA_M9_17_CORRECTIONS_ACCEPTANCE.md) |
| Contribute and review | [Contributing](../CONTRIBUTING.md) · [Workflow](contributing/WORKFLOW.md) · [Coding standards](contributing/CODING_STANDARDS.md) · [Agent guide](../AGENTS.md) |
| Report a vulnerability | [Canonical security policy](../SECURITY.md) |

## Documentation map

| Directory | Contents and scope |
|---|---|
| [getting-started/](getting-started/) | Onboarding, development, glossary, support and FAQ; follow the README for maintained setup |
| [architecture/](architecture/) | Architecture, dependency, subsystem and decision documents |
| [api/](api/) | API contracts, reference and design guidance; use the maintained service's OpenAPI for current endpoints |
| [contributing/](contributing/) | Workflow, standards, testing, team and review policies |
| [operations/](operations/) | M9 operations, export, security and legacy operations/deployment guidance |
| [research/](research/) | Experiments, reproducibility, calibration and model export |
| [project/](project/) | Current status and roadmap |
| [adr/](adr/) | Numbered architecture decision records |
| [engineering/](engineering/) | Historical engineering handovers, audits and validation |
| [implementation/](implementation/) | Earlier implementation plans and project-management evidence |
| [deployment/](deployment/) | Historical deployment reports, not M10 acceptance |
| [archive/](archive/) | Superseded plans, status snapshots, prior policies and original reference documents; [old-to-new path map](archive/RELOCATION_MAP.md) |
| [assets/](assets/) | README screenshots and documentation media |

## Milestone records

The original milestone directory scheme is retained because repository code and data manifests already rely on it. Reports that were formerly at the root now live with the corresponding milestone. Historical conclusions apply only to their recorded baselines.

| Milestone | Records |
|---|---|
| M2 | [Dataset, modelling and validation](m2/) |
| M3 | [Data and measurement contracts, calibration, perception, acceptance](m3/) |
| M4 | [Real-world validation and reliability](m4/) |
| M5 | [Scientific and deployment-readiness audits](m5/) |
| M6 | [Scientific foundations, measurement and calibration](m6/) |
| M7 | [Performance and accuracy parity](m7/) |
| M8 | [Integration, monitoring and reliability](m8/) |
| M9 | [Workstation, operational intelligence, security and assistant](m9/README.md) |

## Path-sensitive files and evidence

- [BASELINE_RESULTS_TEMPLATE.md](BASELINE_RESULTS_TEMPLATE.md) and [baseline_results.md](../baseline_results.md) retain their original paths because the baseline report generator reads/writes them.
- [INTEGRATION_CONTRACT.md](INTEGRATION_CONTRACT.md) retains its path because it is referenced by the pipeline.
- [Experiments](../experiments/) and [SDK documentation](../sdk/docs/) remain alongside the code and recorded artifacts they describe.
- Some historical reports refer to local evidence under `data/` that was never committed. Those paths are retained as local-only references, not public downloads. Do not infer that unavailable artifacts were independently verified.
- Older architecture, deployment, handover and planning documentation may describe prior versions. The README, current status, M9 operations guide and latest acceptance reports take precedence for the maintained workstation.
