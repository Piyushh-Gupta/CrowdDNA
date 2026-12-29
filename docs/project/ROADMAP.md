# Current project roadmap

This is the post-M9 execution sequence, not a declaration of completed or certified work. Scope, acceptance evidence and ownership should be confirmed for each implementation PR.

| Stage | Scope | Status |
|---|---|---|
| Foundation / M1–M6 | Core ML, data, measurements, API and runtime | Implemented with documented limitations |
| M7–M8 | Operational integration and monitoring | Implemented |
| M9 | Operational workstation and corrections | Engineering complete; live provider validation pending |
| Phase 1 | Documentation and repository organization | Current documentation work |
| Local release verification | Clean-clone setup, CPU/GPU, model provisioning and demo workflow | Pending |
| M9.17 outstanding validation | Authorized live-provider and fallback verification | Pending |
| M10 | Controlled deployment and operational acceptance | Pending |
| M11 | Independent scientific validation and release | Pending |
| Stable release | Verified promotion to `main`, versioned release and showcase | Pending |

## Release gates

- Use feature/docs branches from `develop`; review and merge only with passing required checks.
- Prefer reproducible, local-first execution before deployment. Do not expose the local server directly to the public internet.
- Separate measurement, estimation, experimental inference and simulation; publish honest baseline comparisons, uncertainty and limits.
- Do not claim field validation, safety certification or production readiness before the applicable acceptance evidence exists.
- Promote `develop` to `main` only at a verified stable milestone/release boundary.

See [project status](PROJECT_STATUS.md), [M9 progress](../m9/M9_PROGRESS.md), the [Git workflow](../contributing/WORKFLOW.md), and [historical plans](../archive/).
