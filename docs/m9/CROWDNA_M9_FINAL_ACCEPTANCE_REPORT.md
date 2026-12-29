# CrowdDNA M9 final acceptance

M9 hardens the local loopback workstation against unauthorized API, browser and stream access. It adds durable sessions and ownership, administrator migration, pinned stream enrollment, bounded uploads and inference, storage controls, shutdown supervision and verified backup and restore. M8 sampling and experimental notification safeguards remain in service.

| Check | Result |
| --- | --- |
| Full backend | 912 passed, 9 optional `deployment.pt` skips (under CI-parity `.venv` + overlay; `.venv-gpu` passes 904 / 9 skipped and fails 8 simulation tests due to absent `pysocialforce`) |
| Maintained API runtime | 145 targeted checks passed |
| Frontend | 87 tests passed (13 files, including `m9_security.test.tsx`), plus production build and lint (0 errors) |
| Ruff | Passed (`--select E4,E7,E9,F` matching CI `ruff==0.3.2` defaults; 0 errors) |
| M6 scientific validation | Completed across five trajectory references |
| M7/M8 parity | Offline hybrid spot check and all three same-frame comparisons passed |
| Browser | Authenticated Live and offline workflows, viewer controls, archive authorization and logout passed |
| Sustained RTSP | 1802.97 s, one epoch, 75.85 ms result P95 and 7.95 analyzed FPS |

The maintained Python overlay and frontend dependency scans reported zero known vulnerabilities. The legacy `.venv-gpu` environment still carries 179 unresolved findings across 7 packages (`aiohttp`, `jinja2`, `multidict`, `pillow`, `starlette` shadowed by `data/m9/runtime-api`; `gradio` and `setuptools` unimported/unreachable inside the M9 service). Secret scanning found no matches in the checked source tree or examined history. The local program is hardened for a reviewed loopback workstation environment without claiming production-wide security clearance; broader dependency clearance, native-process isolation and multi-tenant production deployment remain open.

Launch locally via `scripts/run_m9_local.py` with `PYTHONPATH=data/m9/runtime-api` and initialize the first administrator password with `python -m crowdflow_dna.api.security_cli bootstrap admin` (see [Operations guide](../operations/CROWDNA_M9_OPERATIONS_GUIDE.md)). Existing media stays on disk and requires explicit administrator ownership assignment for API access.

[Security audit](CROWDNA_M9_SECURITY_AUDIT.md) | [Reliability report](CROWDNA_M9_RELIABILITY_REPORT.md) | [Operations guide](../operations/CROWDNA_M9_OPERATIONS_GUIDE.md) | [Acceptance manifest](../../crowdflow_dna/benchmark/manifests/m9_security_reliability_acceptance.json)
