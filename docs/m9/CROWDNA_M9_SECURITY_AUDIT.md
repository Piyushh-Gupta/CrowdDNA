# CrowdDNA M9 security audit

## Threat model

CrowdDNA M9 is a single-process workstation service. Browser users, SDK users, uploaded media and responses from enrolled cameras are untrusted inputs. The locally privileged service account, camera enrollment configuration, installed model weights and the database directory are part of the trusted boundary. Owners of the operating-system account can inspect its files and processes. The service binds to loopback and disables forwarded-header interpretation in its M9 launcher.

| Priority | Finding in M8 | M9 control |
| --- | --- | --- |
| High | HTTP routes and Live streams lacked authenticated identities and per-user artifact authorization. | Authentication precedes endpoint work and multipart parsing. Durable ownership applies to job detail, video, exports, recordings and Live WebSockets. Unassigned history requires explicit migration. |
| High | Browser identity relied on a token stored in local storage. | The server issues an opaque host-only HttpOnly cookie, stores a token digest, checks expiry, and supports logout and administrator revocation. Mutations require a per-session CSRF header and accepted origin. |
| High | Camera input went directly from the decoder to the enrolled URL. | Loopback-only application calls select server-enrolled aliases. Network camera endpoints must be literal addresses within explicit CIDRs. The relay opens one pinned connection, refuses HTTP and RTSP redirects, and gives the decoder protocol and demuxer restrictions. |
| High | The legacy runtime installed a Starlette release with known multipart vulnerabilities. | The M9 launcher uses a maintained FastAPI and Starlette overlay. Authorization, upload concurrency, body size, media signature, media dimensions, duration and decoder deadlines impose additional limits. [FastAPI request parameter advisory](https://github.com/fastapi/fastapi/security/advisories/GHSA-f56c-v883-vx8r) |
| Medium | Detailed job payloads and exceptions exposed filesystem paths. | HTTP summaries and exports use public video names. Failure responses are generic, and the launcher suppresses raw URL access logs. Audit records use account and artifact identifiers. |
| Medium | Enqueue, expiry and cleanup competed for shared worker and disk resources. | The API bounds request and upload rates, jobs and live subscribers. Offline reservations begin before enqueue and survive through worker cleanup. Storage pressure rejects new work. |

New passwords are salted and hashed with PBKDF2-HMAC-SHA256 at 600,000 iterations. The local bootstrap command reads the administrator password from the terminal. [OWASP Password Storage Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html)

## Access policy

Anonymous users can open the sign-in shell and use basic health probes. Viewers can read artifacts assigned to them. Operators can submit work, control their own live sessions, and delete their own completed artifacts. Administrators can manage accounts and approved ownership and inspect operational metrics. Idle or disconnected browser sessions expire. Revoked sessions lose HTTP access immediately and existing Live sockets revalidate within one second.

Operators can read the sample catalog and model diagnostics needed to submit inference. Diagnostic history counts include only jobs visible to the requester.

Each signed-in workspace owns its query cache. Sign-out and expiry discard the workspace and its cached artifact data. The dashboard retrieves recent IDs from authorized history, and app typography is bundled locally under the content security policy.

Private camera credentials stay in operator configuration. RTSP authentication may put credentials in local decoder process arguments, visible to appropriately privileged OS users. HTTP relay supports direct camera media streams with no redirects or playlists. HTTPS requires a certificate valid for the enrolled literal address. No physical camera compatibility is implied by loopback transport fixtures.

## Dependency and assessment scope

The M9 workstation application runs via `scripts/run_m9_local.py` with `PYTHONPATH` pointing to the maintained overlay in `requirements-m9-api.txt` (`data/m9/runtime-api`), which scans cleanly at `0` known vulnerabilities (`fastapi==0.165.2`, `starlette==1.10.0`, `python-multipart==0.0.34`, `uvicorn[standard]==0.56.0`, `aiohttp==3.14.5`, `multidict==7.2.1`, `Pillow==13.0.0`, `Jinja2==3.1.6`), matching `0` vulnerabilities across frontend npm dependencies (`171` total packages).

An audit of the underlying CUDA Python environment (`.venv-gpu`) identified `179` unresolved legacy vulnerabilities across `7` packages:
- Shadowed by `data/m9/runtime-api` on `PYTHONPATH` during M9 service execution (not imported from `.venv-gpu`): `aiohttp==3.14.3` (`17`), `jinja2==3.1.3` (`8`), `multidict==6.7.1` (`1`), `pillow==10.4.0` (`69`), and `starlette==0.38.6` (`14`).
- Unshadowed residual packages in `.venv-gpu`: `gradio==4.21.0` (`61`) and `setuptools==65.5.0` (`9`). Code inspection confirms neither `gradio` nor `setuptools` is imported or reachable through `crowdflow_dna.api` or M9 FastAPI/Live execution paths; `gradio` remains limited to legacy standalone entry points outside the M9 service boundary.

Residual native-process, dependency and deployment risks remain open, and this audit does not grant production-wide security clearance:
- Native binaries (`ffmpeg`, `ffprobe`), OpenCV, PyTorch (`torch==2.11.0+cu128`), Ultralytics inference code and ML model weights execute inside the local service account without OS sandbox/seccomp/container isolation, and active native GPU calls cannot be interrupted mid-kernel from a Python thread.
- Single-process loopback governance omits reverse-proxy TLS termination, centralized secret management, distributed rate limiting and automatic sweeping of partial upload files in temp storage after an ungraceful process kill (`SIGKILL`).

The package license inventory covers the maintained overlay, the frontend production dependency records and the retained inference dependencies. The newly bundled Space Grotesk and Space Mono packages declare OFL-1.1. Redistribution review for the retained model and FFmpeg stack remains a separate deployment concern.
