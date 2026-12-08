# CrowdDNA M9 operations guide

## Start the local service

From the repository root using the existing GPU interpreter, install the maintained web and media overlay into a new local directory and build the existing frontend.

```powershell
$python = (Resolve-Path ..\CrowdDNA\.venv-gpu\Scripts\python.exe).Path
& $python -m pip install --target data/m9/runtime-api -r requirements-m9-api.txt
$env:PYTHONPATH = (Resolve-Path data/m9/runtime-api).Path
npm --prefix frontend run build
& $python -m scripts.run_m9_local
```

The service listens at http://127.0.0.1:8000. One process owns the shared offline and Live admission state. The Windows launcher uses a selector event loop and caps WebSocket messages at 64 KiB.

## Accounts and history

Before first sign-in, run the following command using the same working directory and security database configuration as the service. Choose a unique administrator password in the prompt.

```powershell
& $python -m crowdflow_dna.api.security_cli bootstrap admin
```

The default security database is data/security/state.sqlite3. Restrict the data directories with OS permissions. The API provides authenticated administrator routes for creating accounts, revoking account sessions, inspecting aggregate operations and explicitly assigning existing job or Live artifact IDs to users. Sensitive mutations use the X-CrowdDNA-CSRF value returned at session login. Browsers handle it in memory. Python SDK callers can use client.login and client.logout.

Legacy job and recording files remain recoverable without ownership assignments and become visible through the API after administrator assignment. Assignment changes the database only. Retention is based on a configurable age inventory and explicit deletion. Jobs and recordings use separate authorized deletion actions.

## Camera and storage controls

Set CROWDDNA_LIVE_SOURCES to server-controlled alias definitions, and set CROWDDNA_LIVE_NETWORKS to comma-separated explicit CIDRs for the enrolled literal addresses. Use the narrowest applicable camera CIDRs. Keep camera credentials out of URLs shared with clients, version control and shell logs. The server owns enrollment. Browsers choose aliases.

| Environment setting | Default |
| --- | --- |
| CROWDDNA_SECURITY_DB | data/security/state.sqlite3 |
| CROWDDNA_JOBS_DIR | data/jobs |
| CROWDDNA_LIVE_RECORDING_ROOT | data/live |
| CROWDDNA_LIVE_REPLAY_ROOT | data/raw |
| CROWDDNA_STORAGE_QUOTA_MIB | 20480 |
| CROWDDNA_STORAGE_MIN_FREE_MIB | 512 |
| CROWDDNA_RETENTION_DAYS | 0, inventory disabled |

Settings shows administrator queue, HTTP errors, storage and retention counts. Request logs carry an X-Request-ID correlation value. Live UI reports sampling, freshness and performance as in M8. Use the public health probe to distinguish service connectivity from a signed-in operation's quota or authorization error.

Uploads are capped at 200 MiB and five minutes. An individual annotated output has a 400 MiB limit. A persisted offline result owns its final media copy, and the worker removes its generated temporary encoder file.

## Backup and restore

Stop the local app and ensure jobs and recordings are idle before including media in a snapshot. Store backups in an OS-protected location. Backups include salted password hashes, ownership and potentially private video and must be treated as sensitive data.

```powershell
& $python -m crowdflow_dna.api.security_cli backup data/m9/backup --include-media
& $python -m crowdflow_dna.api.security_cli verify data/m9/backup
& $python -m crowdflow_dna.api.security_cli restore data/m9/backup data/m9/restored/security.sqlite3 --media-destination data/m9/restored/media
```

Restore uses new destinations, verifies SHA-256 and database integrity, and revokes restored sessions. Point the security database, jobs and Live recording roots at the new paths after verification. Keep backups protected and use trusted manifests. A checksum detects changes relative to the saved manifest. Keep separate copies of enrollment and runtime configuration under the same administrative controls.
