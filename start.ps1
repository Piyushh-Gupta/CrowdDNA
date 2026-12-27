<#
.SYNOPSIS
    Securely validate, bootstrap (if needed) and launch CrowdDNA locally on 127.0.0.1:8000.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$AdminUser = 'admin',
    [switch]$Foreground,
    [switch]$NoBrowser,
    [switch]$AllowUnbootstrapped,
    [switch]$ForceRebuildFrontend,
    [string]$SimulationSite
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
Set-Location $RepoRoot

function Write-Step([string]$Message) {
    Write-Host "[CrowdDNA] $Message"
}

function Fail-Action([string]$Message) {
    Write-Error "[CrowdDNA ERROR] $Message"
    exit 1
}

function Resolve-CrowdDnaPython {
    $candidates = @(
        (Join-Path $RepoRoot '..\CrowdDNA\.venv-gpu\Scripts\python.exe'),
        (Join-Path $RepoRoot '.venv-gpu\Scripts\python.exe'),
        (Join-Path $RepoRoot '.venv\Scripts\python.exe'),
        (Join-Path $RepoRoot '..\CrowdDNA\.venv\Scripts\python.exe')
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return (Resolve-Path $candidate).Path
        }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    Fail-Action 'No Python 3.10+ interpreter found. Create or point to ..\\CrowdDNA\\.venv-gpu\\Scripts\\python.exe.'
}

function Test-HealthEndpoint([int]$TargetPort) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$TargetPort/health" -TimeoutSec 2 -ErrorAction Stop
        return ($resp.status -eq 'healthy')
    } catch {
        return $false
    }
}

$PythonExe = Resolve-CrowdDnaPython
$OverlayDir = Join-Path $RepoRoot 'data\m9\runtime-api'
if (-not (Test-Path $OverlayDir)) {
    Fail-Action "Maintained API overlay missing at '$OverlayDir'. Install it once via: & '$PythonExe' -m pip install --target data/m9/runtime-api -r requirements-m9-api.txt"
}
$OverlayDir = (Resolve-Path $OverlayDir).Path
$env:PYTHONPATH = "$OverlayDir;$RepoRoot"
if ($SimulationSite) {
    $simulationPath = (Resolve-Path -LiteralPath $SimulationSite -ErrorAction Stop).Path
    if (-not (Test-Path -LiteralPath (Join-Path $simulationPath 'pysocialforce\__init__.py') -PathType Leaf)) {
        Fail-Action '-SimulationSite must identify a site-packages directory containing PySocialForce.'
    }
    $env:CROWDDNA_SIMULATION_SITE = $simulationPath
}
$env:CROWDDNA_SERVE_STATIC = '1'

# Verify Python, runtime overlay packages and compute device without mutating global environments.
$envCheck = @'
import importlib.metadata as md, json, shutil, sys
from packaging.version import Version
if sys.version_info < (3, 10):
    raise SystemExit("CrowdDNA requires Python 3.10+.")
required = {"fastapi": "0.165.2", "starlette": "1.10.0", "python-multipart": "0.0.34", "uvicorn": "0.56.0", "Pillow": "13.0.0", "Jinja2": "3.1.6"}
for pkg, min_ver in required.items():
    ver = md.version(pkg)
    if Version(ver) < Version(min_ver):
        raise SystemExit(f"Overlay package {pkg}=={ver} is below required {min_ver}.")
if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
    raise SystemExit("FFmpeg and FFprobe must be installed and available in PATH.")
from crowdflow_dna.device import get_device_diagnostics
diag = get_device_diagnostics()
print(json.dumps({
    "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    "selected_device": diag.get("selected_device"),
    "gpu_name": diag.get("gpu_name"),
    "cuda_available": bool(diag.get("cuda_available")),
}))
'@ | & $PythonExe -

if ($LASTEXITCODE -ne 0 -or -not $envCheck) {
    Fail-Action "Environment check failed. Reinstall overlay only if needed: & '$PythonExe' -m pip install --target data/m9/runtime-api -r requirements-m9-api.txt"
}
$diag = $envCheck | ConvertFrom-Json
Write-Step "Interpreter: $PythonExe (Python $($diag.python), device: $($diag.selected_device), GPU: $($diag.gpu_name))"

# Verify or build static frontend bundle.
$DistIndex = Join-Path $RepoRoot 'frontend\dist\index.html'
if ($ForceRebuildFrontend -or -not (Test-Path $DistIndex)) {
    $NpmCmd = Get-Command npm -ErrorAction SilentlyContinue
    if (-not $NpmCmd) {
        Fail-Action "Frontend build '$DistIndex' is missing and 'npm' was not found on PATH."
    }
    Write-Step 'Building production frontend bundle (npm --prefix frontend run build)...'
    & $NpmCmd.Source --prefix (Join-Path $RepoRoot 'frontend') run build
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $DistIndex)) {
        Fail-Action 'Frontend build failed. Inspect errors above before starting CrowdDNA.'
    }
}

# Detect existing listeners or running CrowdDNA server processes to prevent duplicates.
$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count -gt 0) {
    $ownerPid = [int]$listeners[0].OwningProcess
    $ownerProc = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerPid" -ErrorAction SilentlyContinue
    if ($ownerProc -and $ownerProc.CommandLine -like '*scripts.run_m9_local*' -and (Test-HealthEndpoint $Port)) {
        Write-Step "CrowdDNA is already running at http://127.0.0.1:$Port (PID $ownerPid)."
        if (-not $NoBrowser) {
            Start-Process "http://127.0.0.1:$Port"
        }
        exit 0
    }
    $procName = if ($ownerProc) { $ownerProc.Name } else { 'unknown process' }
    Fail-Action "Port $Port is already occupied by '$procName' (PID $ownerPid). Run .\stop.ps1 if it is a stale CrowdDNA process, or free port $Port."
}

$otherInstances = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -like '*scripts.run_m9_local*'
})
if ($otherInstances.Count -gt 0) {
    $pidsText = ($otherInstances | ForEach-Object { $_.ProcessId }) -join ', '
    Fail-Action "Another CrowdDNA server instance is already running (PID(s): $pidsText). Stop it with '.\stop.ps1 -All' before starting a new instance."
}

# Check security database configuration and whether one-time administrator bootstrap is required.
$SecurityDb = if ($env:CROWDDNA_SECURITY_DB) { $env:CROWDDNA_SECURITY_DB } else { Join-Path $RepoRoot 'data\security\state.sqlite3' }
$JobsDir = if ($env:CROWDDNA_JOBS_DIR) { $env:CROWDDNA_JOBS_DIR } else { Join-Path $RepoRoot 'data\jobs' }
$LiveDir = if ($env:CROWDDNA_LIVE_RECORDING_ROOT) { $env:CROWDDNA_LIVE_RECORDING_ROOT } else { Join-Path $RepoRoot 'data\live' }
Write-Step "Security DB: $SecurityDb | Jobs: $JobsDir | Live: $LiveDir"

$bootstrapCheck = @"
import os, sqlite3, sys
path = os.path.abspath(r'''$SecurityDb''')
if not os.path.isfile(path):
    print('REQUIRED')
    sys.exit(0)
con = sqlite3.connect('file:' + path + '?mode=ro', uri=True)
try:
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    count = con.execute("SELECT COUNT(*) FROM users").fetchone()[0] if 'users' in tables else 0
    print('OK' if count > 0 else 'REQUIRED')
finally:
    con.close()
"@ | & $PythonExe -

if ($LASTEXITCODE -ne 0) {
    Fail-Action 'Failed to inspect security database status.'
}

if ($bootstrapCheck.Trim() -eq 'REQUIRED') {
    Write-Host '[CrowdDNA ACTION REQUIRED] No administrator account has been initialized yet.' -ForegroundColor Yellow
    if ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected -and -not $AllowUnbootstrapped) {
        Write-Step "Starting interactive one-time bootstrap for administrator '$AdminUser'..."
        & $PythonExe -m crowdflow_dna.api.security_cli bootstrap $AdminUser
        if ($LASTEXITCODE -ne 0) {
            Fail-Action 'Administrator bootstrap did not complete. Startup aborted.'
        }
    } elseif ($AllowUnbootstrapped) {
        Write-Warning "Starting with unbootstrapped security store (-AllowUnbootstrapped). Complete setup before signing in:`n  & `"$PythonExe`" -m crowdflow_dna.api.security_cli bootstrap $AdminUser"
    } else {
        Fail-Action "Interactive terminal required to set an administrator password. Run:`n  & `"$PythonExe`" -m crowdflow_dna.api.security_cli bootstrap $AdminUser`nThen re-run .\start.ps1."
    }
}

$RunDir = Join-Path $RepoRoot 'data\run'
if (-not (Test-Path $RunDir)) {
    New-Item -ItemType Directory -Path $RunDir -Force | Out-Null
}
$StdoutLog = Join-Path $RunDir "crowddna-$Port.log"
$StderrLog = Join-Path $RunDir "crowddna-$Port.err"
$StateFile = Join-Path $RunDir 'crowddna-server.json'

Write-Step "Starting loopback server on http://127.0.0.1:$Port ..."
$spawnCode = @"
import os, subprocess, sys
out = open(r'''$StdoutLog''', 'wb')
err = open(r'''$StderrLog''', 'wb')
si = subprocess.STARTUPINFO()
si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
si.wShowWindow = 0
flags = subprocess.CREATE_NEW_CONSOLE
proc = subprocess.Popen(
    [r'''$PythonExe''', '-u', '-m', 'scripts.run_m9_local', '--port', '$Port'],
    cwd=r'''$RepoRoot''',
    stdin=subprocess.DEVNULL,
    stdout=out,
    stderr=err,
    creationflags=flags,
    startupinfo=si,
    close_fds=True,
)
print(proc.pid)
"@
$launcherPidText = ($spawnCode | & $PythonExe -).Trim()
if ($LASTEXITCODE -ne 0 -or -not ($launcherPidText -match '^\d+$')) {
    Fail-Action 'Failed to launch the CrowdDNA server process.'
}
$launcherPid = [int]$launcherPidText

$healthy = $false
$deadline = (Get-Date).AddSeconds(30)
while ((Get-Date) -lt $deadline) {
    if (-not (Get-Process -Id $launcherPid -ErrorAction SilentlyContinue) -and -not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) {
        break
    }
    if (Test-HealthEndpoint $Port) {
        $healthy = $true
        break
    }
    Start-Sleep -Milliseconds 350
}

if (-not $healthy) {
    $errTail = if (Test-Path $StderrLog) { (Get-Content $StderrLog -Tail 25) -join "`n" } else { '(no stderr output)' }
    & (Join-Path $PSScriptRoot 'stop.ps1') -Port $Port -Quiet -ErrorAction SilentlyContinue
    Fail-Action "CrowdDNA failed health verification on http://127.0.0.1:$Port.`n$errTail"
}

$boundConn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
$serverPid = if ($boundConn) { [int]$boundConn.OwningProcess } else { $launcherPid }

@{
    port = $Port
    url = "http://127.0.0.1:$Port"
    launcher_pid = $launcherPid
    server_pid = $serverPid
    started_at = (Get-Date).ToUniversalTime().ToString('o')
    repo_root = $RepoRoot
    security_db = $SecurityDb
} | ConvertTo-Json | Set-Content -Path $StateFile -Encoding utf8

Write-Step "CrowdDNA is healthy at http://127.0.0.1:$Port (server PID: $serverPid). Use .\stop.ps1 to stop gracefully."
if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$Port"
}

if ($Foreground) {
    Write-Step 'Running in foreground mode. Press Ctrl+C to shut down gracefully...'
    try {
        Wait-Process -Id $serverPid -ErrorAction SilentlyContinue
    } finally {
        & (Join-Path $PSScriptRoot 'stop.ps1') -Port $Port
    }
}
