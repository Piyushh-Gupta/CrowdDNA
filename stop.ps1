<#
.SYNOPSIS
    Safely stop the verified local CrowdDNA M9 workstation server and its child processes.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [int]$GraceSeconds = 12,
    [switch]$All,
    [switch]$Quiet
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path $PSScriptRoot).Path
$RunDir = Join-Path $RepoRoot 'data\run'
$StateFile = Join-Path $RunDir 'crowddna-server.json'

function Write-Info([string]$Message) {
    if (-not $Quiet) {
        Write-Host "[CrowdDNA Stop] $Message"
    }
}

function Get-ProcessTable {
    $table = @{}
    foreach ($proc in (Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)) {
        $table[[int]$proc.ProcessId] = $proc
    }
    return $table
}

function Test-VerifiedCrowdDnaProcess($Proc, [int]$TargetPort, [bool]$MatchAll) {
    if (-not $Proc) { return $false }
    $name = [string]$Proc.Name
    if ($name -notmatch '^python(\.exe)?$') { return $false }
    $cmd = [string]$Proc.CommandLine
    if ($cmd -notlike '*scripts.run_m9_local*') { return $false }
    if ($MatchAll) { return $true }
    if ($TargetPort -eq 8000 -and ($cmd -notmatch '--port\s+\d+')) { return $true }
    return ($cmd -match "--port(?:\s+|=)$TargetPort(?:\s|$)")
}

function Get-DescendantPids([hashtable]$Table, [int]$RootPid) {
    $seen = [System.Collections.Generic.HashSet[int]]::new()
    $queue = [System.Collections.Generic.Queue[int]]::new()
    $ordered = [System.Collections.Generic.List[int]]::new()
    [void]$seen.Add($RootPid)
    $queue.Enqueue($RootPid)
    while ($queue.Count -gt 0) {
        $current = $queue.Dequeue()
        $ordered.Add($current)
        foreach ($entry in $Table.Values) {
            $childId = [int]$entry.ProcessId
            if ([int]$entry.ParentProcessId -eq $current -and $seen.Add($childId)) {
                $queue.Enqueue($childId)
            }
        }
    }
    return @($ordered)
}

function Send-GracefulConsoleBreak([int[]]$PidValues) {
    $helperPython = @(
        (Join-Path $RepoRoot '..\CrowdDNA\.venv-gpu\Scripts\python.exe'),
        (Join-Path $RepoRoot '.venv-gpu\Scripts\python.exe'),
        (Join-Path $RepoRoot '.venv\Scripts\python.exe')
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $helperPython) {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($cmd) { $helperPython = $cmd.Source }
    }
    if (-not $helperPython) { return }

    $pidCsv = ($PidValues -join ',')
    $dispatch = @"
import subprocess, sys
child = '''import ctypes, sys
k = ctypes.WinDLL("kernel32")
for raw in [$pidCsv]:
    if k.AttachConsole(int(raw)):
        k.SetConsoleCtrlHandler(None, True)
        k.GenerateConsoleCtrlEvent(1, int(raw))
        k.GenerateConsoleCtrlEvent(0, 0)
        k.FreeConsole()
'''
subprocess.Popen([sys.executable, '-c', child], creationflags=subprocess.DETACHED_PROCESS, close_fds=True).wait(timeout=5)
"@
    $dispatch | & $helperPython - 2>$null
}

$table = Get-ProcessTable
$rootPids = [System.Collections.Generic.HashSet[int]]::new()

$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
foreach ($conn in $listeners) {
    $ownerPid = [int]$conn.OwningProcess
    $proc = $table[$ownerPid]
    if (Test-VerifiedCrowdDnaProcess $proc $Port $All) {
        [void]$rootPids.Add($ownerPid)
        if ($proc.ParentProcessId -and (Test-VerifiedCrowdDnaProcess $table[[int]$proc.ParentProcessId] $Port $All)) {
            [void]$rootPids.Add([int]$proc.ParentProcessId)
        }
    } else {
        $procName = if ($proc) { $proc.Name } else { 'unknown' }
        throw "Refusing to stop unrelated process '$procName' (PID $ownerPid) listening on port $Port."
    }
}

foreach ($proc in $table.Values) {
    if (Test-VerifiedCrowdDnaProcess $proc $Port $All) {
        [void]$rootPids.Add([int]$proc.ProcessId)
    }
}

$allTargets = [System.Collections.Generic.HashSet[int]]::new()
foreach ($rootId in $rootPids) {
    foreach ($desc in (Get-DescendantPids $table $rootId)) {
        [void]$allTargets.Add($desc)
    }
}

if ($allTargets.Count -eq 0) {
    if (Test-Path $StateFile) { Remove-Item $StateFile -Force -ErrorAction SilentlyContinue }
    Write-Info "No running CrowdDNA instance found for port $Port."
    exit 0
}

Write-Info ("Stopping verified CrowdDNA process tree: " + (($allTargets | Sort-Object) -join ', '))
try {
    Send-GracefulConsoleBreak @($allTargets)
} catch {
    # Fallback enforcement handled after grace period.
}

$deadline = (Get-Date).AddSeconds([Math]::Max(1, $GraceSeconds))
while ((Get-Date) -lt $deadline) {
    $alive = @($allTargets | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
    if ($alive.Count -eq 0) { break }
    Start-Sleep -Milliseconds 300
}

$remaining = @($allTargets | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
if ($remaining.Count -gt 0) {
    Write-Info ("Graceful shutdown window elapsed; terminating remaining CrowdDNA PIDs: " + ($remaining -join ', '))
    foreach ($pidKill in $remaining) {
        Stop-Process -Id $pidKill -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 500
}

if (Test-Path $StateFile) {
    Remove-Item $StateFile -Force -ErrorAction SilentlyContinue
}
$legacyPidFile = Join-Path $RepoRoot "data\m9\server-$Port.pid"
if (Test-Path $legacyPidFile) {
    Remove-Item $legacyPidFile -Force -ErrorAction SilentlyContinue
}

$portStillOpen = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($portStillOpen.Count -gt 0) {
    throw "Port $Port is still bound after shutdown (PID $($portStillOpen[0].OwningProcess))."
}

Write-Info "CrowdDNA stopped cleanly and port $Port is free."
