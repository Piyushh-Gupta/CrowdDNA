param(
    [Parameter(Mandatory=$true)][string]$FixtureBinary,
    [Parameter(Mandatory=$true)][string]$Video,
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Output,
    [ValidateRange(1024,65535)][int]$Port = 18554,
    [ValidateRange(10,3600)][int]$Seconds = 1802
)
$ErrorActionPreference = 'Stop'
$fixture = (Resolve-Path -LiteralPath $FixtureBinary).Path
$clip = (Resolve-Path -LiteralPath $Video).Path
$interpreter = (Resolve-Path -LiteralPath $Python).Path
$workspace = (New-Item -ItemType Directory -Path $Output).FullName
$config = Join-Path $workspace 'loopback.yml'
@"
logLevel: info
rtsp: true
rtspTransports: [tcp]
rtspAddress: 127.0.0.1:$Port
rtmp: false
hls: false
webrtc: false
srt: false
moq: false
paths:
  crowd:
    source: publisher
"@ | Set-Content -LiteralPath $config
$relay = Start-Process -FilePath $fixture -ArgumentList ('"' + $config + '"') -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $workspace 'relay.log') -RedirectStandardError (Join-Path $workspace 'relay.err')
try {
    Start-Sleep -Seconds 1
    if ($relay.HasExited) { throw 'The RTSP fixture did not start.' }
    $ffmpeg = (Get-Command ffmpeg).Source
    $url = "rtsp://127.0.0.1:$Port/crowd"
    $sender = Start-Process -FilePath $ffmpeg -ArgumentList @('-v','warning','-nostdin','-re','-stream_loop','-1','-i',('"' + $clip + '"'),'-map','0:v:0','-c:v','copy','-f','rtsp','-rtsp_transport','tcp',$url) -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $workspace 'publisher.log') -RedirectStandardError (Join-Path $workspace 'publisher.err')
    try {
        Start-Sleep -Seconds 2
        if ($sender.HasExited) { throw 'The RTSP publisher did not start.' }
        $env:CROWDDNA_LIVE_NETWORKS = '127.0.0.1/32'
        & $interpreter -m scripts.benchmark_m8_live $clip --output (Join-Path $workspace 'benchmark') --seconds $Seconds --once --rtsp-port $Port
        $benchmarkCode = $LASTEXITCODE
    } finally {
        if (-not $sender.HasExited) { Stop-Process -Id $sender.Id }
    }
} finally {
    if (-not $relay.HasExited) { Stop-Process -Id $relay.Id }
}
exit $benchmarkCode
