<#
.SYNOPSIS
  One-command launcher for Zhiwu Roundtable Server Mode + Local Quantized Qwen4 + Pluggable Orchestrator.
.DESCRIPTION
  Starts FastAPI backend (Server Mode, SQLite WAL, zero DeepSeek API calls, pluggable agent_orchestrator)
  and Vite Vue frontend configured against the local quantized Qwen4 OpenAI-compatible server.
  Optionally starts C:\Users\Lenovo\qwen4_sandbox\start_qwen4_server.ps1 if Qwen4 is not yet running.
.EXAMPLE
  .\scripts\start_local_qwen_sandbox.ps1 -StartQwenIfDown
  .\scripts\start_local_qwen_sandbox.ps1 -Port 8000 -FrontendPort 5173 -Topology parallel_fanout
#>
param(
    [int]$Port = 8000,
    [int]$FrontendPort = 5173,
    [string]$QwenUrl = "http://127.0.0.1:18080/v1",
    [string]$QwenModel = "qwen4-35b-a3b-iq2s",
    [ValidateSet("supervisor", "selector", "parallel_fanout", "swarm")]
    [string]$Topology = "supervisor",
    [string]$ServerDb = "",
    [string]$QwenStartScript = "C:\Users\Lenovo\qwen4_sandbox\start_qwen4_server.ps1",
    [string]$PerfMonitorScript = "C:\Users\Lenovo\qwen4_sandbox\perf_monitor.py",
    [bool]$MaxPerf = $true,
    [int]$SafetyMarginMiB = 1000,
    [int]$Threads = 0,
    [switch]$StartQwenIfDown,
    [switch]$MonitorPerf,
    [switch]$BackendOnly
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "backend"
if (-not $ServerDb) {
    $ServerDb = Join-Path $BackendDir "artifacts\frontend\zhiwu_server.sqlite3"
}

$NormalizedQwenUrl = $QwenUrl.TrimEnd("/")
$QwenRoot = if ($NormalizedQwenUrl.EndsWith("/v1")) {
    $NormalizedQwenUrl.Substring(0, $NormalizedQwenUrl.Length - 3)
} else {
    $NormalizedQwenUrl
}
$HealthUrl = "$QwenRoot/health"

# Bypass system HTTP proxies for local loopback services
foreach ($proxyVar in @("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")) {
    Remove-Item "Env:$proxyVar" -ErrorAction SilentlyContinue
}
$env:NO_PROXY = "127.0.0.1,localhost,::1"

function Test-UrlReady {
    param([string]$Url, [int]$TimeoutSec = 2)
    try {
        $resp = Invoke-RestMethod -Uri $Url -TimeoutSec $TimeoutSec -ErrorAction Stop
        return ($null -ne $resp)
    } catch {
        return $false
    }
}

Write-Host "[zhiwu-sandbox] Checking local Qwen4 server at $HealthUrl ..." -ForegroundColor Cyan
$qwenReady = Test-UrlReady -Url $HealthUrl -TimeoutSec 3
if (-not $qwenReady) {
    if ($StartQwenIfDown) {
        if (-not (Test-Path $QwenStartScript)) {
            throw "Local Qwen4 server is down and launcher script not found: $QwenStartScript"
        }
        $qwenParams = @{
            MaxPerf = $MaxPerf
            SafetyMarginMiB = $SafetyMarginMiB
        }
        if ($Threads -gt 0) {
            $qwenParams["Threads"] = $Threads
        }
        Write-Host "[zhiwu-sandbox] Starting local Qwen4 server via $QwenStartScript (MaxPerf=$MaxPerf, SafetyMargin=${SafetyMarginMiB}MiB) ..." -ForegroundColor Yellow
        & $QwenStartScript @qwenParams
        if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
            throw "start_qwen4_server.ps1 exited with code $LASTEXITCODE"
        }
        $qwenReady = Test-UrlReady -Url $HealthUrl -TimeoutSec 5
    }
}

if ($qwenReady) {
    Write-Host "[zhiwu-sandbox] Local Qwen4 server is READY ($NormalizedQwenUrl, model=$QwenModel)." -ForegroundColor Green
} else {
    Write-Host "[zhiwu-sandbox] WARNING: Local Qwen4 server not reachable at $HealthUrl. Start it or pass -StartQwenIfDown." -ForegroundColor Yellow
}

# Configure Server Mode & strictly disable all external DeepSeek / cloud API keys
$env:PYTHONPATH = "$BackendDir\src;$BackendDir"
$env:ZHIWU_SERVER_MODE = "true"
$env:ZHIWU_LOCAL_QWEN_BASE_URL = $NormalizedQwenUrl
$env:ZHIWU_LOCAL_QWEN_MODEL = $QwenModel
$env:ZHIWU_LOCAL_QWEN_TIMEOUT_S = "180"
$env:ZHIWU_LOCAL_QWEN_REASONING_EFFORT = "off"
$env:ZHIWU_ORCHESTRATOR_ENABLED = "true"
$env:ZHIWU_ORCHESTRATOR_TOPOLOGY = $Topology
$env:ZHIWU_SERVER_DB = $ServerDb
$env:DEEPSEEK_API_KEY = ""
$env:DEEPSEEK_BASE_URL = ""
$env:QWEN_API_KEY = ""
$env:OPENAI_API_KEY = ""
$env:COLLAB_MAS_MAX_NEW_TOKENS = "448"
$env:VITE_API_BASE_URL = "http://127.0.0.1:$Port/api/v1"

$backendProc = $null
$frontendProc = $null
$monitorProc = $null

try {
    if ($MonitorPerf -and (Test-Path $PerfMonitorScript)) {
        $monOut = Join-Path (Split-Path $PerfMonitorScript -Parent) "live_perf_telemetry.json"
        $monitorProc = Start-Process -FilePath "python" `
            -ArgumentList @($PerfMonitorScript, "--interval", "0.5", "--duration", "3600", "--out", $monOut) `
            -PassThru -WindowStyle Hidden
        Write-Host "[zhiwu-sandbox] Hardware telemetry monitor started PID=$($monitorProc.Id) -> $monOut" -ForegroundColor Cyan
    }

    Write-Host "[zhiwu-sandbox] Starting FastAPI Server Mode on http://127.0.0.1:$Port (SQLite WAL: $ServerDb, Topology: $Topology, MaxPerf=$MaxPerf) ..." -ForegroundColor Cyan
    $backendProc = Start-Process -FilePath "python" `
        -ArgumentList @("-m", "uvicorn", "collab_mas.frontend_api:create_app", "--factory", "--host", "127.0.0.1", "--port", "$Port") `
        -WorkingDirectory $BackendDir `
        -PassThru -NoNewWindow

    $backendDeadline = (Get-Date).AddSeconds(45)
    $backendUp = $false
    while ((Get-Date) -lt $backendDeadline) {
        if ($backendProc.HasExited) {
            throw "FastAPI backend exited prematurely with code $($backendProc.ExitCode)"
        }
        if (Test-UrlReady -Url "http://127.0.0.1:$Port/healthz" -TimeoutSec 2) {
            $backendUp = $true
            break
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $backendUp) {
        throw "Timed out waiting for FastAPI backend at http://127.0.0.1:$Port/healthz"
    }
    Write-Host "[zhiwu-sandbox] Backend READY: http://127.0.0.1:$Port/api/v1/server/info" -ForegroundColor Green

    if (-not $BackendOnly) {
        $npxCmd = (Get-Command "npx.cmd" -ErrorAction SilentlyContinue).Source
        if (-not $npxCmd) {
            $npxCmd = (Get-Command "npx" -ErrorAction Stop).Source
        }
        Write-Host "[zhiwu-sandbox] Starting Vite frontend on http://127.0.0.1:$FrontendPort (API -> $($env:VITE_API_BASE_URL)) ..." -ForegroundColor Cyan
        $frontendProc = Start-Process -FilePath $npxCmd `
            -ArgumentList @("vite", "--host", "127.0.0.1", "--port", "$FrontendPort", "--strictPort") `
            -WorkingDirectory $RepoRoot `
            -PassThru -NoNewWindow
        Write-Host "[zhiwu-sandbox] Frontend URL: http://127.0.0.1:$FrontendPort" -ForegroundColor Green
    }

    Write-Host "[zhiwu-sandbox] Press Ctrl+C to stop backend and frontend (local Qwen4 on $NormalizedQwenUrl stays running)." -ForegroundColor Cyan
    while ($true) {
        if ($backendProc.HasExited) {
            Write-Host "[zhiwu-sandbox] Backend exited (code $($backendProc.ExitCode))." -ForegroundColor Yellow
            break
        }
        if ($frontendProc -and $frontendProc.HasExited) {
            Write-Host "[zhiwu-sandbox] Frontend exited (code $($frontendProc.ExitCode))." -ForegroundColor Yellow
            break
        }
        Start-Sleep -Seconds 1
    }
} finally {
    if ($monitorProc -and -not $monitorProc.HasExited) {
        Stop-Process -Id $monitorProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($frontendProc -and -not $frontendProc.HasExited) {
        Write-Host "[zhiwu-sandbox] Stopping frontend PID=$($frontendProc.Id) ..." -ForegroundColor Yellow
        & taskkill /PID $frontendProc.Id /T /F 2>$null | Out-Null
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "[zhiwu-sandbox] Stopping backend PID=$($backendProc.Id) ..." -ForegroundColor Yellow
        & taskkill /PID $backendProc.Id /T /F 2>$null | Out-Null
    }
}
