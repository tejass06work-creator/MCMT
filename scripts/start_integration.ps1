[CmdletBinding()]
param(
    [ValidateSet("demo", "full")]
    [string]$Mode = "demo",

    [string]$CameraSource = "",

    [switch]$StartBot
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$LogsDir = Join-Path $RepoRoot "logs"
$PidsFile = Join-Path $LogsDir "pids.json"
$EnvFile = Join-Path $RepoRoot ".env"
$VisionPython = Join-Path $RepoRoot ".venv-vision\Scripts\python.exe"
$BotPython = Join-Path $RepoRoot ".venv-bot\Scripts\python.exe"

function Test-ValidTelegramToken {
    param([string]$EnvPath)
    if (-not (Test-Path $EnvPath)) {
        return $false
    }
    foreach ($line in Get-Content $EnvPath -Encoding UTF8) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) {
            continue
        }
        if ($trimmed -match "^TELEGRAM_BOT_TOKEN\s*=\s*(.+)$") {
            $val = $Matches[1].Trim().Trim('"').Trim("'")
            if ([string]::IsNullOrWhiteSpace($val)) {
                return $false
            }
            $lower = $val.ToLowerInvariant()
            if (
                $lower.StartsWith("your_") -or
                $lower.StartsWith("your-") -or
                $lower -eq "changeme" -or
                $lower.Contains("placeholder") -or
                $lower.StartsWith("<")
            ) {
                return $false
            }
            return $true
        }
    }
    return $false
}

function Format-QuotedArg {
    param([string]$Value)
    if ($Value -match '[\s"]') {
        $escaped = $Value -replace '"', '\"'
        return "`"$escaped`""
    }
    return $Value
}

function Start-PythonWorker {
    param(
        [string]$Name,
        [string]$PythonExe,
        [string]$ScriptRelPath,
        [string[]]$ScriptArgs,
        [string]$LogRelPath,
        [hashtable]$ExtraEnv = @{}
    )

    if (-not (Test-Path $PythonExe)) {
        throw "Python executable not found for ${Name}: $PythonExe"
    }

    $logFullPath = Join-Path $RepoRoot $LogRelPath
    if (-not (Test-Path $logFullPath)) {
        New-Item -ItemType File -Path $logFullPath -Force | Out-Null
    }

    $runnerCode = '"import os, runpy, sys; log = open(sys.argv[1], ''a'', buffering=1, encoding=''utf-8''); os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2); sys.stdout = log; sys.stderr = log; sys.argv = [os.path.abspath(sys.argv[2])] + sys.argv[3:]; runpy.run_path(sys.argv[0], run_name=''__main__'')"'

    $argList = @("-u", "-c", $runnerCode, (Format-QuotedArg $LogRelPath), (Format-QuotedArg $ScriptRelPath))
    foreach ($arg in $ScriptArgs) {
        $argList += (Format-QuotedArg $arg)
    }

    $savedEnv = @{}
    foreach ($k in $ExtraEnv.Keys) {
        $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
        [Environment]::SetEnvironmentVariable($k, [string]$ExtraEnv[$k], "Process")
    }

    try {
        $proc = Start-Process -FilePath $PythonExe `
            -ArgumentList $argList `
            -WorkingDirectory $RepoRoot `
            -WindowStyle Hidden `
            -PassThru
    }
    finally {
        foreach ($k in $ExtraEnv.Keys) {
            [Environment]::SetEnvironmentVariable($k, $savedEnv[$k], "Process")
        }
    }

    return [PSCustomObject]@{
        name    = $Name
        pid     = $proc.Id
        log     = $LogRelPath
        script  = $ScriptRelPath
        args    = ($ScriptArgs -join " ")
    }
}

Push-Location $RepoRoot
try {
    Write-Host "[1/4] Starting MCMT Docker stack in $RepoRoot..." -ForegroundColor Cyan
    & docker compose up -d
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose up -d failed with exit code $LASTEXITCODE"
    }

    Write-Host "[2/4] Waiting up to 30s for http://localhost:8001/health..." -ForegroundColor Cyan
    $healthy = $false
    $lastStatus = $null
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $resp = Invoke-RestMethod -Uri "http://localhost:8001/health" -Method Get -TimeoutSec 3
            $lastStatus = $resp
            if (
                $resp.status -eq "healthy" -and
                $resp.components.postgres -eq "healthy" -and
                $resp.components.qdrant -eq "healthy" -and
                $resp.components.redis -eq "healthy"
            ) {
                $healthy = $true
                break
            }
        }
        catch {
            Start-Sleep -Seconds 1
            continue
        }
        Start-Sleep -Seconds 1
    }

    if (-not $healthy) {
        throw "MCMT backend did not become healthy within 30s. Last response: $($lastStatus | ConvertTo-Json -Compress)"
    }
    Write-Host "      Backend healthy (postgres, qdrant, redis)." -ForegroundColor Green

    if (-not (Test-Path $LogsDir)) {
        New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
    }

    # Prevent duplicate orphan workers if already running
    if (Test-Path $PidsFile) {
        try {
            $existing = Get-Content $PidsFile -Raw -Encoding UTF8 | ConvertFrom-Json
            foreach ($w in $existing.workers) {
                $p = Get-Process -Id ([int]$w.pid) -ErrorAction SilentlyContinue
                if ($null -ne $p) {
                    Write-Host "      Stopping stale worker '$($w.name)' (PID $($w.pid))..." -ForegroundColor Yellow
                    Stop-Process -Id ([int]$w.pid) -Force -ErrorAction SilentlyContinue
                }
            }
        }
        catch {
            Write-Warning "Could not parse existing logs/pids.json; overwriting."
        }
    }

    $workers = @()

    Write-Host "[3/4] Starting live ICT association worker..." -ForegroundColor Cyan
    $workers += Start-PythonWorker `
        -Name "ict_worker" `
        -PythonExe $VisionPython `
        -ScriptRelPath "modules/ict/live_worker.py" `
        -ScriptArgs @("--interval", "2.0") `
        -LogRelPath "logs/ict_worker.log"

    $shouldStartBot = $StartBot.IsPresent -or (Test-ValidTelegramToken -EnvPath $EnvFile)
    if ($shouldStartBot) {
        Write-Host "      Starting Telegram NLP bot (CPU-only)..." -ForegroundColor Cyan
        $workers += Start-PythonWorker `
            -Name "telegram_bot" `
            -PythonExe $BotPython `
            -ScriptRelPath "modules/attendance_bot/run_services.py" `
            -ScriptArgs @("--bot") `
            -LogRelPath "logs/telegram_bot.log" `
            -ExtraEnv @{
                "CUDA_VISIBLE_DEVICES" = "-1"
                "TF_CPP_MIN_LOG_LEVEL" = "2"
                "TF_USE_LEGACY_KERAS"  = "1"
            }
    }
    else {
        Write-Host "      Skipping Telegram bot (no valid TELEGRAM_BOT_TOKEN in .env; pass -StartBot to force)." -ForegroundColor DarkGray
    }

    if ($Mode -eq "full") {
        Write-Host "      Starting Vision pipeline (headless) & Classroom Scanner (CPU-only)..." -ForegroundColor Cyan
        $visionArgs = @("--headless")
        if (-not [string]::IsNullOrWhiteSpace($CameraSource)) {
            $visionArgs += @("--source", $CameraSource)
        }
        $workers += Start-PythonWorker `
            -Name "vision_worker" `
            -PythonExe $VisionPython `
            -ScriptRelPath "modules/vision/main_pipeline.py" `
            -ScriptArgs $visionArgs `
            -LogRelPath "logs/vision_worker.log"

        $workers += Start-PythonWorker `
            -Name "attendance_scanner" `
            -PythonExe $BotPython `
            -ScriptRelPath "modules/attendance_bot/run_services.py" `
            -ScriptArgs @("--scanner") `
            -LogRelPath "logs/attendance_scanner.log" `
            -ExtraEnv @{
                "CUDA_VISIBLE_DEVICES" = "-1"
                "TF_CPP_MIN_LOG_LEVEL" = "2"
                "TF_USE_LEGACY_KERAS"  = "1"
            }
    }

    Start-Sleep -Seconds 2
    foreach ($w in $workers) {
        $alive = Get-Process -Id ([int]$w.pid) -ErrorAction SilentlyContinue
        if ($null -eq $alive) {
            Write-Warning "Worker '$($w.name)' (PID $($w.pid)) exited early. Inspect $($w.log)."
        }
    }

    $manifest = [PSCustomObject]@{
        started_at = (Get-Date).ToString("o")
        mode       = $Mode
        repo_root  = $RepoRoot
        workers    = $workers
    }
    $manifest | ConvertTo-Json -Depth 5 | Set-Content -Path $PidsFile -Encoding UTF8

    Write-Host "[4/4] MCMT Integration Stack Started (Mode: $Mode)" -ForegroundColor Green
    $workers | Format-Table -Property name, pid, log, args -AutoSize

    Write-Host "Browser URLs:" -ForegroundColor Cyan
    Write-Host "  Live Dashboard : http://localhost:8001/dashboard"
    Write-Host "  Swagger UI     : http://localhost:8001/docs"
    Write-Host "  Health Check   : http://localhost:8001/health"
    Write-Host "  Qdrant UI      : http://localhost:6333/dashboard"
}
finally {
    Pop-Location
}
