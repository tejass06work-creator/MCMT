[CmdletBinding()]
param(
    [switch]$StopDocker
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PidsFile = Join-Path $RepoRoot "logs\pids.json"

if (Test-Path $PidsFile) {
    $manifest = Get-Content $PidsFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $workers = @($manifest.workers)
    if ($workers.Count -eq 0) {
        Write-Host "No worker PIDs listed in logs/pids.json." -ForegroundColor Yellow
    }
    else {
        foreach ($w in $workers) {
            $workerPid = [int]$w.pid
            $proc = Get-Process -Id $workerPid -ErrorAction SilentlyContinue
            if ($null -ne $proc) {
                Write-Host "Stopping worker '$($w.name)' (PID $workerPid)..." -ForegroundColor Cyan
                Stop-Process -Id $workerPid -Force -ErrorAction SilentlyContinue
                $proc.WaitForExit(5000) | Out-Null
                Write-Host "  Stopped '$($w.name)' (PID $workerPid)." -ForegroundColor Green
            }
            else {
                Write-Host "Worker '$($w.name)' (PID $workerPid) already exited." -ForegroundColor DarkGray
            }
        }
    }
    Remove-Item -Path $PidsFile -Force -ErrorAction SilentlyContinue
    Write-Host "Removed $PidsFile." -ForegroundColor Green
}
else {
    Write-Host "No logs/pids.json found; no tracked workers to stop." -ForegroundColor Yellow
}

if ($StopDocker) {
    Push-Location $RepoRoot
    try {
        Write-Host "Stopping MCMT Docker containers (docker compose down)..." -ForegroundColor Cyan
        & docker compose down
        if ($LASTEXITCODE -ne 0) {
            throw "docker compose down failed with exit code $LASTEXITCODE"
        }
        Write-Host "MCMT Docker containers stopped." -ForegroundColor Green
    }
    finally {
        Pop-Location
    }
}
else {
    Write-Host "Docker containers left running (pass -StopDocker to run docker compose down)." -ForegroundColor DarkGray
}
