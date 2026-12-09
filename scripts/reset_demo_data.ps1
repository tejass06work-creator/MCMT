[CmdletBinding()]
param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot

if (-not $Force) {
    $reply = Read-Host "This will wipe MCMT Redis live_location:* keys, Postgres tables (students, attendance, live_locations), and Qdrant collections. Continue? [y/N]"
    if ($reply -notin @("y", "Y", "yes", "YES")) {
        Write-Host "Aborted." -ForegroundColor Yellow
        exit 0
    }
}

Push-Location $RepoRoot
try {
    Write-Host "[1/4] Clearing Redis live_location:* keys..." -ForegroundColor Cyan
    $rawKeys = & docker exec mcmt_redis redis-cli --raw KEYS "live_location:*"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to list Redis keys."
    }
    $deletedCount = 0
    foreach ($k in $rawKeys) {
        $key = ([string]$k).Trim()
        if (-not [string]::IsNullOrWhiteSpace($key)) {
            & docker exec mcmt_redis redis-cli DEL "$key" | Out-Null
            $deletedCount++
        }
    }
    Write-Host "      Deleted $deletedCount Redis key(s)." -ForegroundColor Green

    Write-Host "[2/4] Truncating PostgreSQL tables (attendance, live_locations, students)..." -ForegroundColor Cyan
    & docker exec mcmt_postgres psql -U mcmt_admin -d mcmt_tracking -c "TRUNCATE TABLE attendance, live_locations, students RESTART IDENTITY CASCADE;"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to truncate Postgres tables."
    }

    Write-Host "[3/4] Resetting Qdrant collections & restarting mcmt_fastapi..." -ForegroundColor Cyan
    foreach ($col in @("appearance_embeddings", "face_embeddings")) {
        try {
            Invoke-RestMethod -Uri "http://localhost:6333/collections/$col" -Method Delete -TimeoutSec 5 | Out-Null
        }
        catch {
            # Ignore 404 if collection already absent
        }
    }
    & docker compose restart api
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to restart api container."
    }

    Write-Host "[4/4] Verifying http://localhost:8001/health..." -ForegroundColor Cyan
    $healthy = $false
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $resp = Invoke-RestMethod -Uri "http://localhost:8001/health" -Method Get -TimeoutSec 3
            if ($resp.status -eq "healthy") {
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
        throw "Backend failed to report healthy after reset."
    }
    Write-Host "Demo data reset complete. Stack is healthy and clean." -ForegroundColor Green
}
finally {
    Pop-Location
}
