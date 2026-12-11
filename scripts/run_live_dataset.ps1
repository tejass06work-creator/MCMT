[CmdletBinding()]
param(
    [switch]$ResetData,
    [switch]$SkipRegister,
    [switch]$Headless,
    [switch]$StartBot,
    [string]$DataRoot = "C:\projects\mcmt\data",
    [switch]$UseOriginal4K
)

$ErrorActionPreference = "Stop"

if ($ResetData -and $SkipRegister) {
    Write-Host "[!] Error: -ResetData clears 'students' and 'face_embeddings', so -SkipRegister cannot be combined with it." -ForegroundColor Red
    Write-Host "    Run '.\scripts\run_live_dataset.ps1 -ResetData' alone for a clean enrollment + replay." -ForegroundColor Yellow
    exit 1
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VisionPython = Join-Path $RepoRoot ".venv-vision\Scripts\python.exe"
$BotPython = Join-Path $RepoRoot ".venv-bot\Scripts\python.exe"
$LogsDir = Join-Path $RepoRoot "logs"
$EnvFile = Join-Path $RepoRoot ".env"
$FaceDataDir = Join-Path $DataRoot "Face_Data"
$VideoDir = Join-Path $DataRoot "video_tapes"

if (-not (Test-Path $VisionPython)) { throw "Missing .venv-vision python: $VisionPython" }
if (-not (Test-Path $BotPython)) { throw "Missing .venv-bot python: $BotPython" }
if (-not (Test-Path $FaceDataDir)) { throw "Missing Face_Data dir: $FaceDataDir" }
if (-not (Test-Path $VideoDir)) { throw "Missing video_tapes dir: $VideoDir" }

function Test-ValidTelegramToken {
    param([string]$EnvPath)
    if (-not (Test-Path $EnvPath)) { return $false }
    foreach ($line in Get-Content $EnvPath -Encoding UTF8) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
        if ($trimmed -match "^TELEGRAM_BOT_TOKEN\s*=\s*(.+)$") {
            $val = $Matches[1].Trim().Trim('"').Trim("'")
            if ([string]::IsNullOrWhiteSpace($val)) { return $false }
            $lower = $val.ToLowerInvariant()
            if ($lower.StartsWith("your_") -or $lower.StartsWith("your-") -or $lower -eq "changeme" -or $lower.Contains("placeholder") -or $lower.StartsWith("<")) {
                return $false
            }
            return $true
        }
    }
    return $false
}

Push-Location $RepoRoot
try {
    if (-not (Test-Path $LogsDir)) {
        New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
    }

    Write-Host "[1/6] Ensuring MCMT Docker stack is healthy..." -ForegroundColor Cyan
    & docker compose up -d
    if ($LASTEXITCODE -ne 0) { throw "docker compose up -d failed" }

    $healthy = $false
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $r = Invoke-RestMethod -Uri "http://localhost:8001/health" -Method Get -TimeoutSec 3
            if ($r.status -eq "healthy") { $healthy = $true; break }
        } catch {
            Start-Sleep -Seconds 1
            continue
        }
        Start-Sleep -Seconds 1
    }
    if (-not $healthy) { throw "MCMT backend did not become healthy within 30s" }
    Write-Host "      Backend healthy at http://localhost:8001" -ForegroundColor Green

    if ($ResetData) {
        Write-Host "[2/6] Resetting stale demo/test data..." -ForegroundColor Cyan
        & "$PSScriptRoot\reset_demo_data.ps1" -Force
        if ($LASTEXITCODE -ne 0) { throw "reset_demo_data.ps1 failed" }
    }
    else {
        Write-Host "[2/6] Keeping existing DB/Qdrant/Redis state (pass -ResetData to wipe)." -ForegroundColor DarkGray
    }

    # Unified integration environment variables
    $env:MCMT_API_URL = "http://localhost:8001"
    $env:API_BASE_URL = "http://localhost:8001"
    $env:GSHEET_ENABLED = "false"
    $env:MCMT_QDRANT_FACE_SEARCH = "true"
    $env:MCMT_FACE_DATA_DIR = $FaceDataDir
    $env:ATTENDANCE_COOLDOWN_SECONDS = "300"

    if (-not $SkipRegister) {
        Write-Host "[3/6] Enrolling real faces from $FaceDataDir (CPU-only)..." -ForegroundColor Cyan
        $env:CUDA_VISIBLE_DEVICES = "-1"
        $env:TF_CPP_MIN_LOG_LEVEL = "2"
        $env:TF_USE_LEGACY_KERAS = "1"
        & $BotPython "modules\attendance_bot\src\face_reid\register_students.py" --data-dir "$FaceDataDir"
        $regExit = $LASTEXITCODE
        Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
        if ($regExit -ne 0) { throw "Face registration failed with exit code $regExit" }
    }
    else {
        Write-Host "[3/6] Skipping face registration (-SkipRegister)." -ForegroundColor DarkGray
    }

    Write-Host "[4/6] Preparing/probing 3-camera clips from $VideoDir..." -ForegroundColor Cyan
    if ($UseOriginal4K) {
        $probeJson = & $VisionPython -c "import cv2, json, pathlib; vd=pathlib.Path(r'$VideoDir'); clips=[('Cam_01_Classroom','Cam_1_Classroom.MOV'),('Cam_02_Corridor','Cam_2_Corridor.MOV'),('Cam_03_Elevator','Cam_3_Elevator.MOV')]; out={};
for cid, fn in clips:
    p=vd/fn; cap=cv2.VideoCapture(str(p)); fps=float(cap.get(cv2.CAP_PROP_FPS) or 30.0); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    out[cid]={'cached_path': str(p), 'duration_sec': n/(fps if fps>0 else 30.0), 'fps': fps}
print(json.dumps(out))"
        if ($LASTEXITCODE -ne 0) { throw "Video probe failed" }
        $clipMap = $probeJson | ConvertFrom-Json
        $visionSkipCam1 = "6"
        $visionSkipCam2 = "6"
        $visionSkipCam3 = "4"
        $scannerSkip = "10"
    }
    else {
        $cacheOut = & $VisionPython "scripts\prepare_video_cache.py" "$VideoDir"
        if ($LASTEXITCODE -ne 0) { throw "prepare_video_cache.py failed" }
        $cacheOut | Out-Host
        $clipMap = (Get-Content (Join-Path $LogsDir "cache\manifest.json") -Raw -Encoding UTF8) | ConvertFrom-Json
        $visionSkipCam1 = "2"
        $visionSkipCam2 = "2"
        $visionSkipCam3 = "2"
        $scannerSkip = "4"
    }

    $vid1 = $clipMap.Cam_01_Classroom.cached_path
    $dur1 = [double]$clipMap.Cam_01_Classroom.duration_sec
    $vid2 = $clipMap.Cam_02_Corridor.cached_path
    $dur2 = [double]$clipMap.Cam_02_Corridor.duration_sec
    $vid3 = $clipMap.Cam_03_Elevator.cached_path
    $dur3 = [double]$clipMap.Cam_03_Elevator.duration_sec

    $nowUnix = [double][DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $T1 = [math]::Round($nowUnix - ($dur1 + $dur2 + $dur3 + 40.0), 3)
    $T2 = [math]::Round($T1 + $dur1 + 10.0, 3)
    $T3 = [math]::Round($T2 + $dur2 + 10.0, 3)

    Write-Host ("      Synchronized Clock -> T1={0:F2} (dur={1:F1}s) | T2={2:F2} (dur={3:F1}s) | T3={4:F2} (dur={5:F1}s)" -f $T1, $dur1, $T2, $dur2, $T3, $dur3) -ForegroundColor DarkCyan

    $headlessArg = @()
    if ($Headless) { $headlessArg = @("--headless") }

    $rawVid1 = Join-Path $VideoDir "Cam_1_Classroom.MOV"

    Write-Host "[5/6] Running live 3-stage pipeline..." -ForegroundColor Cyan
    Write-Host "  --> Stage A1: Vision (Cam_01_Classroom)" -ForegroundColor Yellow
    & $VisionPython "modules\vision\main_pipeline.py" --camera-id "Cam_01_Classroom" --source "$vid1" --base-timestamp "$T1" --frame-skip $visionSkipCam1 --reid-interval 5 @headlessArg
    if ($LASTEXITCODE -ne 0) { throw "Vision Stage A failed" }

    Write-Host "  --> Stage A2: Classroom Face Scanner & Anchoring on 1080p active windows (CPU-only)" -ForegroundColor Yellow
    $env:CUDA_VISIBLE_DEVICES = "-1"
    $env:TF_CPP_MIN_LOG_LEVEL = "2"
    $env:TF_USE_LEGACY_KERAS = "1"
    & $BotPython "modules\attendance_bot\src\face_reid\classroom_scanner.py" --source "$rawVid1" --camera-id "Cam_01_Classroom" --base-timestamp "$T1" --frame-skip $scannerSkip --vision-gated @headlessArg
    $scanExit = $LASTEXITCODE
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    if ($scanExit -ne 0) { throw "Classroom Scanner Stage A failed" }

    Write-Host "  --> Stage A3: ICT Association (--once)" -ForegroundColor Yellow
    & $VisionPython "modules\ict\live_worker.py" --once --api-url "http://localhost:8001"
    if ($LASTEXITCODE -ne 0) { throw "ICT Stage A failed" }

    Write-Host "  --> Stage B1: Vision (Cam_02_Corridor)" -ForegroundColor Yellow
    & $VisionPython "modules\vision\main_pipeline.py" --camera-id "Cam_02_Corridor" --source "$vid2" --base-timestamp "$T2" --frame-skip $visionSkipCam2 --reid-interval 5 @headlessArg
    if ($LASTEXITCODE -ne 0) { throw "Vision Stage B failed" }

    Write-Host "  --> Stage B2: ICT Association (--once)" -ForegroundColor Yellow
    & $VisionPython "modules\ict\live_worker.py" --once --api-url "http://localhost:8001"
    if ($LASTEXITCODE -ne 0) { throw "ICT Stage B failed" }

    Write-Host "  --> Stage C1: Vision (Cam_03_Elevator)" -ForegroundColor Yellow
    & $VisionPython "modules\vision\main_pipeline.py" --camera-id "Cam_03_Elevator" --source "$vid3" --base-timestamp "$T3" --frame-skip $visionSkipCam3 --reid-interval 5 @headlessArg
    if ($LASTEXITCODE -ne 0) { throw "Vision Stage C failed" }

    Write-Host "  --> Stage C2: ICT Association (--once)" -ForegroundColor Yellow
    & $VisionPython "modules\ict\live_worker.py" --once --api-url "http://localhost:8001"
    if ($LASTEXITCODE -ne 0) { throw "ICT Stage C failed" }

    if ($StartBot -and (Test-ValidTelegramToken -EnvPath $EnvFile)) {
        Write-Host "      Starting Telegram NLP bot in background..." -ForegroundColor Cyan
        $env:CUDA_VISIBLE_DEVICES = "-1"
        $botLog = Join-Path $LogsDir "telegram_bot.log"
        $runnerCode = '"import os, runpy, sys; log = open(sys.argv[1], ''a'', buffering=1, encoding=''utf-8''); os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2); sys.stdout = log; sys.stderr = log; sys.argv = [os.path.abspath(sys.argv[2])] + sys.argv[3:]; runpy.run_path(sys.argv[0], run_name=''__main__'')"'
        $botProc = Start-Process -FilePath $BotPython -ArgumentList @("-u", "-c", $runnerCode, "logs/telegram_bot.log", "modules/attendance_bot/run_services.py", "--bot") -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru
        Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
        Write-Host "      Telegram bot started (PID $($botProc.Id), log=logs/telegram_bot.log)." -ForegroundColor Green
    }
    elseif ($StartBot) {
        Write-Host "      -StartBot passed but no valid TELEGRAM_BOT_TOKEN in .env; skipping." -ForegroundColor Yellow
    }

    Write-Host "[6/6] Live Pipeline Summary (waiting 6s for Postgres flush)..." -ForegroundColor Cyan
    Start-Sleep -Seconds 6

    $students = Invoke-RestMethod -Uri "http://localhost:8001/api/v1/attendance/students" -Method Get
    $logs = Invoke-RestMethod -Uri "http://localhost:8001/api/v1/attendance/logs?limit=50" -Method Get
    $live = Invoke-RestMethod -Uri "http://localhost:8001/api/v1/bot/live" -Method Get

    Write-Host "`n--- Enrolled Students ($($students.Count)) ---" -ForegroundColor Green
    $students | Format-Table roll_number, name -AutoSize

    Write-Host "--- Attendance Logs ($($logs.Count)) ---" -ForegroundColor Green
    $logs | Format-Table student_name, roll_number, camera_id, confidence_score, timestamp -AutoSize

    Write-Host "--- Live Presence ($($live.active_count)) ---" -ForegroundColor Green
    $live.locations | Format-Table student_name, roll_number, last_known_location, timestamp -AutoSize

    Write-Host "--- Reconstructed Trajectories ---" -ForegroundColor Green
    foreach ($name in @("Tejas", "Abhishek", "Vinuthna", "Kavya")) {
        try {
            $traj = Invoke-RestMethod -Uri "http://localhost:8001/api/v1/tracking/trajectory/$name" -Method Get
            Write-Host ("  {0}: {1} (obs={2})" -f $name, ($traj.camera_sequence -join " -> "), $traj.total_observations) -ForegroundColor Cyan
        }
        catch {
            Write-Host ("  {0}: no trajectory yet" -f $name) -ForegroundColor DarkGray
        }
    }

    Write-Host "`nDashboard: http://localhost:8001/dashboard | Swagger: http://localhost:8001/docs | Qdrant: http://localhost:6333/dashboard" -ForegroundColor Green
}
finally {
    Pop-Location
}
