# MCMT Live Demo Runbook (Guide Review Checklist)

Keep MCMT isolated on ports `8001` (FastAPI), `5433` (PostgreSQL), `6333` (Qdrant), and `6380` (Redis).

---

## 1. Pre-Demo Checklist (5 Minutes Before Review)

1. **Docker Desktop Running:** Confirm Docker Desktop is up without starting/modifying unrelated containers.
2. **Offline Model Weights Cached:**
   - Vision: `modules/vision/weights/yolov8n.pt`, `modules/vision/weights/osnet_proj_512_256.pt`, and cached `osnet_x1_0`.
   - Attendance: `%USERPROFILE%\.deepface\weights\facenet512_weights.h5` and `retinaface.h5`.
3. **Optional Fresh Slate:** Wipe earlier test records before presenting:
   ```powershell
   .\scripts\reset_demo_data.ps1 -Force
   ```
4. **Start Stack + Live Workers:**
   ```powershell
   .\scripts\start_integration.ps1 -Mode demo
   ```
   *(Pass `-Mode full` if demonstrating a live webcam or test `.mp4` feed, or `-StartBot` if `TELEGRAM_BOT_TOKEN` is set in `.env`.)*
5. **Confirm Health:** Open `http://localhost:8001/health` and verify `postgres`, `qdrant`, and `redis` all read `"healthy"`.

---

## 2. Live Demo Flow

### Option A: 100% Live 4-Person Dataset + 3-Camera OpenCV Playback (Jury Command)

Run the complete end-to-end live pipeline on the real `Face_Data` photos and `Cam_1_Classroom.MOV`, `Cam_2_Corridor.MOV`, and `Cam_3_Elevator.MOV` clips with live annotated OpenCV windows (press `q` in any window if you want to skip forward early):

```powershell
.\scripts\run_live_dataset.ps1 -ResetData
```

*(Add `-Headless` to run without OpenCV windows, `-SkipRegister` to reuse already-enrolled `registered_embeddings.json` + Postgres/Qdrant faces, or `-StartBot` if `TELEGRAM_BOT_TOKEN` is configured in `.env`.)*

### Option B: Dashboard & Offline Interactive Review (`http://localhost:8001/dashboard`)

1. **Open the Offline Dashboard:** Navigate to `http://localhost:8001/dashboard`.
   - Point out live service health pills (`Postgres`, `Qdrant`, `Redis`), the 3-camera topology SVG (`Cam_01_Classroom` → `Cam_02_Corridor` → `Cam_03_Elevator`), Live Presence Feed, NLP Search Bot, and Attendance Register.
2. **One-Click Fallback Demo (`Run Live Demo` button):**
   - Click **Run Live Demo** (`POST /api/v1/demo/simulate`) if no live camera feed is attached.
   - Watch the dashboard update automatically over ~6 seconds as `Arjun` registers attendance at `Cam_01_Classroom`, transitions to `Cam_02_Corridor`, and reaches `Cam_03_Elevator`.
   - Inspect the reconstructed horizontal path in **Global Trajectory Reconstructor** (`Cam_01_Classroom → Cam_02_Corridor → Cam_03_Elevator`) and export attendance CSV if requested.
3. **Interactive Query Bot:**
   - In the dashboard NLP widget (or Telegram if `-StartBot` is running), ask:
     - `Where is Arjun?` → returns `Cam_03_Cafeteria`
     - `Path of Arjun` / `Trajectory of Arjun` (Telegram) → returns 3-camera trajectory
     - `/live` or `Who is on campus?` → returns active tracked targets
4. **Inspect Storage Backends (Optional Deep Dive):**
   - **Swagger UI:** `http://localhost:8001/docs` (show `/api/v1/tracking/*`, `/api/v1/attendance/*`, `/api/v1/bot/*`).
   - **Qdrant Dashboard:** `http://localhost:6333/dashboard` (`appearance_embeddings` 256-D COSINE and `face_embeddings` 512-D COSINE).
   - **Cross-Module Dry Run Proof:**
     ```powershell
     .\.venv-vision\Scripts\python.exe scripts\verify_full_integration.py
     ```
5. **Clean Shutdown After Review:**
   ```powershell
   .\scripts\stop_integration.ps1
   ```
   *(Add `-StopDocker` to shut down the MCMT containers too.)*

---

## 3. Quick Troubleshooting Table

| Symptom | Cause | Quick Fix |
| :--- | :--- | :--- |
| **`/health` returns `503` or unreachable** | Containers stopped or still booting | Run `docker compose up -d`; inspect `docker compose logs --tail=40 api`. |
| **Worker exited immediately after start** | Missing `.env` token or camera index conflict | Check `logs/ict_worker.log`, `logs/telegram_bot.log`, or `logs/vision_worker.log`. |
| **CUDA OOM during `-Mode full`** | Another GPU app active or TensorFlow grabbed VRAM | Confirm `.venv-bot` uses `CUDA_VISIBLE_DEVICES=-1`; switch to `-Mode demo` + **Run Live Demo**. |
| **Stale identities cluttering dashboard** | Previous dry-run / test records in DB/Qdrant/Redis | Run `.\scripts\reset_demo_data.ps1 -Force`. |
| **Duplicate attendance not inserted** | Intentional cooldown (`ATTENDANCE_COOLDOWN_SECONDS=300`) | Wait for cooldown or run `reset_demo_data.ps1 -Force` for a fresh classroom entry. |
