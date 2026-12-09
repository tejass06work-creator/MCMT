# MCMT — Multi-Camera Multi-Target Tracking & Attendance Platform

Integrated FastAPI + PostgreSQL (`pgvector`) + Qdrant + Redis backend combined with **Edge Vision (YOLOv8n + ByteTrack + deterministic 256-D OSNet)**, **Inter-Camera Tracking (ICT Hungarian matcher + campus topology graph)**, **Facial Attendance (`Facenet512` + `RetinaFace`)**, and a **Telegram NLP Bot**.

---

## Repository Layout

```text
├── app/                     # FastAPI backend, SQLAlchemy/Alembic, Qdrant & Redis clients, Dashboard UI
├── clients/                 # Typed httpx clients for Vision, Attendance/Bot, and ICT modules
├── config/                  # Unified camera topology & API settings (topology.json, loader.py)
├── modules/
│   ├── vision/              # YOLOv8n + ByteTrack + OSNet (512->256 orthogonal projector) pipeline
│   ├── ict/                 # CampusTopology graph + Hungarian cost matcher + live_worker.py
│   └── attendance_bot/      # DeepFace Facenet512 scanner/registration + Telegram NLP bot
└── scripts/                 # Orchestration (start/stop/reset) & end-to-end verification suite
```

---

## Prerequisites & Two-Venv Architecture

- **Docker Desktop** (with Docker Compose v2)
- **Python 3.11** (Windows host workers split into two isolated virtual environments to avoid PyTorch vs TensorFlow dependency conflicts and stay within a **6 GB VRAM** budget):

| Virtual Env | Modules Run | Compute / VRAM Target |
| :--- | :--- | :--- |
| **`.venv-vision`** | `modules/vision` (`YOLOv8n` + `OSNet`), `modules/ict/live_worker.py` | CUDA FP16 for Vision (~1.1–1.8 GB VRAM) + CPU (`<1 ms`) for ICT |
| **`.venv-bot`** | `modules/attendance_bot` (`RetinaFace` + `Facenet512`, Telegram Bot) | **CPU-only** (`CUDA_VISIBLE_DEVICES=-1`, 0 MB VRAM) |
| **Docker Stack** | `mcmt_fastapi`, `mcmt_postgres`, `mcmt_qdrant`, `mcmt_redis` | CPU containers (0 MB VRAM) |

### Environment Setup (One-Time)

```powershell
# 1. Vision + ICT venv
python -m venv .venv-vision
.\.venv-vision\Scripts\python.exe -m pip install -r modules\vision\requirements.txt -r modules\ict\requirements.txt httpx python-dotenv

# 2. Attendance + Bot venv (CPU-only TensorFlow/DeepFace + Telegram)
python -m venv .venv-bot
.\.venv-bot\Scripts\python.exe -m pip install -r modules\attendance_bot\requirements.txt httpx python-dotenv

# 3. Copy environment template and configure optional tokens
Copy-Item .env.example .env
```

Pre-cached offline weights:
- Vision weights: `modules/vision/weights/yolov8n.pt`, `modules/vision/weights/osnet_proj_512_256.pt`, and `torchreid` checkpoint cache (`osnet_x1_0`).
- Attendance face weights: `C:\Users\<user>\.deepface\weights\facenet512_weights.h5` and `retinaface.h5`.

---

## Port Map

| Service | Host Port | Container Port | Notes |
| :--- | :---: | :---: | :--- |
| **FastAPI (`mcmt_fastapi`)** | `8001` | `8000` | REST API, Dashboard (`/dashboard`), Swagger (`/docs`) |
| **PostgreSQL (`mcmt_postgres`)** | `5433` | `5432` | `pgvector/pgvector:pg16` (`mcmt_tracking`) |
| **Qdrant (`mcmt_qdrant`)** | `6333` | `6333` | `appearance_embeddings` (256-D), `face_embeddings` (512-D) |
| **Redis (`mcmt_redis`)** | `6380` | `6379` | Live location cache (flushed to Postgres every 5s) |

---

## One-Command Orchestration

### Start Integrated Stack

```powershell
# Demo mode: Docker stack + Health check + Live ICT worker (+ Telegram bot if token is configured)
.\scripts\start_integration.ps1 -Mode demo

# Full mode: Also launches headless Vision pipeline & Classroom Attendance Scanner
.\scripts\start_integration.ps1 -Mode full -CameraSource "path\to\video.mp4"

# Force starting Telegram bot alongside demo mode
.\scripts\start_integration.ps1 -Mode demo -StartBot
```

### Stop Workers (and Optionally Docker)

```powershell
# Stop background ML workers cleanly (leaves Docker containers running)
.\scripts\stop_integration.ps1

# Stop background workers AND bring down MCMT Docker containers
.\scripts\stop_integration.ps1 -StopDocker
```

### Reset Demo Data Before Review

```powershell
.\scripts\reset_demo_data.ps1 -Force
```

---

## Verification & Unit Tests

```powershell
# Master cross-module dry run (Health + Dashboard + OSNet + ICT + Attendance/Anchoring + Postgres flush + Bot)
.\.venv-vision\Scripts\python.exe scripts\verify_full_integration.py

# Individual phase verification & standalone module unit suites
.\.venv-vision\Scripts\python.exe -m pytest modules\ict\tests -q
.\.venv-bot\Scripts\python.exe -m pytest modules\attendance_bot\tests -q
```

---

## Browser URLs & Reference Docs

- **Live Monitoring & Attendance Dashboard (Offline-capable)**: `http://localhost:8001/dashboard`
- **API Health**: `http://localhost:8001/health`
- **Swagger UI**: `http://localhost:8001/docs`
- **Qdrant Dashboard**: `http://localhost:6333/dashboard`
- **Full Endpoint Reference**: [`TEAM_API_GUIDE.md`](TEAM_API_GUIDE.md)
- **Guide Review Checklist**: [`DEMO_RUNBOOK.md`](DEMO_RUNBOOK.md)
