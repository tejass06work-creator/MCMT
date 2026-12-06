# MCMT — Multi-Camera Multi-Target Tracking & Attendance Backend

Standalone FastAPI + PostgreSQL (`pgvector`) + Qdrant + Redis backend for cross-camera person re-identification, facial recognition attendance, and Telegram NLP location queries.

---

## Prerequisites

- **Docker Desktop** (with Docker Compose v2)
- Optional for local script execution outside Docker: Python 3.11+ (`pip install -r requirements.txt`)

---

## Quick Start

1. **Start the entire stack** from `C:\projects\mcmt`:
   ```powershell
   docker compose up -d --build
   ```

2. **Apply database migrations** (first run or after schema updates):
   ```powershell
   docker exec mcmt_fastapi alembic upgrade head
   ```

3. **Verify service health & UI**:
   - **Live Dashboard (Offline-capable)**: `http://localhost:8001/dashboard`
   - API Health: `http://localhost:8001/health`
   - Swagger UI: `http://localhost:8001/docs`
   - Qdrant Dashboard: `http://localhost:6333/dashboard`

---

## Port Map

| Service | Host Port | Container Port | Notes |
| :--- | :---: | :---: | :--- |
| **FastAPI (`mcmt_fastapi`)** | `8001` | `8000` | REST API & Swagger docs |
| **PostgreSQL (`mcmt_postgres`)** | `5433` | `5432` | `pgvector/pgvector:pg16` (`mcmt_tracking`) |
| **Qdrant (`mcmt_qdrant`)** | `6333` | `6333` | `appearance_embeddings` (256-D), `face_embeddings` (512-D) |
| **Redis (`mcmt_redis`)** | `6380` | `6379` | Live location cache (flushed to Postgres every 5s) |

---

## End-to-End Multi-Camera Simulation

Run the full cross-camera simulation (attendance registration, face matching, 3-camera tracklet ingestion, Re-ID merging, live location lookup, and trajectory reconstruction):

```powershell
# Inside the running API container:
docker exec -e BASE_URL=http://localhost:8000 mcmt_fastapi python scripts/simulate_e2e.py

# Or from the host (with httpx installed):
python scripts/simulate_e2e.py
```

---

## Collaborator Integration

- **Starter Python Clients**: Import ready-to-use `httpx` clients from [`clients/`](clients/):
  - Dev 2 (Kavya — Edge Vision): `clients.VisionTrackingClient` ([`clients/dev2_vision_client.py`](clients/dev2_vision_client.py))
  - Dev 3 (Vinuthna — Attendance & Bot): `clients.AttendanceBotClient` ([`clients/dev3_attendance_bot_client.py`](clients/dev3_attendance_bot_client.py))
  - Dev 4 (Abhishek — Cross-Camera ICT): `clients.ICTAssociationClient` ([`clients/dev4_ict_client.py`](clients/dev4_ict_client.py))
- **Full Endpoint Reference & Sample Payloads**: See [`TEAM_API_GUIDE.md`](TEAM_API_GUIDE.md).
