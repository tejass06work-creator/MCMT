# MCMT Engineering Report Handoff — Forensic Ground-Truth Extraction

**Extraction Timestamp:** `2026-12-21`  
**Repository Root:** `C:\projects\mcmt\tejas's BAckend`  
**Active Git Branch:** `integration` (`HEAD` at `7ddd521`; tag `v1.0-demo` at `aa638f8`)  
**Extraction Mode:** Read-only forensic inspection across source files, configs, `.venv-vision`, `.venv-bot`, `C:\projects\mcmt\data`, `logs/`, and automated test suites.  
**Runtime Note:** Docker Desktop (`dockerDesktopLinuxEngine`) and MCMT containers were **not running** at the exact time of this extraction; live container queries are explicitly tagged `[DOCKER STOPPED AT EXTRACTION TIME]`, and unavailable host GPU telemetry is tagged `[NOT MEASURED]`.

---

## 1. Executive Project Overview ("What Is Being Done")

### 1.1 Problem Statement & Objectives
Traditional campus CCTV networks record isolated, single-camera streams that require manual review to track an individual across buildings and rely on manual or hardware-dedicated roll calls for classroom attendance. Furthermore, naive cross-camera appearance matching breaks down under illumination changes and visually similar clothing, while naive classroom face recognition lacks spatial binding to multi-object tracker IDs when multiple students enter simultaneously.

The **Multi-Camera Multi-Target (MCMT)** platform solves this end-to-end by unifying four engineering subsystems behind a central asynchronous FastAPI orchestration layer:
1. **Edge Vision Ingestion (`modules/vision`):** Detects and tracks pedestrians per camera stream using `YOLOv8n` + `ByteTrack`, and extracts a deterministic `256-D` L2-normalized `osnet_x1_0` appearance embedding per tracklet.
2. **Spatio-Temporal Inter-Camera Tracking (`modules/ict`):** Maintains a directed `NetworkX` campus topology graph (`Cam_01_Classroom` → `Cam_02_Corridor` → `Cam_03_Elevator`) and solves conflict-free global identity assignment via visual cosine + temporal transition cost matrices and Hungarian bipartite matching (`scipy.optimize.linear_sum_assignment`).
3. **Facial Recognition Attendance & Identity Anchoring (`modules/attendance_bot` + `POST /api/v1/tracking/anchor`):** Enrolls student photographs (`RetinaFace` + `Facenet512`, including `.heic` iPhone images via `pillow-heif`), verifies classroom attendance with configurable TTL deduplication (`ATTENDANCE_COOLDOWN_SECONDS=300`), and spatially+temporally anchors anonymous `GID_*` tracklets via `face_bbox` into named student trajectories across all cameras.
4. **Offline-Capable Live Dashboard & Telegram NLP Bot (`app/static/*` + `modules/attendance_bot/src/bot/*`):** Serves a zero-CDN surveillance dashboard (`http://localhost:8001/dashboard`) polling every 3s, plus a natural-language Telegram assistant supporting location, live presence (`/live`), and cross-camera trajectory queries.

### 1.2 Team Module Ownership & Git Provenance

| Module / Directory | Owner / Role | Key Responsibilities | Key Source Commits (`git log`) |
| :--- | :--- | :--- | :--- |
| `app/`, `clients/`, `config/`, `migrations/`, `scripts/` | **Tejas** (Backend, Schema, Dashboard & Orchestration) | FastAPI REST API, PostgreSQL + `pgvector` models & Alembic migrations, Qdrant dual vector collections, Redis cache + 5s async DB flusher, typed `httpx` clients, unified `topology.json` & `student_roster.json`, offline dashboard, PowerShell orchestration | `ccf6875`, `ee2970a`..`aa638f8`, `9117e14`, `7ddd521` |
| `modules/vision/` | **Kavya** (Edge Vision Pipeline) | `YOLOv8n` person detection, `ByteTrack` tracking, deterministic `512→256` `osnet_x1_0` Re-ID extraction, ONNX export, throttled tracklet ingestion | `546e2e6`, `386229c`, `9117e14`, `7ddd521` |
| `modules/ict/` | **Abhishek** (Inter-Camera Association & Optimization) | Directed `CampusTopology` (`NetworkX`), visual+temporal cost matrix, Hungarian matcher + `GID_*` allocator, live polling `live_worker.py`, ONNX/ORT synthetic benchmark module | `7b1a9cc`, `d974a1e`, `ccd997e`, `9117e14` |
| `modules/attendance_bot/` | **Vinuthna** (Face Attendance & Telegram NLP Bot) | `.heic`/`.jpg`/`.png` `Facenet512`+`RetinaFace` registration, Qdrant/local face recognition scanner (`--vision-gated`), TTL cooldown `AttendanceManager`, rule/LLM NLP query parser, async Telegram bot | `d59097a`, `30b194d`, `593adc8`, `9117e14` |

### 1.3 Complete Repository Layout
- `app/`: `main.py`, `core/config.py`, `db/{models.py,session.py}`, `qdrant/client.py`, `redis/cache.py`, `schemas/contracts.py`, `services/location_flusher.py`, `api/v1/{attendance.py,tracking.py,bot.py,demo.py}`, `static/{dashboard.html,dashboard.js,styles.css}`
- `clients/`: `dev2_vision_client.py` (`VisionTrackingClient`), `dev3_attendance_bot_client.py` (`AttendanceBotClient`), `dev4_ict_client.py` (`ICTAssociationClient`)
- `config/`: `topology.json`, `student_roster.json`, `loader.py`
- `migrations/`: `env.py`, `versions/{d2cb498e246d_initial_students_and_attendance_tables.py,8774c1f9380d_add_live_locations_table.py}`
- `modules/vision/`: `main_pipeline.py`, `export_models_onnx.py`, `config/camera_config.yaml`, `src/{detectors/yolo_infer.py,trackers/bytetrack_impl.py,extractors/osnet_infer.py,networking/api_client.py}`, `weights/{yolov8n.pt,osnet_proj_512_256.pt}`
- `modules/ict/`: `live_worker.py`, `config/campus_topology.json`, `src/{association/{topology_graph.py,score_matrix.py,global_matcher.py},networking/*,optimization/*,demo/*}`, `tests/test_*.py` (12 test files), `artifacts/optimization/optimization_summary.json`
- `modules/attendance_bot/`: `run_services.py`, `src/{face_reid/{register_students.py,classroom_scanner.py},logic/attendance_manager.py,bot/{nlp_parser.py,main_bot.py},networking/api_adapter.py}`, `data/registered_embeddings.json`, `tests/test_*.py` (9 test files), `docs/*`
- `scripts/`: `start_integration.ps1`, `stop_integration.ps1`, `reset_demo_data.ps1`, `run_live_dataset.ps1`, `prepare_video_cache.py`, `simulate_e2e.py`, `verify_phase3_ict.py`, `verify_phase4_attendance_bot.py`, `verify_full_integration.py`

---

## 2. System Architecture & Technical Stack ("Using What It Is Being Done")

### 2.1 Infrastructure, Services & Exact Software Versions

#### Dockerized Backend Stack (`docker-compose.yml`, Project Name: `mcmt`)
| Service / Container | Base Image / Runtime | Host Port → Container Port | Internal Config / Role |
| :--- | :--- | :---: | :--- |
| **`mcmt_fastapi` (`api`)** | `python:3.11-slim` (`Dockerfile`, `uvicorn app.main:app --reload`) | `8001` → `8000` | FastAPI + SQLAlchemy + Alembic + CORS + `/dashboard` static UI; requirements: `fastapi>=0.111.0`, `uvicorn>=0.30.1`, `sqlalchemy>=2.0.30`, `asyncpg>=0.29.0`, `alembic>=1.13.1`, `pydantic>=2.7.4`, `pydantic-settings>=2.3.4`, `qdrant-client>=1.9.1`, `redis>=5.0.4`, `pgvector>=0.3.1`, `greenlet>=3.0.3`, `httpx>=0.27.0` |
| **`mcmt_postgres` (`postgres`)** | `pgvector/pgvector:pg16` | `5433` → `5432` | Database `mcmt_tracking` (`mcmt_admin`), `vector` extension, tables: `students`, `attendance`, `live_locations` |
| **`mcmt_qdrant` (`qdrant`)** | `qdrant/qdrant:latest` | `6333` → `6333` | Vector similarity DB + UI (`/dashboard`); collections: `appearance_embeddings` (`256-D`), `face_embeddings` (`512-D`) |
| **`mcmt_redis` (`redis`)** | `redis:alpine` | `6380` → `6379` | Real-time `live_location:<identifier>` key-value cache (`86400s` TTL) |

#### Host Python Virtual Environments (Verified via `importlib.metadata`)
| Environment | Python | Verified Installed Package Versions | Placement & Compute |
| :--- | :--- | :--- | :--- |
| **`.venv-vision`** (Vision + ICT) | `Python 3.11.9` | `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, `ultralytics==8.4.173`, `torchreid==1.4.0`, `opencv-python==5.1.0.95`, `scipy==1.17.1`, `networkx==3.6.1`, `httpx==0.29.0`, `onnxruntime==1.32.0`, `numpy==2.4.6`, `pydantic==2.14.4`, `pyyaml==6.0.4`, `python-dotenv==1.2.4`, `pytest==9.2.0` | Vision: CUDA FP16 (`quantize="fp16"`, `model.half()`) with CPU fallback; ICT worker: pure CPU (`NumPy`/`SciPy`/`NetworkX`) |
| **`.venv-bot`** (Attendance + Bot) | `Python 3.11.9` | `tensorflow==2.21.0`, `tf_keras==2.21.0`, `keras==3.16.0`, `deepface==0.0.101`, `retina-face==0.0.18`, `pillow-heif==1.9.0`, `pillow==13.0.0`, `python-telegram-bot==22.8`, `gspread==6.2.1`, `google-auth==2.58.1`, `cachetools==7.2.0`, `pandas==3.1.2`, `httpx==0.28.1`, `numpy==2.4.6`, `opencv-python==5.1.0.95`, `python-dotenv==1.2.4`, `pytest==9.2.0` | Enforced **CPU-only** (`CUDA_VISIBLE_DEVICES=-1`, `TF_CPP_MIN_LOG_LEVEL=2`, `TF_USE_LEGACY_KERAS=1`) |

#### Local Cached Model Weight Artifacts (Verified on Disk)
| Artifact | Size (bytes) | Location |
| :--- | :---: | :--- |
| `yolov8n.pt` | `6,549,796` | `modules/vision/weights/yolov8n.pt` |
| `osnet_proj_512_256.pt` | `526,006` | `modules/vision/weights/osnet_proj_512_256.pt` |
| `facenet512_weights.h5` | `94,955,648` | `C:\Users\tejas\.deepface\weights\facenet512_weights.h5` |
| `retinaface.h5` | `118,667,368` | `C:\Users\tejas\.deepface\weights\retinaface.h5` |
| `osnet_x1_0` ImageNet weights | Cached in `~/.cache/torch/checkpoints` | `C:\Users\tejas\.cache\torch\checkpoints\osnet_x1_0_imagenet.pth` |

### 2.2 Host Hardware Profile & Dual-Venv / 6 GB VRAM Budget Architecture
- **OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`, 64-bit)
- **CPU:** `AMD Ryzen 7 250 w/ Radeon 780M Graphics` (`8` physical cores, `16` logical processors)
- **System RAM:** `16,050,548 KB` (`~15.31 GiB` visible memory)
- **GPU Telemetry at Extraction Time:** `[NOT MEASURED]` — `nvidia-smi` returned insufficient permissions error, `Win32_VideoController` reported `AMD Radeon 780M Graphics` (`DriverVersion 32.0.21030.11004`), and `torch.cuda.is_available()` returned `False` in the isolated extraction shell.
- **Dual-Venv Split Rationale:** Combining `torch==2.14.1+cu130` (`modules/vision`) and `tensorflow==2.21.0` + `tf_keras==2.21.0` + `deepface==0.0.101` (`modules/attendance_bot`) inside one Windows venv causes ABI/dependency clashes (including `httpx==0.28.1` pin for `python-telegram-bot==22.8` vs `httpx==0.29.0` and `protobuf`/`tensorboard` conflicts). Separating `.venv-vision` and `.venv-bot` eliminates cross-framework breakage.
- **6 GB VRAM Budget Design (`INTEGRATION_AUDIT.md` & `main_pipeline.py`):** Docker services, the ICT Hungarian worker, the Telegram bot, and `CUDA_VISIBLE_DEVICES=-1` TensorFlow/DeepFace face recognition execute on CPU (`0 MB` target VRAM), reserving GPU VRAM exclusively for `YOLOv8n` (`imgsz=640`, `quantize="fp16"`) and `osnet_x1_0` (`model.half()`, `reid_interval=10` default / `5` live dataset).

### 2.3 System Architecture Diagram

```mermaid
flowchart TD
    subgraph Edge["Host Edge ML Workers"]
        V1["Edge Vision Pipeline<br/>(.venv-vision: YOLOv8n + ByteTrack + OSNet 256-D)"]
        FS["Classroom Face Scanner<br/>(.venv-bot CPU-Only: RetinaFace + Facenet512)"]
        ICT["Live ICT Worker<br/>(.venv-vision CPU: CampusTopology + Hungarian)"]
        BOT["Telegram NLP Bot<br/>(.venv-bot: python-telegram-bot 22.8)"]
    end

    subgraph Docker["Isolated Docker Compose Stack (Project: mcmt)"]
        API["FastAPI Backend (:8001 -> :8000)<br/>app/main.py + /dashboard UI"]
        PG[("PostgreSQL 16 + pgvector (:5433)<br/>students, attendance, live_locations")]
        QD[("Qdrant Vector DB (:6333)<br/>appearance_embeddings (256-D), face_embeddings (512-D)")]
        RD[("Redis Cache (:6380)<br/>live_location:* (TTL 86400s)")]
        FL["Background Async Flusher<br/>(periodic_flush_loop every 5s)"]
    end

    V1 -->|"POST /api/v1/tracking/update"| API
    FS -->|"POST /api/v1/attendance/face/search<br/>POST /api/v1/attendance/mark<br/>POST /api/v1/tracking/anchor"| API
    ICT <-->|"GET /unassociated, /gallery<br/>POST /merge"| API
    BOT <-->|"GET /bot/location/{name}, /bot/live<br/>GET /tracking/trajectory/{name}"| API
    API <--> PG
    API <--> QD
    API <--> RD
    RD --> FL -->|"Upsert on_conflict_do_update"| PG
```

---

## 3. Database, Vector Store & API Specification

### 3.1 PostgreSQL Schema (`app/db/models.py`) & Alembic Migrations
- **Migration `d2cb498e246d` (`2026-12-05`):** Executes `CREATE EXTENSION IF NOT EXISTS vector`, creates `students` and `attendance`.
- **Migration `8774c1f9380d` (`2026-12-06`):** Creates `live_locations` (`identifier_key` PK, indexed `roll_number`).

| Table | Column | Type & Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| **`students`** | `roll_number` | `String`, `PRIMARY KEY`, `index=True` | Canonical student USN/roll identifier |
| | `name` | `String`, `nullable=False` | Canonical student display name |
| **`attendance`** | `id` | `Integer`, `PRIMARY KEY`, `autoincrement=True` | Event row ID |
| | `student_roll_no` | `String`, `FOREIGN KEY -> students.roll_number` | Reference to enrolled student |
| | `camera_id` | `String`, `nullable=False` | Canonical camera node (e.g., `Cam_01_Classroom`) |
| | `confidence_score` | `Float` | Face recognition cosine similarity (`[0.0, 1.0]`) |
| | `timestamp` | `DateTime` (naive UTC `TIMESTAMP WITHOUT TIME ZONE`) | Recognition timestamp (stripped of `tzinfo` for `asyncpg`) |
| **`live_locations`** | `identifier_key` | `String`, `PRIMARY KEY`, `index=True` | Normalized lowercase name or `gid_*` key |
| | `student_name` | `String`, `nullable=False` | Case-preserved display name / `GID_*` |
| | `roll_number` | `String`, `nullable=True`, `index=True` | Preserved via `func.coalesce(...)` during upserts |
| | `last_known_location` | `String`, `nullable=False` | Latest camera ID |
| | `last_seen_at` | `DateTime(timezone=True)`, `nullable=False` | Latest detection timestamp (UTC aware) |
| | `synced_at` | `DateTime(timezone=True)`, `nullable=False` | Timestamp of last 5s Redis→Postgres flush |

### 3.2 Qdrant Collections (`app/qdrant/client.py`)
| Collection | Vector Dim | Distance Metric | Payload Schema |
| :--- | :---: | :---: | :--- |
| **`appearance_embeddings`** | `256` | `COSINE` | `camera_id` (`str`), `local_track_id` (`int`), `timestamp` (`float` UTC Unix), `bbox` (`List[int]` `[x1,y1,x2,y2]`), `global_id` (`str \| None`), plus `confidence_score` & `transition_time_seconds` after `/merge` |
| **`face_embeddings`** | `512` | `COSINE` | `student_roll_no` (`str`), `student_name` (`str`) |

### 3.3 Redis Caching Layer & Async State Persistence (`app/redis/cache.py`, `app/services/location_flusher.py`, `app/api/v1/bot.py`)
- **Key Format:** `live_location:<identifier.strip().lower()>`
- **TTL:** `86400` seconds (24 hours) via `redis_client.set(..., ex=86400)`.
- **Value JSON:** `{"student_name": str, "roll_number": Optional[str], "last_known_location": str, "timestamp": ISO8601_str}`.
- **5-Second State Flusher (`periodic_flush_loop(5)`):** Scans `live_location:*` keys via `scan_iter`, deduplicates by `identifier_key` keeping latest `last_seen_at`, and executes PostgreSQL `insert(LiveLocation).on_conflict_do_update(...)`, preserving existing non-null `roll_number` via `func.coalesce`.
- **Cache-Miss DB Fallback:** `GET /api/v1/bot/location/{student_name}` queries Redis first; on miss, queries PostgreSQL `live_locations` by `identifier_key`, re-warms Redis if found, or returns HTTP `404`.

### 3.4 Complete REST API Contract Table

| Method & Path | Request Schema / Params | Key Response Fields | Consumer Module(s) |
| :--- | :--- | :--- | :--- |
| `GET /` | — | `{"message": "MCMT Backend is live, boss."}` | Health / smoke check |
| `GET /health` | — | `{"status": "healthy"\|"degraded", "components": {postgres, qdrant, redis}}` (`200` / `503`) | Orchestration, Dashboard |
| `GET /dashboard` | — | `FileResponse("app/static/dashboard.html")` | Browser UI |
| `POST /api/v1/attendance/register` | `StudentRegister`: `{name, roll_number}` | `{"status": "success", "message": ...}` (`400` if duplicate) | `AttendanceBotClient`, `register_students.py` |
| `POST /api/v1/attendance/mark` | `AttendanceRequest`: `{student_roll_no, camera_id, confidence_score, timestamp}` | Logs Postgres `attendance` + updates Redis; `{"status": "success", ...}` (`404` if unknown roll) | `AttendanceBotClient`, `attendance_manager.py` |
| `POST /api/v1/attendance/face/register` | `FaceRegisterRequest`: `{student_roll_no, student_name, face_vector[512]}` | `{"status": "registered", "point_id", ...}` | `register_students.py` (`BackendEmbeddingSync`) |
| `POST /api/v1/attendance/face/search` | `FaceSearchRequest`: `{face_vector[512], threshold=0.75, limit=3}` | `{"matches": [{point_id, student_roll_no, student_name, score}]}` | `classroom_scanner.py` (`FaceRecognizer`) |
| `GET /api/v1/attendance/logs` | Query: `roll_number?`, `camera_id?`, `limit=50` (`1..500`) | List of `{student_name, roll_number, camera_id, confidence_score, timestamp}` | Dashboard table, `AttendanceBotClient` |
| `GET /api/v1/attendance/students` | — | List of `{roll_number, name}` ordered alphabetically | Dashboard KPI, `AttendanceBackendClient` |
| `POST /api/v1/tracking/update` | `TrackletPayload`: `{camera_id, local_track_id, timestamp, bbox[4], appearance_vector[256]}` | `{"status": "ingested", "point_id"}` | `VisionTrackingClient` (`modules/vision`) |
| `GET /api/v1/tracking/unassociated` | Query: `since_timestamp=0.0`, `limit=100`, `include_vectors=false` | `{"count", "tracklets": [{point_id, payload, vector?}]}` (`global_id is null`) | `ICTAssociationClient`, `--vision-gated` scanner |
| `GET /api/v1/tracking/gallery` | Query: `since_timestamp=0.0` | `{"count", "identities": [{global_id, last_camera_id, first_seen, last_seen, observation_count, centroid_vector[256]}]}` | `live_worker.py` |
| `POST /api/v1/tracking/search` | `VectorSearchRequest`: `{appearance_vector[256], min_timestamp?, limit=5}` | `{"matches": [{point_id, score, payload}]}` | `ICTAssociationClient` / diagnostics |
| `POST /api/v1/tracking/merge` | `MatchRequest`: `{local_track_id, camera_id, global_id, confidence_score, transition_time_seconds}` | Updates all `(camera_id, local_track_id)` points + Redis; `{"status": "merged", ...}` | `live_worker.py` |
| `POST /api/v1/tracking/anchor` | `IdentityAnchorRequest`: `{student_name, student_roll_no?, camera_id, timestamp, window_seconds=15.0, face_bbox?}` | `{"status": "anchored"\|"no_matching_tracklet", "global_id", "previous_global_id", "updated_points"}` | `classroom_scanner.py` / `attendance_manager.py` |
| `GET /api/v1/tracking/trajectory/{global_id}` | Path: `global_id` | `TrajectoryResponse`: `{global_id, camera_sequence, total_observations, segments}` (`404` if none) | Dashboard Reconstructor, Telegram Bot |
| `GET /api/v1/bot/location/{student_name}` | Path: `student_name` | `BotQueryResponse`: `{student_name, last_known_location, timestamp, status}` (`404` if absent) | Dashboard Bot, Telegram Bot |
| `GET /api/v1/bot/live` | — | `{"active_count", "locations": [...]}` | Dashboard Presence Feed & Topology Map |
| `POST /api/v1/demo/simulate` | Optional `DemoSimulateRequest`: `{student_name="Arjun", roll_number="1BY24A9999"}` | `{"status": "simulation_started", "student_name"}` (5s walk to `Cam_03_Elevator`) | Dashboard "Run Live Demo" button |

---

## 4. Algorithmic Methodology & Implementation ("How It Is Being Done")

### 4.1 Stage 1 — Edge Detection, Tracking & Re-ID (`modules/vision`)
1. **Detection & ByteTrack (`yolo_infer.py`, `bytetrack_impl.py`):** Resizes frames to `[640, 640]` (`camera_config.yaml`), invokes `YOLO("yolov8n.pt").track(persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.5, iou=0.45, imgsz=640, quantize="fp16" if CUDA else None)` inside `torch.inference_mode()`. Extracts integer `track_id`, `[x1, y1, x2, y2]` bounding box, and `conf`.
2. **Ingestion Throttling & Synchronized Clock (`main_pipeline.py`):** Default config sets `frame_skip=3` (`reid_interval=10`; live runner sets `frame_skip=2`, `reid_interval=5`). Video files use `cap.grab()` on skipped frames. When `--base-timestamp` is provided, timestamps are computed deterministically as `base_timestamp + (frame_idx / video_fps)`. Non-headless execution renders a resizable `960x540` window (`cv2.WINDOW_NORMAL`) with bounding boxes and a live FPS/UTC HUD banner.
3. **Deterministic 512→256 OSNet Extraction (`osnet_infer.py`):**
   - Person crops (`>= 10x10` px) are converted `BGR→RGB`, resized to `(256, 128)`, and ImageNet-normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   - `osnet_x1_0` outputs a `512-D` backbone vector (executed in `float16` on CUDA when `use_fp16=True`).
   - **FP16 Precision Fix:** Backbone features are cast back to `float32` (`features_512.float()`) prior to projection through `nn.Linear(512, 256, bias=False)` initialized once with `torch.manual_seed(42)` + `nn.init.orthogonal_` and persisted in `weights/osnet_proj_512_256.pt`.
   - Vectors are L2-normalized (`F.normalize(..., p=2, dim=1)`), validated finite of shape `(256,)`, and queued asynchronously via a single-worker `ThreadPoolExecutor` (`api_client.py`) using `VisionTrackingClient` to preserve chronological frame order.

### 4.2 Stage 2 — Spatio-Temporal Inter-Camera Tracking (`modules/ict` & `config/topology.json`)
1. **Canonical Camera Network (`topology.json`, `loader.py`, `topology_graph.py`):**
   - **`Cam_01_Classroom`** (`role: classroom_entrance_and_attendance`, `(0,0)`): aliases `["Cam_1_Classroom", "cam_1_classroom", "Cam_01_Classroom_Entrance", "Cam_01_Entrance", "classroom_entrance", "Sir_MV_Block"]` → `Cam_02_Corridor` (`[10.0, 360.0]s`), `Cam_03_Elevator` (`[15.0, 480.0]s`).
   - **`Cam_02_Corridor`** (`role: corridor_transit`, `(35,0)`): aliases `["Cam_2_Corridor", "cam_2_corridor", "BSN_Block"]` → `Cam_01_Classroom` (`[10.0, 360.0]s`), `Cam_03_Elevator` (`[10.0, 360.0]s`).
   - **`Cam_03_Elevator`** (`role: elevator_destination`, `(35,28)`): aliases `["Cam_3_Elevator", "Cam_03_Elevator", "cam_3_elevator", "Cam_03_Cafeteria", "CV_Raman_Block"]` → `Cam_02_Corridor` (`[10.0, 360.0]s`), `Cam_01_Classroom` (`[15.0, 480.0]s`).
   - Same-camera re-entry self-loop defaults to `[0.0, 15.0]s` (`same_camera_reentry_seconds=15.0`).
2. **Wave Aggregation & Bipartite Cost Formulation (`live_worker.py`, `score_matrix.py`):**
   - Unassociated Qdrant points are grouped by `(resolve_camera_id(camera_id), int(local_track_id))`, computing `start_time`, `end_time`, and L2-normalized centroid vector across frames, then partitioned into chronological camera waves (`wave_window_seconds=2.0`).
   - For each valid directed edge $(c_i, c_j)$ with elapsed transition time $\Delta t = t_{\text{start}} - t_{\text{last\_seen}} \in [t_{\min}, t_{\max}]$:
     $$\text{midpoint} = \frac{t_{\min} + t_{\max}}{2}, \quad \text{half\_window} = \frac{t_{\max} - t_{\min}}{2}$$
     $$\text{temporal\_cost} = \min\!\left(\frac{|\Delta t - \text{midpoint}|}{\text{half\_window}},\, 1.0\right) \quad (\text{or } 0.0 \text{ if } \text{half\_window}=0)$$
     $$\text{visual\_cost} = \frac{1.0 - \text{clip}(\mathbf{e}_{\text{id}} \cdot \mathbf{e}_{\text{track}},\, -1.0,\, 1.0)}{2.0}$$
     $$C_{i,j} = w_v \cdot \text{visual\_cost} + w_t \cdot \text{temporal\_cost}, \quad w_v = 0.7,\; w_t = 0.3$$
   - Transitions outside topology bounds receive `math.inf`; pairs with cosine similarity `< similarity_threshold` (`0.72` in `topology.json`) are gated to `math.inf` inside `run_association_cycle()`.
3. **Hungarian Solver & Provisional ID Allocation (`global_matcher.py`):**
   - `match_tracklets()` augments the $N \times M$ cost matrix into an $(N+M) \times (N+M)$ matrix with `unmatched_cost = max_match_cost = 0.55` (`live_worker.py` `--cost-threshold`) and forbidden cost strictly larger than $\max(C_{\text{finite}}, 2 \cdot \text{unmatched\_cost}, \text{max\_match\_cost}) + \max(1.0, 2 \cdot \text{unmatched\_cost})$.
   - `scipy.optimize.linear_sum_assignment` guarantees optimal 1-to-1 assignments without forcing false matches; unmatched tracks receive monotonic `GID_000001`, `GID_000002`, ... IDs via `GlobalIdAllocator`. Confirmed matches blend centroid vectors weighted by observation counts in-memory across waves.

### 4.3 Stage 3 — Classroom Face Recognition & `face_bbox` Identity Anchoring (`modules/attendance_bot`)
1. **Face Enrolment (`register_students.py`):** Maps folders via `config/student_roster.json`, supports `.jpg/.jpeg/.png/.heic/.heif` (decoding `.heic` via `pillow_heif` + `ImageOps.exif_transpose()`, downscaling `max_dim=1280` in memory without modifying originals), runs `DeepFace.represent(..., model_name="Facenet512", detector_backend="retinaface", enforce_detection=True, align=True, normalization="base")`, saves raw JSON, and syncs L2-normalized `512-D` vectors + Postgres `students` records via `BackendEmbeddingSync`.
2. **Vision-Gated 1080p Scanner (`classroom_scanner.py`):**
   - In `--vision-gated` mode, queries `GET /api/v1/tracking/unassociated` for active timestamps on `Cam_01_Classroom`, merges into `[t-1.0s, t+1.0s]` windows sampled every `0.75s`, and reads 1080p-capped frames (`max_dim=1920`).
   - Searches Qdrant `face_embeddings` (`limit=10`, `RECOGNITION_THRESHOLD=0.70`, `AMBIGUITY_MARGIN=0.05`, `MIN_FACE_CONFIDENCE=0.50`, `MAX_FULL_FRAME_COVERAGE=0.95`), scaling each face box from scanner frame resolution to Vision's `[640, 640]` space.
3. **Cooldown & Spatial+Temporal Anchoring (`attendance_manager.py`, `tracking.py`):**
   - `AttendanceManager` enforces thread-safe `TTLCache` (`ATTENDANCE_COOLDOWN_SECONDS=300` runtime / `3600` default constant) + `_in_flight_students` reservation lock, with optional `GSHEET_ENABLED=false`.
   - `POST /api/v1/tracking/anchor` searches `appearance_embeddings` at `camera_id` within `timestamp ± window_seconds` (`15.0s`) for candidates with `global_id is None` or `GID_*`. When `face_bbox` (`[fx1, fy1, fx2, fy2]`) is supplied, candidates are ranked by:
     1. Face center $(cx, cy) = \big(\frac{fx_1+fx_2}{2}, \frac{fy_1+fy_2}{2}\big)$ containment inside candidate person `bbox` (`0` if inside else `1`),
     2. Negated Intersection-over-Face-Area $-\text{round}(\text{inter\_area}/\text{face\_area}, 6)$,
     3. Temporal proximity $|t_{\text{point}} - t_{\text{query}}|$.
   - All Qdrant points sharing the winning provisional `old_gid` across cameras are relabeled to `student_name`, the old `live_location:<old_gid>` Redis key is deleted, and `live_location:<student_name>` is updated with `roll_number`. Repeated detections of the same student during attendance cooldown still retry anchoring via `_ensure_anchored_after_skip()` until `"anchored"` succeeds.

### 4.4 Stage 4 — Offline Dashboard & Telegram NLP Bot
- **Live Dashboard (`app/static/{dashboard.html,dashboard.js,styles.css}`):** Zero external CDN dependencies. Polls `/health`, `/api/v1/bot/live`, `/api/v1/attendance/logs?limit=100`, `/api/v1/attendance/students`, and `/api/v1/tracking/unassociated?limit=100` every `3000 ms` via `Promise.allSettled`. Includes SVG 3-camera topology map (`Cam_01_Classroom` → `Cam_02_Corridor` → `Cam_03_Elevator`), **Named students only** toggle (`/^GID_/i` filter, default ON, showing `X named · Y anonymous` counts), trajectory reconstructor, client-side NLP lookup widget, and CSV export (`mcmt_attendance_logs.csv`).
- **Telegram NLP Bot (`nlp_parser.py`, `main_bot.py`):** Rule-based regex parser (with optional `NLP_USE_LLM=false` LangChain `ChatOpenAI` fallback) handles `locate_person`, `campus_presence` (`/live`), and `trajectory` intents, strips generic filler tokens, redacts `TELEGRAM_BOT_TOKEN` in logs, and enforces `TELEGRAM_ALLOWED_USER_IDS` when configured.

### 4.5 End-to-End Student Sequence Diagram

```mermaid
sequenceDiagram
    participant C1 as Cam_01_Classroom Vision
    participant FS as Classroom Face Scanner
    participant API as FastAPI + Qdrant/PG/Redis
    participant ICT as Live ICT Worker
    participant C23 as Cam_02 & Cam_03 Vision
    participant UI as Dashboard / Telegram Bot

    C1->>API: POST /tracking/update (local_track_id, 256-D OSNet, bbox, T1+t)
    FS->>API: POST /attendance/face/search (512-D Facenet512, thresh=0.70)
    API-->>FS: Matched Student + Roll No
    FS->>API: POST /attendance/mark (PostgreSQL attendance + Redis live_location)
    FS->>API: POST /tracking/anchor (face_bbox in 640x640, T1+t)
    API-->>FS: Relabels tracklet GID_* / None -> Student Name in Qdrant & Redis
    C23->>API: POST /tracking/update (Corridor T2+t, Elevator T3+t)
    ICT->>API: GET /tracking/unassociated & /tracking/gallery
    ICT->>API: POST /tracking/merge (Hungarian cosine >= 0.72, cost <= 0.55)
    API->>API: 5s Background Flusher upserts Redis -> PostgreSQL live_locations
    UI->>API: GET /bot/location/{name} & GET /tracking/trajectory/{name}
    API-->>UI: Cam_03_Elevator & [Cam_01_Classroom -> Cam_02_Corridor -> Cam_03_Elevator]
```

---

## 5. Custom Multi-Camera Campus Dataset Specifications

### 5.1 Face Enrollment Dataset (`C:\projects\mcmt\data\Face_Data` + `config/student_roster.json`)
| Folder Name | Mapped Student Name | Mapped Roll Number (`student_roster.json`) | Disk Photos & Format | Sample Resolution | Enrolled 512-D Embeddings (`registered_embeddings.json`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Tejas_Data` | `Tejas` | `1BY24A1175` | `33` `.heic` | `3072x4096` | `33` (`512-D`) |
| `Abhishek_Data` | `Abhishek` | `1BY24AI003` | `28` `.heic` | `3072x4096` | `28` (`512-D`) |
| `Vinuthna_Data` | `Vinuthna` | `1BY24AI188` | `26` `.heic` | `3072x4096` | `26` (`512-D`) |
| `KE_Kavya_Data` | `Kavya` | `1BY24AI061` | `30` `.heic` | `3072x4096` | `29` (`512-D`) |
| **Total** | **4 Students** | — | **`117` `.heic` photos** | `3072x4096` | **`116` valid `512-D` embeddings** |

*(Note: Roster USNs for Abhishek, Vinuthna, and Kavya reflect the latest edited `config/student_roster.json` on disk; earlier test fixtures/scripts used prior roll strings.)*

### 5.2 Multi-Camera Campus Videos (`C:\projects\mcmt\data\video_tapes` & `logs/cache/`)
| Canonical Camera | Source Clip | Raw Size (Bytes) | Codec / FourCC | Raw Res & FPS | Raw Frames & Duration | Cached Proxy (`logs/cache/`, `1280x720` `mp4v`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Cam_01_Classroom`** | `Cam_1_Classroom.MOV` | `2,097,738,112` | `hevc` | `3840x2160` @ `59.92 fps` | `12,025` frames (`200.67s`) | `Cam_01_Classroom.mp4`: `2,405` frames @ `11.985 fps` (`200.67s`, `173,427,330` B) |
| **`Cam_02_Corridor`** | `Cam_2_Corridor.MOV` | `1,350,852,549` | `hevc` | `3840x2160` @ `59.97 fps` | `12,118` frames (`202.06s`) | `Cam_02_Corridor.mp4`: `2,424` frames @ `11.994 fps` (`202.10s`, `150,686,057` B) |
| **`Cam_03_Elevator`** | `Cam_3_Elevator.MOV` | `622,859,849` | `hevc` | `3840x2160` @ `29.99 fps` | `6,075` frames (`202.58s`) | `Cam_03_Elevator.mp4`: `2,025` frames @ `9.996 fps` (`202.58s`, `116,619,330` B) |

---

## 6. Testing Methodology & Empirical Results

### 6.1 Table A — Automated Unit & Component Test Summary (Executed Read-Only at Extraction)
| Suite Path & Python Env | Test Count | Subtests | Passed / Failed / Skipped | Elapsed Time | Scope Verified |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `modules/ict/tests` (`.venv-vision`, `pytest -q`) | `61` | `47` | `61 passed / 0 failed / 0 skipped` (`14` TorchScript ONNX export warnings) | `13.92s` | `CampusTopology` graph validation, cost matrix visual/temporal normalization, Hungarian assignment & `GlobalIdAllocator`, mock networking API & schema sync, ONNX export & validation, ORT/PyTorch synthetic benchmark |
| `modules/attendance_bot/tests` (`.venv-bot` CPU-only, `pytest -q`) | `273` | — | `273 passed / 0 failed / 0 skipped` | `56.48s` | `APIAdapter` (`73`), `nlp_parser` (`48`), `classroom_scanner` (`37`), `attendance_manager` TTL & concurrency (`35`), `run_services` CLI (`26`), `main_bot` (`24`), `register_students` (`23`), mocked `e2e_pipeline` (`4`), `synthetic_fixtures` (`3`) |
| **Combined Automated Unit/Component Total** | **`334`** | **`47`** | **`334 / 334 passed`** | **`70.40s`** | Mocked hardware/API isolation; validates logic, schemas, error handling, concurrency, and token redaction |

**Persisted Synthetic ONNX Optimization Benchmark (`modules/ict/artifacts/optimization/optimization_summary.json`, batch size `32`, `30` runs, `5` warmups):**
- PyTorch CPU avg latency: `0.006343 ms` (`5,044,905` samples/s)
- ONNX Runtime `CPUExecutionProvider` avg latency: `0.004418 ms` (`7,243,042` samples/s); `max_absolute_difference = 8.57e-8 <= atol 1e-5` (Opset `18`, `1,465` B).

### 6.2 Table B — Integration Verification Scripts & Observed Metrics
| Check / Script | Verification Scope & Exact Assertions | Extraction-Time Measurement Status |
| :--- | :--- | :--- |
| **OSNet Cross-Instance Determinism** (`modules/vision/src/extractors/osnet_infer.py`) | Two independent `OSNetExtractor(device='cpu', use_fp16=False)` instances on `(256, 128, 3)` crop: checks `len == 256`, L2 norm, and cosine similarity | **Freshly Verified:** `osnet_len = 256`, `norm = 1.0`, `cos_same = 1.0` |
| **Multi-Person Zero-Swap Stitching & Negative Spatial-Temporal Gate** (`scripts/verify_phase3_ict.py`) | Scenario A: Two orthogonal synthetic 256-D tracks across 3 cameras (`dt=25s, 40s`) assert distinct `GID_*` and 3-camera sequences; Scenario B: Identical vector `Cam_01→Cam_03` at `dt=2.0s` rejected (receives separate `GID_*`); Scenario C: `/unassociated` drained (`count=0`) | `[DOCKER STOPPED AT EXTRACTION TIME]` *(not re-executed without live Docker stack)* |
| **Face Sync, Cooldown, `GID_*` Anchoring & Bot Formatting** (`scripts/verify_phase4_attendance_bot.py`) | Scenario A: `Meera` (`1BY24A8888`) 512-D Qdrant face search + `classroom_entrance`→`Cam_01_Classroom` mark + TTL cooldown block (`+1` log only); Scenario B: ICT `GID_*` promoted via `/tracking/anchor` to `Meera` across 3 cameras; Scenario C: `main_bot` location, trajectory, and 404 lookup | `[DOCKER STOPPED AT EXTRACTION TIME]` |
| **Master Cross-Module Dry Run** (`scripts/verify_full_integration.py`) | Checks `/health` + `/dashboard` assets HTTP 200, real `OSNetExtractor` 256-D push, ICT provisional `GID_*`, `.venv-bot` `Rohan` (`1BY24A7777`) attendance + `/anchor`, 3-camera stitch, 6.5s wait + `psql` Postgres persistence check, `main_bot` formatting, and zero `422`/`500`/tracebacks in `api` logs | `[DOCKER STOPPED AT EXTRACTION TIME]` |
| **E2E API Client Simulation** (`scripts/simulate_e2e.py`) | Validates `AttendanceBotClient`, `VisionTrackingClient`, and `ICTAssociationClient` 7-step flow for `Arjun` (`1BY24A9999`) | `[DOCKER STOPPED AT EXTRACTION TIME]` |
| **Live ICT Worker Poll Log** (`logs/ict_worker.log`) | Records live HTTP `200 OK` polling cycles to `GET http://localhost:8001/api/v1/tracking/unassociated` (`2026-12-09 16:04:53` & `18:22:05`) | Observed on disk in `logs/ict_worker.log` (`0` errors) |

### 6.3 Table C — Real Dataset End-to-End Performance Table
*(Note: No persistent log of live video run scores is stored in `logs/`; Docker was stopped at extraction time, and Kavya's 30 `.heic` photos were enrolled in `registered_embeddings.json` after commit `9117e14`.)*

| Student | Roll Number (`student_roster.json`) | Enrolled 512-D Embeddings (`registered_embeddings.json`) | Classroom Recognition Confidence (`Cam_1_Classroom.MOV`) | Anchored `local_track_id`(s) | Reconstructed Camera Sequence | Total Observations | Cross-Cam OSNet Cosine (`Cam1→2`, `Cam2→3`) | Transition `dt` & ICT Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tejas` | `1BY24A1175` | `33` (`512-D`) | `[DOCKER STOPPED AT EXTRACTION TIME]` / `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` |
| `Abhishek` | `1BY24AI003` | `28` (`512-D`) | `[DOCKER STOPPED AT EXTRACTION TIME]` / `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` |
| `Vinuthna` | `1BY24AI188` | `26` (`512-D`) | `[DOCKER STOPPED AT EXTRACTION TIME]` / `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` |
| `Kavya` | `1BY24AI061` | `29` (`512-D`) | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` | `[NOT MEASURED]` |

### 6.4 Table D — Storage, Persistence & Empirical Threshold Calibration
**Storage Counts at Extraction Time:**
- PostgreSQL (`students`, `attendance`, `live_locations`): `[DOCKER STOPPED AT EXTRACTION TIME]`
- Qdrant (`appearance_embeddings`, `face_embeddings`): `[DOCKER STOPPED AT EXTRACTION TIME]`
- Redis (`live_location:*`): `[DOCKER STOPPED AT EXTRACTION TIME]` (Local file state: `modules/attendance_bot/data/registered_embeddings.json` holds `116` validated `512-D` face embeddings across `4` students.)

**Calibrated System Thresholds & Empirical Rationale (Verified in `config/topology.json`, `live_worker.py`, `.env.example`, `attendance_manager.py`):**
| Parameter | Value | Config Location | Empirical / Architectural Rationale |
| :--- | :---: | :--- | :--- |
| `appearance.similarity_threshold` | `0.72` | `config/topology.json` (tuned from initial `0.75` in commit `9117e14`) | Real cross-camera lighting & viewpoint shifts between classroom, corridor, and elevator lowered valid OSNet cosine similarity below `0.75`; `0.72` restores true cross-camera stitching while rejecting unrelated people. |
| `--cost-threshold` (`max_match_cost`) | `0.55` | `modules/ict/live_worker.py` (tuned from initial `0.45` in `9117e14`) | Prevents legitimate long cross-camera transitions near the upper edge window (with higher temporal penalty `0.3 * temporal_cost`) from exceeding the Hungarian assignment cost cutoff. |
| `min_transition_sec` / `max_transition_sec` | `10.0s` / `360.0s` (`15.0s` / `480.0s` direct `Cam_01↔Cam_03`) | `config/topology.json` (tuned from `120.0s`/`180.0s` in `9117e14`) | Each `.MOV` clip spans ~`200.7–202.6s`; subjects exiting early in `Cam_01` and entering mid/late `Cam_02`/`Cam_03` exhibit observed `dt` up to ~`180–290s`, requiring a `360s` adjacent window while still rejecting `2s` teleport jumps (`min=10.0s`). |
| `face.similarity_threshold` & `ambiguity_margin` | `0.70` / `0.05` | `config/topology.json`, `classroom_scanner.py`, `.env.example` | Lowered from code baseline `0.85` to `Facenet512`'s practical cosine operating threshold (`0.70`), paired with a `0.05` margin between top-1 and top-2 distinct students to prevent misidentification. |
| `ATTENDANCE_COOLDOWN_SECONDS` | `300` | `.env.example`, `run_live_dataset.ps1` | Suppresses duplicate PostgreSQL attendance rows across consecutive video frames (`TTLCache`) while `ClassroomScanner._ensure_anchored_after_skip()` still retries tracklet anchoring if needed. |

---

## 7. Key Engineering Challenges & Solutions

| Challenge / Failure Mode | Root Cause | Implemented Engineering Fix |
| :--- | :--- | :--- |
| **PyTorch CUDA vs. TensorFlow Dependency Hell** | `torch==2.14.1+cu130` (`vision`) and `tensorflow==2.21.0` + `python-telegram-bot==22.8` (`httpx<0.29`) collide on dependencies and cuDNN libraries | Isolated host execution into two Windows venvs: `.venv-vision` and `.venv-bot` (`README.md`, `INTEGRATION_AUDIT.md`). |
| **GPU 6 GB VRAM Contention** | TensorFlow pre-allocates GPU VRAM by default, risking OOM alongside concurrent `YOLOv8` + `OSNet` streams | Forced `CUDA_VISIBLE_DEVICES=-1` and `TF_USE_LEGACY_KERAS=1` across `attendance_bot` entrypoints; ran ICT Hungarian matching & Docker containers on CPU; switched Vision default to `yolov8n.pt` + FP16. |
| **FP16 Precision Drift & Ultralytics Argument Compatibility** | Projecting OSNet in `float16` degrades cosine precision, and `ultralytics 8.4.173` exposes `quantize` (`has_quantize=True`, `has_half=False`) | Kept `osnet_infer.py` `512→256` orthogonal `Linear` layer in `float32` (`features_512.float()` before projection & L2 norm) and wrapped `yolo_infer.py` in `torch.inference_mode()` with `quantize="fp16"` (`7ddd521`). |
| **Non-Deterministic `OSNet` Projection Matrix** | Random linear weights on each process start prevent comparing embeddings across camera processes or restarts | Seeded orthogonal init (`torch.manual_seed(42)`) saved/loaded deterministically from `weights/osnet_proj_512_256.pt` (`osnet_infer.py:73-87`). |
| **4 Divergent Camera Naming Schemes** | Vision (`Cam_01_Classroom_Entrance`), ICT (`Sir_MV_Block`), Attendance (`classroom_entrance`), and filenames (`Cam_1_Classroom.MOV`, `Cam_3_Elevator.MOV`) diverged | Created single source of truth `config/topology.json` + `config/loader.py` `resolve_camera_id()` called at ingress/adapters across all modules. |
| **HTTP `422 Unprocessable Entity` on Attendance & Port `8000` Collisions** | Teammate modules posted `{student_name, timestamp: ISO, ...}` to port `8000` while FastAPI listens on `8001` expecting `AttendanceRequest` (`student_roll_no`, Unix `float` timestamp) | Aligned all defaults to `http://localhost:8001`, mapped folders via `config/student_roster.json`, and updated `attendance_manager.py` + `api_adapter.py` to resolve `student_roll_no` and emit Unix timestamps (`593adc8`). |
| **4K HEVC `.MOV` Decoding Latency & Small Distant Faces** | Direct `3840x2160` HEVC decoding at `60 fps` takes minutes per pass, yet downscaling `Cam_01` to `720p` shrinks distant student faces | Built `prepare_video_cache.py` to cache duration-preserving `720p` `mp4v` proxies in `logs/cache/` for Vision, while `classroom_scanner.py --vision-gated` queries active Vision timestamps from `/unassociated` to scan only person-bearing frames at `1080p` (`max_dim=1920`). |
| **Multi-Person Classroom Track Collisions** | Timestamp-only anchoring can assign a student's name to the wrong bystander when multiple students appear together | Added optional `face_bbox` to `IdentityAnchorRequest` (`POST /api/v1/tracking/anchor`), scaling face boxes into Vision `[640, 640]` coordinates and prioritizing face-center containment & Intersection-over-Face-Area before timestamp delta. |
| **iPhone `.heic` Photo Failures & Empty Roster Profiles** | DeepFace/OpenCV cannot open raw `.heic` files natively, and `os` EXIF rotation can flip portrait photos | Installed `pillow-heif==1.9.0`, decoded `.heic/.heif` via `ImageOps.exif_transpose()` in memory (`max_dim=1280` RGB→BGR ndarray), and pre-seeded all `student_roster.json` rows in PostgreSQL. |
| **Anonymous `GID_*` Clutter During Guide Demos** | Unanchored background/bystander `GID_*` tracks crowd the live topology view | Added offline **Named students only** toggle (`/^GID_/i` filter, default ON) with live `X named · Y anonymous` counter in `dashboard.html`/`dashboard.js` (`7ddd521`), plus safety guard in `run_live_dataset.ps1` preventing `-ResetData -SkipRegister`. |
