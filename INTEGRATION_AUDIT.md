# MCMT Integration Audit & Phase 2–4 Execution Plan

**Branch:** `integration`  
**Docker Compose Project Name:** `mcmt` (`docker-compose.yml`, isolated ports `8001` / `5433` / `6333` / `6380`)  
**Unified Config Source of Truth:** [`config/topology.json`](config/topology.json) + [`config/loader.py`](config/loader.py)

---

## 1. Repository Tree Summary

### `modules/vision` (Dev 2 — Kavya: Edge Detection, ByteTrack & OSNet Re-ID)
- `main_pipeline.py`: CLI entrypoint (`--camera-id`, `--source`, `--backend-url`, `--no-gui`), reads `config/camera_config.yaml`, captures OpenCV frames, runs YOLOv8 + ByteTrack + OSNet-256D, dispatches async HTTP updates.
- `src/detectors/yolo_infer.py`: `PersonDetector` wrapping `ultralytics.YOLO(...).track(..., tracker="bytetrack.yaml", classes=[0])`.
- `src/trackers/bytetrack_impl.py`: `ByteTrackTracker.parse_tracks()` returning `{"track_id": int, "bbox": [x1, y1, x2, y2], "conf": float}`.
- `src/extractors/osnet_infer.py`: `OSNetExtractor` using `torchreid` (`osnet_x1_0`, `pretrained=True`) + deterministic `nn.Linear(512, 256, bias=False)` (`torch.manual_seed(42)`, orthogonal init) + L2 normalization -> **256-D float list**.
- `src/networking/api_client.py`: `BackendClient` (`requests.Session` + `ThreadPoolExecutor`) posting `TrackletPayload` to `POST /api/v1/tracking/update`.
- `export_models_onnx.py`: `OSNet256ExportWrapper` + `export_yolo()` / `export_osnet()` to `weights/*.onnx` (Opset 17).
- `config/camera_config.yaml` & `weights/.gitkeep`: Camera defaults and empty weights placeholder directory.
- `mock_backend.py`, `test_contract.py`, `requirements.txt`.

### `modules/ict` (Dev 4 — Abhishek: Cross-Camera Association & Optimization)
- `src/association/topology_graph.py`: `CampusTopology.from_json()` loading directed NetworkX graph with `[min_transition_seconds, max_transition_seconds]` bounds.
- `src/association/score_matrix.py`: `ActiveIdentity`, `LocalTracklet`, `compute_cost_matrix()` (0.7 normalized cosine distance + 0.3 temporal midpoint distance; dimension-agnostic, L2-normalizes vectors internally).
- `src/association/global_matcher.py`: `match_tracklets()` (SciPy `linear_sum_assignment` with `max_match_cost=0.75`) and `GlobalIdAllocator` (`GID_XXXXXX`).
- `src/networking/`: `schemas.py`, `api_client.py`, `state_sync.py`, `mock_backend.py` — currently wired to provisional `/v1/synthetic/association-batches` mock transport rather than FastAPI `/api/v1/tracking/*`.
- `src/optimization/`: `synthetic_model.py`, `model_export.py`, `onnx_validation.py`, `benchmark.py`, `build_engine.py` (safe capability checker / non-building TensorRT placeholder).
- `src/demo/`: `synthetic_demo.py`, `synthetic_network_demo.py`, `optimization_demo.py`.
- `config/campus_topology.json`, `artifacts/optimization/optimization_summary.json`, `requirements.txt`.

### `modules/attendance_bot` (Dev 3 — Vinuthna: Face Attendance & Telegram NLP Bot)
- `run_services.py`: Unified CLI launcher (`--register`, `--scanner`, `--bot`, `--all`).
- `src/face_reid/register_students.py`: Reads `src/face_reid/students/<name>/*.jpg`, runs `DeepFace.represent(..., model_name="Facenet512", detector_backend="retinaface", align=True, normalization="base")`, saves **512-D** lists to `data/registered_embeddings.json`, exposes `EmbeddingSyncBackend` protocol hook.
- `src/face_reid/classroom_scanner.py`: `EmbeddingStore` (loads & L2-normalizes JSON), `FaceRecognizer` (`RECOGNITION_THRESHOLD=0.85` code default / `0.70` in `.env.example`, `AMBIGUITY_MARGIN=0.05`, `MIN_FACE_CONFIDENCE=0.50`), `ClassroomScanner` calling `AttendanceManager.mark_attendance()`.
- `src/logic/attendance_manager.py`: Thread-safe `TTLCache(ttl=3600)` + `_in_flight_students` lock + `GoogleSheetsAttendance` (`gspread`) + `AttendanceBackendClient` (`httpx.post` to `/api/v1/attendance/mark`).
- `src/bot/nlp_parser.py`: `parse_query()` with rule-based extraction + optional `langchain_openai` (`NLP_USE_LLM=false` default).
- `src/bot/main_bot.py`: Async `python-telegram-bot` (`22.8`) polling with `TELEGRAM_ALLOWED_USER_IDS` allowlist, calling `api_adapter.get_student_location()`.
- `src/networking/api_adapter.py`: Async `httpx.AsyncClient` calling `GET /health`, `POST /api/v1/attendance/mark`, `GET /api/v1/bot/location/{student_name}`.
- `test_gsheet.py`, `requirements.txt`, `.env.example`, `docs/TEJAS_HANDOVER.md`, `docs/TEJAS_API_CONTRACT_REQUEST.md`.

---

## 2. Contract & Vector Mismatch Matrix

| Component / Field | Backend Expected (`app/`, `clients/`) | Module Actual | Required Fix (Phase 2 / 3 / 4) |
| :--- | :--- | :--- | :--- |
| **Appearance Vector Size & Metric** | `appearance_embeddings`: **256-D COSINE** (`app/qdrant/client.py`, `TrackletPayload`) | **Vision**: `OSNetExtractor` projects `osnet_x1_0` 512-D → **256-D L2-normalized** (`osnet_infer.py:32-72`).<br>**ICT**: `compute_cost_matrix` is dimension-agnostic (`score_matrix.py:128`), demos use 3-D toy vectors. | **Aligned in Vision (256-D L2)**. In Phase 2, cache/verify `osnet_x1_0` projector stability across restarts. In Phase 3, feed real 256-D Qdrant vectors into ICT `score_matrix.py`. |
| **Face Vector Size & Storage** | `face_embeddings`: **512-D COSINE** (`FaceRegisterRequest`, `FaceSearchRequest`) | **Attendance**: `Facenet512` + `retinaface` outputs **512-D** (`register_students.py:66-71`), saved only to local JSON (not L2-normalized on save; scanner normalizes on load) without `roll_number`. | **Aligned in Dim (512-D)**. In Phase 4, add `roll_number` metadata mapping, L2-normalize on registration, and implement `EmbeddingSyncBackend` calling `POST /api/v1/attendance/register` + `/face/register` (plus optional Qdrant `/face/search`). |
| **Backend Base URL / Port** | `http://localhost:8001` (`docker-compose.yml` maps `8001:8000`) | **Vision**: `http://localhost:8000` (`camera_config.yaml:18`, `main_pipeline.py:56`, `api_client.py:9`).<br>**Attendance/Bot**: `http://localhost:8000` (`.env.example:17-18`, `attendance_manager.py:127`, `api_adapter.py:47`). | **Mismatch (Port 8000 vs 8001)**. Point all modules to `MCMT_API_URL` / `http://localhost:8001` via shared `.env` and `config/loader.py`. |
| **Bounding Box Format** | `[x1, y1, x2, y2]` (`List[int]`, len=4) | **Vision**: `[int(x1), int(y1), int(x2), int(y2)]` (`bytetrack_impl.py:42`). | **Aligned** — no schema change required. |
| **Tracklet Timestamp Format** | Unix UTC `float` (`TrackletPayload.timestamp`) | **Vision**: `time.time()` (`float`) (`main_pipeline.py:101`).<br>**ICT**: `float` Unix seconds (`score_matrix.py:35`). | **Aligned** — no schema change required. |
| **`local_track_id` Type** | `int` (`TrackletPayload`, `MatchRequest`) | **Vision**: `int` (`bytetrack_impl.py:41`).<br>**ICT**: `str` (`LocalTracklet.tracklet_id`, e.g. `"SYNTH_T1"`). | **Mismatch in ICT**. In Phase 3 worker, map Qdrant `(camera_id, local_track_id: int)` ↔ ICT `f"{camera_id}:{local_track_id}"` and parse back to `int` for `POST /api/v1/tracking/merge`. |
| **ICT Backend Endpoints & Payload** | `GET /api/v1/tracking/unassociated`<br>`POST /api/v1/tracking/search`<br>`POST /api/v1/tracking/merge` (`MatchRequest`: `local_track_id`, `camera_id`, `global_id`, `confidence_score`, `transition_time_seconds`) | **ICT**: `api_client.py:17` posts `AssociationBatchRequest` (`SYNTH_*`, `GID_*`, `mock-*`) to `/v1/synthetic/association-batches`. | **Mismatch (Mock vs Live)**. In Phase 3, build a live ICT worker/adapter using `clients/dev4_ict_client.py` (`ICTAssociationClient`) + `CampusTopology` + `compute_cost_matrix` + `match_tracklets`. |
| **Attendance Mark Endpoint Payload** | `AttendanceRequest`: `{student_roll_no: str, camera_id: str, confidence_score: float, timestamp: float}` (`POST /api/v1/attendance/mark`) | **Attendance Manager** (`attendance_manager.py:413`): `{student_name, confidence, timestamp (ISO str), camera_id}`.<br>**API Adapter** (`api_adapter.py:302`): `{student_name, status: "PRESENT", confidence, camera_id, timestamp, user_id?}`. | **Critical Mismatch (422 Unprocessable Entity)**. In Phase 4, align `attendance_manager.py` / `api_adapter.py` to send `student_roll_no` (resolved via name→roll map or `/attendance/students`), `confidence_score`, `camera_id`, and `float` Unix `timestamp` (or support name resolution cleanly). |
| **Bot Location Lookup (`GET /api/v1/bot/location/{student_name}`)** | Returns `BotQueryResponse`: `{student_name, last_known_location, timestamp, status}` (or HTTP `404`) | **Bot** (`main_bot.py:136-150`): Accepts `location` / `last_known_location` / `camera_location` / `camera_id` and `timestamp` / `last_seen` / `updated_at`; treats `404` as `None`. | **Aligned** — only requires updating `API_BASE_URL` to `http://localhost:8001`. |
| **Canonical Camera IDs** | `Cam_01_Classroom`, `Cam_02_Corridor`, `Cam_03_Cafeteria` (`dashboard.js`, `demo.py`) | **Vision**: `Cam_01_Classroom_Entrance`, `Cam_01_Entrance`.<br>**ICT**: `Sir_MV_Block`, `BSN_Block`, `CV_Raman_Block`.<br>**Attendance**: `classroom_entrance`. | **Mismatch (4 different naming schemes)**. Standardize on `config/topology.json` and call `config.loader.resolve_camera_id()` at module ingress/adapters. |

---

## 3. Canonical Camera & Topology Mapping

Defined in [`config/topology.json`](config/topology.json):

| Canonical ID | Role | Mapped Legacy Aliases | Transition Edges (`min`–`max` sec) |
| :--- | :--- | :--- | :--- |
| **`Cam_01_Classroom`** | Classroom entrance & face attendance | `Cam_01_Classroom_Entrance`, `Cam_01_Entrance`, `classroom_entrance`, `Sir_MV_Block` | → `Cam_02_Corridor` (`5s–120s`)<br>→ `Cam_03_Cafeteria` (`15s–180s`) |
| **`Cam_02_Corridor`** | Corridor transit feed | `BSN_Block` | → `Cam_01_Classroom` (`5s–120s`)<br>→ `Cam_03_Cafeteria` (`5s–120s`) |
| **`Cam_03_Cafeteria`** | Cafeteria destination feed | `CV_Raman_Block` | → `Cam_02_Corridor` (`5s–120s`)<br>→ `Cam_01_Classroom` (`15s–180s`) |

---

## 4. Dependency, Weights & 6 GB VRAM Runtime Plan

### A. Container vs. Host Environment Split
- **Docker Compose (`mcmt` project)**: Keeps `mcmt_fastapi` (`8001`), `mcmt_postgres` (`5433`), `mcmt_qdrant` (`6333`), and `mcmt_redis` (`6380`) isolated in containers.
- **Host ML Workers — Two Isolated Virtual Environments** (strongly recommended over a single venv):
  - **Why split?** `modules/vision` pins `torch==2.14.1` + `torchvision==0.29.1` + `ultralytics==8.4.173` + `torchreid` (git) + `tb-nightly`, whereas `modules/attendance_bot` pins `tensorflow==2.21.0` + `tf_keras==2.21.0` + `deepface==0.0.101` + `retina-face==0.0.18` (verified on Python 3.13). Installing PyTorch + TensorFlow + TensorBoard + `ml_dtypes` in a single Windows venv causes CUDA/cuDNN library conflicts and `protobuf`/`tensorboard` clashes.
  - **`.venv-vision` (Python 3.11/3.12, runs Vision + ICT):**
    ```powershell
    python -m venv .venv-vision
    .\.venv-vision\Scripts\Activate.ps1
    pip install -r modules\vision\requirements.txt
    pip install -r modules\ict\requirements.txt
    ```
    *(Note: `modules/ict` uses `scipy`, `networkx`, `numpy`, `httpx`; `tensorrt` in `modules/ict/requirements.txt` is gated by `platform_system == "Linux"` and skipped cleanly on Windows.)*
  - **`.venv-bot` (Python 3.11–3.13, runs Attendance Scanner + Telegram Bot):**
    ```powershell
    python -m venv .venv-bot
    .\.venv-bot\Scripts\Activate.ps1
    pip install -r modules\attendance_bot\requirements.txt
    ```

### B. Model Weights Inventory
| Module | Expected Model / Weights | Current Disk Status | Behavior |
| :--- | :--- | :--- | :--- |
| **Vision** | `yolov8m.pt` (`camera_config.yaml:9`) or `yolov8n.pt` (`yolo_infer.py:6` / `export_models_onnx.py`) | `modules/vision/weights/` has **only `.gitkeep`** | Auto-downloads via Ultralytics on first run if online; **must pre-download** into `modules/vision/weights/` before offline review. Recommend `yolov8n.pt` (lighter VRAM/FPS for 3 streams) or `yolov8m.pt` if accuracy needed. |
| **Vision** | `osnet_x1_0` (`osnet_infer.py:21`) | `modules/vision/weights/osnet_x1_0.pth` missing; `main_pipeline.py:71` ignores `osnet_weights` and uses `pretrained=True` | `torchreid` downloads ImageNet weights to `~/.cache/torch/checkpoints` on first run via `gdown`; **must warm cache before offline review**. |
| **Attendance** | `Facenet512` + `RetinaFace` (DeepFace) | Downloaded at runtime to `~/.deepface/weights/` | Auto-downloads `.h5` weights on first `--register` / `--scanner` run; **must pre-warm before offline review**. |

### C. 6 GB VRAM GPU Budget (Concurrent Live Demo)
To run **all 3 camera feeds + Face Scanner + ICT + Docker stack** concurrently on a **6 GB VRAM GPU** without OOM:

| Workload | Device / Precision | Est. VRAM | Notes |
| :--- | :--- | :---: | :--- |
| **Docker Stack** (`FastAPI`, `Postgres`, `Qdrant`, `Redis`) | CPU / RAM | 0 MB | Pure CPU containers |
| **Vision YOLOv8n (`Cam_01`, `Cam_02`, `Cam_03`)** | CUDA FP16 (`half=True` / ONNX Runtime) | ~0.9–1.4 GB | Use `yolov8n` (not `yolov8m`) + `frame_skip=3` (or `5`) + `imgsz=640` across 3 feeds; `yolov8m` × 3 FP32 would risk exceeding 3.5 GB. |
| **Vision OSNet `osnet_x1_0` (256-D)** | CUDA FP16 or ONNX Runtime CPU/CUDA (`reid_interval=10`) | ~0.2–0.4 GB | Extracted only once every 10 frames per `local_track_id`; tiny batch=1 footprint. |
| **ICT Association Worker** | CPU (`NumPy` / `SciPy` / `NetworkX`) | 0 MB | Pure CPU graph + Hungarian solver (`<1 ms` per batch). |
| **Attendance Scanner (`RetinaFace` + `Facenet512`)** | **CPU (`CUDA_VISIBLE_DEVICES=-1`)** or `TF_FORCE_GPU_ALLOW_GROWTH=true` | 0 MB (CPU) or ~1.2 GB | **Recommended:** Run TensorFlow/DeepFace on **CPU** (`CUDA_VISIBLE_DEVICES=-1` in `.venv-bot` with `FRAME_SKIP=10` on `Cam_01_Classroom` only) so PyTorch Vision keeps exclusive GPU headroom (~2 GB used / ~4 GB free buffer) and TensorFlow never pre-allocates 100% of 6 GB VRAM! |
| **Telegram NLP Bot (`python-telegram-bot`)** | CPU (`NLP_USE_LLM=false`) | 0 MB | Rule-based NLP parser + async HTTP calls. |

---

## 5. Hardcoded Paths & Missing Secrets Checklist

### Hardcoded `localhost:8000` URLs (Must Change / Override to `8001`)
1. `modules/vision/config/camera_config.yaml:18` → `update_url: "http://localhost:8000/api/v1/tracking/update"`
2. `modules/vision/main_pipeline.py:56` → default fallback `"http://localhost:8000/api/v1/tracking/update"`
3. `modules/vision/src/networking/api_client.py:9` → default `endpoint_url="http://localhost:8000/api/v1/tracking/update"`
4. `modules/vision/mock_backend.py:33-34` → mock server binds port `8000` (local-only test utility)
5. `modules/attendance_bot/.env.example:17-18` → `API_BASE_URL=http://localhost:8000`, `BACKEND_API_URL=http://localhost:8000`
6. `modules/attendance_bot/src/logic/attendance_manager.py:127` → fallback `"http://localhost:8000"`
7. `modules/attendance_bot/src/networking/api_adapter.py:47` → fallback `"http://localhost:8000"`

### CWD-Relative Paths & Config Assumptions
1. `modules/vision/main_pipeline.py:12` → loads `"config/camera_config.yaml"` relative to CWD (must run from `modules/vision/` or resolve via `Path(__file__).resolve().parent`).
2. `modules/vision/config/camera_config.yaml:9,11` → `"weights/yolov8m.pt"` and `"weights/osnet_x1_0.pth"` relative to CWD; `main_pipeline.py:71` does not pass `osnet_weights` to `OSNetExtractor`.
3. `modules/ict/config/campus_topology.json` → defines `Sir_MV_Block`, `BSN_Block`, `CV_Raman_Block` instead of `config/topology.json` canonical IDs.
4. `modules/attendance_bot/run_services.py:34-36` & `classroom_scanner.py:90-94` & `attendance_manager.py:98-107` → expect:
   - `modules/attendance_bot/data/registered_embeddings.json` (**missing** — generated by `--register`)
   - `modules/attendance_bot/src/face_reid/students/<name>/*.jpg` (**missing** — local student photos)
   - `modules/attendance_bot/credentials/gsheet_key.json` (**missing** — `run_services.py:125` refuses `--scanner`/`--all` if absent unless optionalized or provisioned)

### Missing Secrets / Tokens (Do NOT Commit)
- `TELEGRAM_BOT_TOKEN` (required for `modules/attendance_bot` `--bot` / `--all`)
- `TELEGRAM_ALLOWED_USER_IDS` (optional allowlist)
- `GOOGLE_CREDENTIALS_FILE` (`gsheet_key.json` service account for Google Sheets)
- `OPENAI_API_KEY` / `GEMINI_API_KEY` (optional; `NLP_USE_LLM=false` works completely offline without keys)

---

## 6. Ready-to-Execute Checklist for Phases 2–4

### Phase 2 — Vision Pipeline (`modules/vision`)
- [ ] Create `.venv-vision` and install `modules/vision/requirements.txt` + `modules/ict/requirements.txt`.
- [ ] Pre-download `yolov8n.pt` (and/or `yolov8m.pt`) into `modules/vision/weights/` and warm `osnet_x1_0` cache.
- [ ] Update `modules/vision` config/CLI defaults to read `config/topology.json` + `MCMT_API_URL` (`http://localhost:8001/api/v1/tracking/update`) and canonical camera IDs (`Cam_01_Classroom`, `Cam_02_Corridor`, `Cam_03_Cafeteria`).
- [ ] Run `main_pipeline.py` against test video/webcam and verify `POST /api/v1/tracking/update` populates Qdrant `appearance_embeddings`.

### Phase 3 — ICT Global Matching Worker (`modules/ict`)
- [ ] Build a live ICT association loop (`scripts/run_ict_worker.py` or adapter inside `modules/ict`) that:
  - Loads canonical graph + transition bounds from `config/topology.json`.
  - Polls `GET /api/v1/tracking/unassociated` via `clients.ICTAssociationClient`.
  - Converts `(camera_id, local_track_id: int)` ↔ ICT `LocalTracklet(tracklet_id=f"{camera_id}:{local_track_id}", ...)` and maintains `ActiveIdentity` state.
  - Runs `compute_cost_matrix()` + `match_tracklets()` and posts confirmed matches via `POST /api/v1/tracking/merge`.
- [ ] Verify multi-camera tracklets merge cleanly and update Redis + `/dashboard` topology map + `/api/v1/tracking/trajectory/{global_id}`.

### Phase 4 — Face Attendance & Telegram Bot (`modules/attendance_bot`)
- [ ] Create `.venv-bot`, install `modules/attendance_bot/requirements.txt`, and configure `.env` (`API_BASE_URL=http://localhost:8001`, `CAMERA_ID=Cam_01_Classroom`, `CUDA_VISIBLE_DEVICES=-1`, `TELEGRAM_BOT_TOKEN`).
- [ ] Provide student roll-number mapping (e.g., folder `1BY24A1175_Tejas` or JSON manifest) and implement `EmbeddingSyncBackend` to call `POST /api/v1/attendance/register` and `POST /api/v1/attendance/face/register` (512-D L2-normalized vectors).
- [ ] Align `AttendanceBackendClient._build_payload()` and `APIAdapter.mark_attendance()` with backend `AttendanceRequest` (`student_roll_no`, `camera_id`, `confidence_score`, `timestamp` as Unix float).
- [ ] Make `GOOGLE_CREDENTIALS_FILE` optional (or provide `gsheet_key.json`) so `run_services.py --scanner` / `--all` can log directly to FastAPI/PostgreSQL during demos even without Google Sheets credentials.
- [ ] Verify end-to-end: face scan → PostgreSQL `attendance` + Redis `live_location` → Telegram bot `"Where is <name>?"` returns `Cam_01_Classroom` / latest ICT camera.
