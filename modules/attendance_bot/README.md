# Multi-Camera Multi-Target Tracking & Re-Identification System (MCMT)
### Face Recognition, Automated Attendance & NLP Telegram Chatbot Module

---

## 1. Project Overview

This repository contains the **Face Recognition, Classroom Attendance, and Natural-Language Telegram Chatbot** module for the four-member college team project: **Multi-Camera Multi-Target Tracking & Re-Identification System (MCMT)**.

This module handles:
- Enrolling student faces into 512-dimensional FaceNet512 embeddings.
- Detecting and recognizing multiple faces in live classroom camera streams (webcam or RTSP).
- Recording duplicate-free attendance to Google Sheets and notifying the central FastAPI backend.
- Parsing natural-language student-location queries and serving last-known campus locations through a Telegram bot.

> **Repository Visibility Recommendation:** Keep this GitHub repository **Private** initially until final academic evaluation and team integration are complete.

---

## 2. Problem Statement

Manual classroom attendance is slow, error-prone, and difficult to audit across large campuses. Likewise, locating a student's last known campus area typically requires manual checks across disconnected camera feeds. An automated, modular system is needed to:
1. Reliably verify registered students entering a classroom without recording duplicate attendance entries.
2. Allow authorized staff to query a student's last known camera-based location in plain English via Telegram.
3. Integrate cleanly with multi-camera tracking, cross-camera association, and a central backend maintained by teammates.

---

## 3. Project Objectives

- Generate validated 512-dimensional `Facenet512` embeddings using `RetinaFace` with consistent alignment (`align=True`) and normalization (`normalization="base"`).
- Perform independent multi-face detection and cosine-similarity matching with configurable recognition thresholds, low-confidence filtering, full-frame fallback rejection, and ambiguity-margin protection.
- Prevent duplicate attendance entries within a configurable cooldown window (default `3600` seconds) safely under concurrent detections.
- Persist attendance to Google Sheets and forward events to the central FastAPI backend with timeout and retry handling.
- Parse natural-language location queries without requiring a paid LLM API key, while supporting optional LangChain/OpenAI structured output with automatic rule-based fallback.
- Deliver a clean, unit-tested, secret-safe codebase ready for backend and four-member integration by Tejas.

---

## 4. System Architecture

### Attendance & Face Recognition Pipeline (This Module)

```text
Student Photographs (local private folders)
        │
        ▼
register_students.py  (RetinaFace + Facenet512, align=True, normalization="base")
        │
        ▼
data/registered_embeddings.json  (local private 512-d vectors; future sync hook for Tejas's backend)
        │
        ▼
classroom_scanner.py  (Webcam / RTSP → RetinaFace → Facenet512 → Cosine Similarity + Ambiguity Margin)
        │  (Known students only; Unknown & ambiguous faces rejected)
        ▼
attendance_manager.py  (Thread-safe TTLCache + per-student in-flight reservation)
        ├──► Google Sheets  (gspread + service account)
        └──► Tejas's FastAPI Backend  (POST /api/v1/attendance/mark)
```

### Telegram Campus Location Chatbot Pipeline (This Module)

```text
Telegram User Message
        │
        ▼
main_bot.py  (Optional TELEGRAM_ALLOWED_USER_IDS allowlist + update/input safety)
        │
        ▼
nlp_parser.py  (Rule-based intent & name extraction; optional LangChain/OpenAI with rule fallback)
        │
        ▼
api_adapter.py  (Async httpx client → GET /api/v1/bot/location/{student_name})
        │
        ▼
Tejas's FastAPI Backend  (PostgreSQL / Redis / Qdrant — owned by Tejas)
        │
        ▼
Formatted Readable Reply → Telegram User
```

*(Video ingestion, person detection/tracking, cross-camera re-identification, and the FastAPI/PostgreSQL/Qdrant/Redis backend are owned by teammates as detailed in Section 6.)*

---

## 5. Complete Processing Pipeline

1. **Enrollment**: `register_students.py` reads per-student image folders, detects exactly one face per photo using RetinaFace, generates a validated 512-dimensional FaceNet512 embedding, and saves embeddings atomically to `data/registered_embeddings.json`.
2. **Live Recognition**: `classroom_scanner.py` reads frames from a local webcam or RTSP stream (skipping frames per `FRAME_SKIP`), filters out low-confidence and full-frame fallback detections, L2-normalizes each face's 512-d embedding, and matches each face independently via cosine similarity against all registered students using `RECOGNITION_THRESHOLD` and `AMBIGUITY_MARGIN`.
3. **Attendance Persistence**: Confidently recognized students are passed to `attendance_manager.py`. A thread-safe `TTLCache` (default `3600` seconds) plus per-student in-flight reservation ensures simultaneous or repeated detections produce at most one Google Sheets row and one backend notification per cooldown window.
4. **Chatbot Querying**: `main_bot.py` receives Telegram text messages, enforces optional user allowlisting, extracts intent and student name via `nlp_parser.py`, queries Tejas's backend through `api_adapter.py`, and replies with a clear location summary or friendly error/clarification message.

---

## 6. Four Team Members' Responsibilities

| Team Member | Assigned Responsibilities |
| :--- | :--- |
| **Individual Module (This Repository)** | Face registration, classroom face recognition scanner, attendance manager, Google Sheets logging, NLP query parser, Telegram chatbot, backend API adapter. |
| **Kavya** | Video ingestion, YOLO / RT-DETR object detection, ByteTrack multi-object tracking, OSNet appearance embeddings. |
| **Abhishek** | Cross-camera association, Hungarian matching, campus topology modeling, tracking optimization. |
| **Tejas** | Central FastAPI backend, PostgreSQL, Qdrant vector database, Redis cache, shared API contracts, final four-member integration testing. |

---

## 7. Module Responsibilities

| File | Responsibility |
| :--- | :--- |
| `src/face_reid/register_students.py` | Reads per-student folders, runs RetinaFace + Facenet512 (`align=True`, `normalization="base"`), enforces 1 face & 512-d finite non-zero vectors, saves atomically to JSON, exposes contract-neutral `EmbeddingSyncBackend` hook for future backend sync. |
| `src/face_reid/classroom_scanner.py` | Loads & L2-normalizes registered embeddings, reads webcam or RTSP streams (`CAMERA_SOURCE`), rejects low-confidence & full-frame fallback outputs, matches multiple faces independently with cosine similarity & `AMBIGUITY_MARGIN`, draws distinct bounding boxes (Green = known, Red = unknown), tolerates transient frame drops, forwards recognized students to `AttendanceManager`. |
| `src/logic/attendance_manager.py` | Coordinates `TTLCache` duplicate prevention (default `3600s`), per-student in-flight reservation (prevents concurrent TOCTOU duplicates without holding a global lock during network I/O), lazy Google Sheets persistence, and `httpx` backend notifications with timeout and exponential-backoff retries. |
| `src/bot/nlp_parser.py` | Extracts `locate_person` intent and student names across natural-language phrasings (`Where is...`, `Where was ... last seen`, `Show me the location of...`, `Was ... seen in...`, `Find/Locate/Track...`), rejects generic words (`this student`, `someone`, `please`, `today`, `last seen`), and supports optional LangChain/OpenAI structured output with automatic rule-based fallback. |
| `src/bot/main_bot.py` | Async `python-telegram-bot` interface with `/start`, `/help`, text message handler, optional `TELEGRAM_ALLOWED_USER_IDS` access control, update/non-text/empty-message safety, friendly 404/error replies, and token-redacted error logging. |
| `src/networking/api_adapter.py` | Async `httpx.AsyncClient` with injectable transport for testing, configurable instance `health_path`, URL-encoded student names, strict input validation, and structured custom exceptions (`APIConnectionError`, `APINotFoundError`, `APIRequestError`). |
| `run_services.py` | Unified CLI launcher (`--register`, `--scanner`, `--bot`, `--all`, `--help`) with pre-launch secret-safe config validation, concurrent scanner + bot orchestration, and clean `KeyboardInterrupt` handling. |
| `test_gsheet.py` | Manual Google Sheets connectivity verification utility (read-only by default; requires both `--write-test-row` and `ALLOW_LIVE_GSHEET_WRITE=true` to append a row). |

---

## 8. Technology Stack

| Technology | Purpose |
| :--- | :--- |
| **Python 3.13** | Core runtime language (verified locally on Python 3.13.5). |
| **DeepFace + FaceNet512** | 512-dimensional face embedding generation. |
| **RetinaFace** | High-accuracy multi-face detection and alignment. |
| **TensorFlow & `tf_keras`** | Deep learning runtime backend for DeepFace/RetinaFace (`TF_USE_LEGACY_KERAS=1`). |
| **OpenCV (`opencv-python`)** | Webcam / RTSP frame capture and bounding-box visualization. |
| **NumPy** | Vector validation, L2 normalization, and cosine similarity computation. |
| **`gspread` & `google-auth`** | Google Sheets service-account authentication and attendance row logging. |
| **`cachetools` (`TTLCache`)** | Time-bounded duplicate-attendance prevention. |
| **`httpx`** | Synchronous retry client (`attendance_manager.py`) and async HTTP client (`api_adapter.py`). |
| **`python-telegram-bot`** | Asynchronous Telegram bot polling and command/message handlers. |
| **`python-dotenv`** | Local `.env` environment variable loading. |
| **`pytest` & `pytest-asyncio`** | Automated unit, component, and mocked E2E test suite (273 tests, fully mocked). |
| **LangChain / OpenAI *(Optional)*** | Optional structured-output NLP parsing when `NLP_USE_LLM=true`. |

---

## 9. Repository Folder Structure

```text
MCMT_Face_Attendance_NLP/
├── src/
│   ├── bot/
│   │   ├── main_bot.py                 # Telegram bot handlers & startup
│   │   └── nlp_parser.py               # Rule-based + optional LLM NLP parser
│   ├── face_reid/
│   │   ├── students/                   # [LOCAL ONLY — gitignored] Real student photos
│   │   ├── classroom_scanner.py        # Live webcam/RTSP multi-face scanner
│   │   └── register_students.py        # Student face registration script
│   ├── logic/
│   │   └── attendance_manager.py       # TTL cache, Sheets & backend attendance client
│   └── networking/
│       └── api_adapter.py              # Async FastAPI backend HTTP adapter
├── tests/
│   ├── fixtures/
│   │   ├── sample_api_payloads.json    # Synthetic sample payloads (no real data)
│   │   └── sample_embeddings.json      # Synthetic 512-d basis vectors (no real biometrics)
│   ├── test_api_adapter.py
│   ├── test_attendance_manager.py
│   ├── test_classroom_scanner.py
│   ├── test_e2e_pipeline.py
│   ├── test_main_bot.py
│   ├── test_nlp_parser.py
│   ├── test_register_students.py
│   ├── test_run_services.py
│   └── test_synthetic_fixtures.py
├── docs/
│   ├── GITHUB_READINESS.md
│   ├── PDF_REQUIREMENT_COMPLETION_MATRIX.md
│   ├── TEJAS_API_CONTRACT_REQUEST.md
│   ├── TEJAS_HANDOVER.md
│   └── TEST_REPORT.md
├── credentials/                        # [LOCAL ONLY — gitignored] gsheet_key.json
├── data/                               # [LOCAL ONLY — gitignored] registered_embeddings.json
├── .env                                # [LOCAL ONLY — gitignored] Local secrets & config
├── .env.example                        # Safe environment variable template
├── .gitignore                          # Protects secrets, credentials, photos & embeddings
├── pytest.ini                          # Pytest testpaths & asyncio loop scope config
├── README.md                           # Project documentation
├── requirements.txt                    # Pinned direct runtime & dev dependencies
├── run_services.py                     # CLI service launcher
└── test_gsheet.py                      # Manual read-only Google Sheets check utility
```

---

## 10. Prerequisites

- **OS**: Windows 10/11 (PowerShell commands below) or Linux/macOS with equivalent venv paths.
- **Python**: Python 3.13 (tested on `3.13.5`).
- **Hardware (for live scanner only)**: Local webcam or accessible RTSP camera stream.
- **External Credentials (for live services only — not required for unit tests)**:
  - Google Cloud service-account JSON file with access to your target Google Sheet.
  - Telegram Bot Token created via `@BotFather`.
  - *(Optional)* OpenAI API key if enabling `NLP_USE_LLM=true`.

---

## 11. Installation Instructions (Windows PowerShell)

```powershell
# 1. Clone the repository and enter the project directory
cd D:\MCMT_Face_Attendance_NLP

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Optional LLM Dependencies:** Rule-based NLP works out of the box without an API key. If you want to enable `NLP_USE_LLM=true`, also install the optional packages commented in `requirements.txt` (`pydantic`, `langchain-openai`, `openai`).
>
> **Installation Verification Note:** `requirements.txt` is pinned to versions verified with `pip check` (`No broken requirements found.`) inside the active `.venv`, but has **not yet been tested in a completely fresh virtual environment**.

---

## 12. Environment Configuration

Create a local `.env` file by copying `.env.example`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your local values (**never commit `.env`**):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GOOGLE_CREDENTIALS_FILE` | `credentials/gsheet_key.json` | Path to your Google service-account JSON file (obtained separately from Google Cloud Console). |
| `GOOGLE_SHEET_NAME` | `MCMT Attendance` | Target Google Spreadsheet title. |
| `GOOGLE_WORKSHEET_NAME` | `Attendance` | Target worksheet tab name. |
| `API_BASE_URL` | `http://localhost:8000` | Base URL of Tejas's central FastAPI backend (also falls back to `BACKEND_API_URL`). |
| `BACKEND_HEALTH_PATH` | `/health` | Health-check endpoint path. |
| `API_TIMEOUT` | `10` | HTTP request timeout in seconds. |
| `API_MAX_RETRIES` | `2` | Retries on transient backend errors in `attendance_manager.py`. |
| `API_RETRY_DELAY` | `1.0` | Initial exponential backoff delay in seconds. |
| `ATTENDANCE_CACHE_TTL` | `3600` | Duplicate-attendance cooldown window in seconds (1 hour). |
| `ATTENDANCE_CACHE_MAX_SIZE` | `10000` | Maximum cached student entries. |
| `CAMERA_SOURCE` | `0` | Webcam index (`0`, `1`, ...) or RTSP stream URL (`rtsp://...`). |
| `CAMERA_ID` | `classroom_entrance` | Camera identifier logged with attendance events. |
| `RECOGNITION_THRESHOLD` | `0.85` | **Cosine similarity** threshold for identity matching (`cosine_distance = 1 - cosine_similarity`, so `0.85` similarity corresponds to `0.15` cosine distance). |
| `AMBIGUITY_MARGIN` | `0.05` | Minimum score gap between top two distinct students. |
| `MIN_FACE_CONFIDENCE` | `0.50` | Minimum RetinaFace confidence to accept a detection. |
| `FRAME_SKIP` | `5` | Process every Nth camera frame. |
| `MAX_CONSECUTIVE_READ_FAILURES` | `10` | Consecutive failed frame reads tolerated before stopping. |
| `TELEGRAM_BOT_TOKEN` | *(required for bot)* | Token from `@BotFather`. |
| `TELEGRAM_ALLOWED_USER_IDS` | *(empty in dev)* | Comma-separated Telegram user IDs allowed to query the bot (**strongly recommended** in non-dev deployments). |
| `NLP_USE_LLM` | `false` | Set to `true` only if optional LLM packages and `OPENAI_API_KEY` are configured. |
| `NLP_MODEL` | `gpt-4o-mini` | OpenAI model name when `NLP_USE_LLM=true`. |
| `OPENAI_API_KEY` | *(empty)* | Required only when `NLP_USE_LLM=true`. |

---

## 13. How to Register Students

1. Place clear, single-face student photographs in local per-student subfolders under `src/face_reid/students/` (this folder is gitignored):
   ```text
   src/face_reid/students/
   ├── StudentName1/
   │   ├── 1.jpg
   │   └── 2.jpg
   └── StudentName2/
       └── 1.jpg
   ```
2. Run student registration:
   ```powershell
   .\.venv\Scripts\python.exe run_services.py --register
   ```
3. Validated 512-dimensional embeddings are saved atomically to `data/registered_embeddings.json`.

---

## 14. How to Start the Classroom Scanner

Ensure `data/registered_embeddings.json` exists (generated via `--register`) and `GOOGLE_CREDENTIALS_FILE` points to your local service-account JSON, then run:

```powershell
.\.venv\Scripts\python.exe run_services.py --scanner
```

- Press `q` in the OpenCV window or `Ctrl+C` in the terminal to stop cleanly and release camera resources.
- To switch from webcam to an RTSP classroom camera, set `CAMERA_SOURCE=rtsp://...` in `.env`.

---

## 15. How to Start the Telegram Bot

Ensure `TELEGRAM_BOT_TOKEN` is set in `.env` (and set `TELEGRAM_ALLOWED_USER_IDS` to restrict access), then run:

```powershell
.\.venv\Scripts\python.exe run_services.py --bot
```

Supported Telegram commands and sample queries:
- `/start` — Welcome message and example queries.
- `/help` — Usage instructions.
- Natural-language messages: `"Where is <name>?"`, `"Where was <name> last seen?"`, `"Find <name>"`, `"Show me the location of <name>"`, `"Was <name> seen in the classroom?"`.

To run **both the classroom scanner and Telegram bot together** (as described in the project roadmap, without running registration):
```powershell
.\.venv\Scripts\python.exe run_services.py --all
```

To view all launcher options:
```powershell
.\.venv\Scripts\python.exe run_services.py --help
```

---

## 16. How to Run Automated Tests

All automated unit and component tests use mocks, `httpx.MockTransport`, `tmp_path`, and synthetic fixtures — **no webcam, Telegram token, Google Sheets credentials, or live backend is required**:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Current Verified Test Suite (273 Passed, 0 Failed, 0 Skipped, 0 Warnings)

| Test File | Tests | Scope |
| :--- | :---: | :--- |
| `tests/test_api_adapter.py` | 73 | Async HTTP adapter, validation, URL encoding, 404/5xx/timeout/JSON errors |
| `tests/test_nlp_parser.py` | 48 | Rule-based intent/name extraction, generic-word rejection, LLM fallback |
| `tests/test_classroom_scanner.py` | 37 | Embeddings, cosine similarity, ambiguity margin, fallback filtering, multi-face, camera failures |
| `tests/test_attendance_manager.py` | 35 | TTLCache, fake-clock expiry, concurrency TOCTOU safety, Sheets/HTTP mocks & retries |
| `tests/test_run_services.py` | 26 | CLI flags, `--all` concurrent orchestration, failure cleanup, config validation, `KeyboardInterrupt` |
| `tests/test_main_bot.py` | 24 | Telegram handlers, allowlist auth, 404/error replies, token-redacted logging |
| `tests/test_register_students.py` | 23 | Face registration validation, corrupt images, atomic JSON save, sync hook |
| `tests/test_e2e_pipeline.py` | 4 | Full synthetic 13-step mocked E2E pipeline & exact PDF NLP/location examples |
| `tests/test_synthetic_fixtures.py` | 3 | Schema & interface compatibility of `tests/fixtures/` |

### Optional Manual Google Sheets Connectivity Check (Read-Only)
```powershell
.\.venv\Scripts\python.exe test_gsheet.py
```
By default, `test_gsheet.py` performs a **read-only** check and does not insert any rows.

---

## 17. Synthetic Test Fixtures

Two safe synthetic fixture files are committed under `tests/fixtures/` so teammates can inspect data schemas without access to real student records:
- `tests/fixtures/sample_embeddings.json`: Fictional students (`Sample_Student_A`, `Sample_Student_B`) with sparse 512-dimensional one-hot basis vectors (`[1.0, 0.0, ...]` and `[0.0, 1.0, ...]`). These verify JSON/vector schema compatibility only and are unmistakably non-biometric.
- `tests/fixtures/sample_api_payloads.json`: Fictional attendance event, Google Sheets row, and location response examples.

---

## 18. Security and Privacy Precautions

- **Protected by `.gitignore`**: `.env`, `credentials/`, `*gsheet_key*.json`, `data/`, `data/registered_embeddings.json`, and `src/face_reid/students/` are all excluded from Git.
- **No secrets in code or logs**: `main_bot.py` suppresses `httpx`/`httpcore` INFO logs and redacts `TELEGRAM_BOT_TOKEN` in `error_handler()`. `run_services.py` never prints secret values.
- **Token Hygiene**: If a Telegram bot token was ever exposed in terminal output, chat, or logs during development, revoke and replace it via `@BotFather` (`/revoke`) before deployment.
- **Access Restriction**: Configure `TELEGRAM_ALLOWED_USER_IDS` in `.env` before deploying the bot beyond local testing.

---

## 19. Known Limitations

- **Small local enrollment dataset**: Only one local photograph per registered student exists during development; recognition accuracy across lighting, pose, and distance variations cannot be claimed until multiple photos per student are enrolled.
- **Threshold calibration**: DeepFace's benchmark cosine-similarity operating point for `Facenet512` is ~`0.70` (cosine distance `0.30`), whereas `RECOGNITION_THRESHOLD` defaults to `0.85` per project spec. Live threshold calibration should be performed only after enrolling multiple images per student under classroom lighting.
- **Hardware & live camera testing pending**: Multi-person webcam and real RTSP camera stream tests have not yet been executed in automated testing.
- **Fresh environment install pending**: `requirements.txt` has been verified with `pip check` in the existing `.venv`, not yet in a brand-new isolated environment.
- **Live external integration pending**: End-to-end tests against live Google Sheets, live Telegram polling, and Tejas's running FastAPI backend remain pending.

---

## 20. Integration Requirements & Pending Work with Tejas

The following contracts and integration tasks must be confirmed with **Tejas** before final four-member integration:

1. **Attendance POST payload (`POST /api/v1/attendance/mark`)**:
   - `src/networking/api_adapter.py` sends `{"student_name", "status": "PRESENT", ...}`.
   - `src/logic/attendance_manager.py` sends `{"student_name", "confidence", "timestamp", "camera_id"}` (without `"status"`).
   - **Action needed**: Tejas must confirm the canonical Pydantic request schema (including whether `"status": "PRESENT"` is required).
2. **Student Location GET response (`GET /api/v1/bot/location/{student_name}`)**:
   - `main_bot.py` currently accepts `location` / `last_known_location` / `camera_location` / `camera_id` and `timestamp` / `last_seen` / `updated_at` (flat or nested under `"data"`).
   - **Action needed**: Tejas must confirm the exact response field names and 404 behavior.
3. **Student Registration Backend Sync**:
   - `register_students.py` provides the contract-neutral `EmbeddingSyncBackend` protocol hook, but no endpoint path or payload schema has been invented.
   - **Action needed**: Tejas must define the embedding upload endpoint and schema for Qdrant/PostgreSQL ingestion.
4. **End-to-End & Four-Member Integration**:
   - Live Google Sheets, Telegram, and FastAPI backend integration testing remains pending.
   - Real classroom camera / multi-person recognition testing and four-member integration (Kavya + Abhishek + Tejas + this module) have not yet been completed.

---

## 21. Future Improvements

- Enroll 5–10 varied photographs per student (angles, lighting) and calibrate `RECOGNITION_THRESHOLD` + `AMBIGUITY_MARGIN` on real classroom footage.
- Implement a concrete `EmbeddingSyncBackend` adapter once Tejas finalizes the Qdrant/FastAPI registration endpoint.
- Add an asynchronous outbox/retry queue in `attendance_manager.py` for backend attendance notifications that fail after Google Sheets succeeds.
- Verify `requirements.txt` installation in a fresh isolated virtual environment and add CI workflow checks (`pytest`) once the repository is pushed to GitHub.
