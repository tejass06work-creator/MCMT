# Tejas Handover Report — Face Recognition, Attendance & NLP Chatbot Module

This document provides the technical handover for **Tejas** (owner of the central FastAPI backend, PostgreSQL, Qdrant, Redis, shared API contracts, and final four-member integration).

---

## 1. Project Overview & Four-Member Responsibilities

| Team Member | Responsibilities |
| :--- | :--- |
| **Individual Module (This Repository)** | Student face registration, live classroom face recognition scanner, TTL-cached attendance manager, Google Sheets logging, NLP query parser, Telegram chatbot, async backend API adapter. |
| **Kavya** | Video ingestion, YOLO / RT-DETR detection, ByteTrack tracking, OSNet appearance embeddings. |
| **Abhishek** | Cross-camera association, Hungarian matching, campus topology, optimization. |
| **Tejas** | Central FastAPI backend, PostgreSQL, Qdrant, Redis, shared API contracts, final four-member integration testing. |

---

## 2. Completed Individual Module Responsibilities

All six assigned modules, the CLI launcher (including `--all`), synthetic fixtures, and automated unit + mocked E2E tests (273/273 passing) are complete and ready for backend integration:

1. `src/face_reid/register_students.py` — FaceNet512 + RetinaFace enrollment and atomic JSON persistence.
2. `src/face_reid/classroom_scanner.py` — Multi-face webcam/RTSP scanner with fallback filtering and ambiguity margin.
3. `src/logic/attendance_manager.py` — Concurrency-safe `TTLCache` duplicate prevention, Google Sheets logging, and retry-enabled backend HTTP notification.
4. `src/bot/nlp_parser.py` — Rule-based intent/name parser with optional LangChain/OpenAI fallback.
5. `src/bot/main_bot.py` — Async Telegram bot with allowlist protection and safe error handling.
6. `src/networking/api_adapter.py` — Async `httpx` backend client with URL encoding and structured error types.
7. `run_services.py` — Unified CLI launcher (`--register`, `--scanner`, `--bot`, `--all`).

---

## 3. Actual Folder Structure & Key Files

```text
MCMT_Face_Attendance_NLP/
├── src/
│   ├── face_reid/
│   │   ├── register_students.py        # FaceNet512 student enrollment
│   │   ├── classroom_scanner.py        # Live webcam/RTSP face recognition
│   │   └── students/                   # [Local/ignored] Per-student photo folders
│   ├── logic/
│   │   └── attendance_manager.py       # TTLCache + Google Sheets + Backend POST
│   ├── bot/
│   │   ├── nlp_parser.py               # Intent & student-name extraction
│   │   └── main_bot.py                 # Telegram bot handlers
│   └── networking/
│       └── api_adapter.py              # Async FastAPI HTTP adapter
├── tests/
│   ├── fixtures/
│   │   ├── sample_embeddings.json      # Synthetic 512-d schema example
│   │   └── sample_api_payloads.json    # Synthetic API payload examples
│   └── test_*.py                       # 9 pytest test files (273 tests total)
├── docs/
│   ├── TEST_REPORT.md
│   ├── TEJAS_HANDOVER.md
│   ├── TEJAS_API_CONTRACT_REQUEST.md
│   ├── PDF_REQUIREMENT_COMPLETION_MATRIX.md
│   └── GITHUB_READINESS.md
├── .env.example                        # Safe environment template
├── .gitignore                          # Excludes .env, credentials/, data/, students/
├── pytest.ini                          # Pytest config (testpaths=tests, asyncio scopes)
├── requirements.txt                    # Direct pinned runtime & test dependencies
├── run_services.py                     # CLI service launcher
└── test_gsheet.py                      # Manual read-only Google Sheets connectivity check
```

---

## 4. How Each Module Works

### 4.1 Student Registration (`src/face_reid/register_students.py`)
- Reads images from `src/face_reid/students/<student_name>/` (`.jpg`, `.jpeg`, `.png`).
- Calls `DeepFace.represent(..., model_name="Facenet512", detector_backend="retinaface", enforce_detection=True, align=True, normalization="base")`.
- Requires exactly **1 face** per image and validates a 1-D, 512-dimensional, finite, non-zero float vector.
- Saves `{student_name: [[512 floats], ...]}` atomically via temp file + replace to `data/registered_embeddings.json`.
- Exposes an optional `backend_sync: Optional[EmbeddingSyncBackend]` protocol (`sync_embeddings(registered_students)`) for future FastAPI/Qdrant sync without assuming an endpoint yet.

### 4.2 Classroom Recognition (`src/face_reid/classroom_scanner.py`)
- Loads & L2-normalizes registered embeddings from `data/registered_embeddings.json` via `EmbeddingStore`.
- Opens `CAMERA_SOURCE` from `.env` (webcam integer index like `0` or RTSP URL like `rtsp://...`).
- Processes every `FRAME_SKIP`-th frame using the exact same DeepFace settings (`Facenet512`, `retinaface`, `align=True`, `normalization="base"`, `enforce_detection=False`).
- Filters out detections with missing/zero/low `face_confidence < MIN_FACE_CONFIDENCE` (default `0.50`) and full-frame fallback boxes covering `>= MAX_FULL_FRAME_COVERAGE` (default `0.95`).
- Matches each detected face independently via cosine similarity against all registered students, rejecting matches below `RECOGNITION_THRESHOLD` (default `0.85`) or with a top-two distinct-student gap below `AMBIGUITY_MARGIN` (default `0.05`).
- Only confidently recognized students are forwarded to `AttendanceManager.mark_attendance(...)`.

### 4.3 Attendance Processing (`src/logic/attendance_manager.py`)
- Uses `TTLCache` (default `ATTENDANCE_CACHE_TTL=3600` seconds, `ATTENDANCE_CACHE_MAX_SIZE=10000`) plus a per-student in-flight reservation set (`_in_flight_students`) protected by `_cache_lock` (never held during network I/O).
- Order of operations:
  1. Validate inputs (`student_name`, `confidence`, `camera_id`, UTC `timestamp`).
  2. Atomically check `marked_students` and `_in_flight_students`; reserve `student_name`.
  3. Write row `[student_name, timestamp_iso, camera_id, round(confidence, 4)]` to Google Sheets. If this fails, release reservation, do **not** cache, and re-raise so a later frame can retry.
  4. Send `POST /api/v1/attendance/mark` via `AttendanceBackendClient` (with timeout and exponential-backoff retries on timeout, connection errors, `429`, and `5xx`; no retry on non-429 `4xx`). If this fails, log the error without raising so Google Sheets does not receive duplicate rows.
  5. Record student in `TTLCache` and release reservation.

### 4.4 NLP Parsing (`src/bot/nlp_parser.py`)
- `parse_query(message)` returns a `ParsedQuery(intent, student_name, confidence, needs_clarification, message)`.
- Default mode (`NLP_USE_LLM=false`) runs rule-based extraction without any API key.
- Supports natural-language variations (`Where is...`, `Where was ... last seen`, `Was ... seen in...`, `Show me the location of...`, `Find/Locate/Track...`) and rejects generic phrases (`this student`, `someone`, `please`, `today`, `last seen`) with `needs_clarification=True`.
- Optional LangChain/OpenAI mode (`NLP_USE_LLM=true` + `OPENAI_API_KEY`) automatically falls back to rule-based parsing on any LLM failure.

### 4.5 Telegram Bot (`src/bot/main_bot.py`)
- Async `python-telegram-bot` (`22.8`) polling with `/start`, `/help`, and text `handle_message`.
- Enforces optional `TELEGRAM_ALLOWED_USER_IDS` allowlist before invoking NLP or backend calls.
- Flow: Telegram text → `parse_query()` → if `intent == "locate_person"` and `student_name` present → `await get_student_location(student_name)` → `format_location_response()` → reply.
- Handles `None` (404), `APIAdapterError`, non-dict responses, and unexpected errors safely without crashing or exposing tokens.

### 4.6 API Adapter (`src/networking/api_adapter.py`)
- Async `httpx.AsyncClient` with injectable `transport` for tests and configurable instance `health_path`.
- URL-encodes `student_name` via `urllib.parse.quote(student_name, safe="")`.
- Raises `APIConnectionError` (timeout/network), `APINotFoundError` (404 on attendance), `APIRequestError` (non-2xx / invalid JSON / non-dict JSON); returns `None` on HTTP `404` for `get_student_location()`.

---

## 5. Actual Endpoint Paths & Payloads Found in Source Code

*(Verified directly from `src/networking/api_adapter.py`, `src/logic/attendance_manager.py`, and `src/bot/main_bot.py`.)*

| Operation | Method & Path | Implemented Request / Response Handling |
| :--- | :--- | :--- |
| **Health Check** | `GET /health` *(configurable via `BACKEND_HEALTH_PATH` / `health_path`)* | Expects any 2xx status (`response.is_success`). Returns `bool`. |
| **Mark Attendance** (`api_adapter.py`) | `POST /api/v1/attendance/mark` | Sends JSON: `{"student_name": str, "status": "PRESENT", "confidence"?: float, "camera_id"?: str, "timestamp"?: str, "user_id"?: str}`. Expects 2xx JSON object (`dict`). |
| **Mark Attendance** (`attendance_manager.py`) | `POST /api/v1/attendance/mark` | Sends JSON: `{"student_name": str, "confidence": float, "timestamp": str (ISO-8601 UTC), "camera_id": str}` (**note: does NOT include `"status": "PRESENT"`**). Expects 2xx (`raise_for_status()`). |
| **Get Student Location** (`api_adapter.py` + `main_bot.py`) | `GET /api/v1/bot/location/{student_name}` | URL-encodes `student_name`. HTTP `404` → returns `None` ("No location information is currently available"). HTTP 2xx JSON object → `main_bot.format_location_response()` reads flat or nested `data` dict looking for `location` / `last_known_location` / `camera_location` / `camera_id`, and optional `timestamp` / `last_seen` / `updated_at`. |
| **Register Embeddings Sync** (`register_students.py`) | **Not yet defined** | Protocol hook `EmbeddingSyncBackend.sync_embeddings(dict[str, list[list[float]]])` is ready; no endpoint or payload invented. |

---

## 6. Integration Dependencies & Unresolved API Decisions (Action Needed from Tejas)

1. **Attendance POST Schema Mismatch (`POST /api/v1/attendance/mark`)**:
   - **Implemented**: `attendance_manager.py` sends `{student_name, confidence, timestamp, camera_id}`, whereas `api_adapter.py` also sends `"status": "PRESENT"`.
   - **Decision Needed**: Tejas must confirm the canonical FastAPI Pydantic request schema (including whether `"status": "PRESENT"` and/or `user_id` are required or optional). Neither implementation has been silently changed.
2. **Location GET Response Schema (`GET /api/v1/bot/location/{student_name}`)**:
   - **Implemented**: `main_bot.py` tolerates several candidate field names (`location`, `last_known_location`, `camera_location`, `camera_id`, `timestamp`, `last_seen`, `updated_at`) in a flat or `{"data": {...}}` JSON object, and treats `404` as student not found.
   - **Decision Needed**: Tejas must confirm the exact production JSON response fields and `404` semantics.
3. **Registration Synchronization Endpoint (Qdrant / PostgreSQL)**:
   - **Implemented**: `register_students.py` saves locally to JSON and provides `EmbeddingSyncBackend`.
   - **Decision Needed**: Tejas must define the backend endpoint path, authentication (if any), and payload format for uploading 512-d `Facenet512` vectors.
4. **Live End-to-End Verification**:
   - Live Google Sheets, Telegram polling, FastAPI backend, and multi-person webcam/RTSP tests remain pending.

---

## 7. Environment Variables & Local Setup

Copy `.env.example` to `.env` and configure local values (see `.env.example` and `README.md` for the full list):
- **Backend**: `API_BASE_URL` (e.g., `http://localhost:8000`), `BACKEND_HEALTH_PATH`, `API_TIMEOUT`, `API_MAX_RETRIES`, `API_RETRY_DELAY`
- **Google Sheets**: `GOOGLE_CREDENTIALS_FILE`, `GOOGLE_SHEET_NAME`, `GOOGLE_WORKSHEET_NAME`
- **Attendance Cache**: `ATTENDANCE_CACHE_TTL` (`3600`), `ATTENDANCE_CACHE_MAX_SIZE` (`10000`)
- **Scanner**: `CAMERA_SOURCE` (`0` or `rtsp://...`), `CAMERA_ID`, `RECOGNITION_THRESHOLD`, `AMBIGUITY_MARGIN`, `MIN_FACE_CONFIDENCE`, `FRAME_SKIP`, `MAX_CONSECUTIVE_READ_FAILURES`
- **Telegram**: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_IDS`
- **Optional NLP LLM**: `NLP_USE_LLM` (`false`), `NLP_MODEL`, `OPENAI_API_KEY`

### Local Commands (Windows PowerShell)
```powershell
# Run automated test suite (273 mocked tests; no backend/webcam/secrets required)
.\.venv\Scripts\python.exe -m pytest -v

# Launch individual services or both scanner + bot concurrently
.\.venv\Scripts\python.exe run_services.py --register
.\.venv\Scripts\python.exe run_services.py --scanner
.\.venv\Scripts\python.exe run_services.py --bot
.\.venv\Scripts\python.exe run_services.py --all
```

---

## 8. Suggested Integration Sequence (Recommendation)

1. **Confirm API Contracts**: Finalize `POST /api/v1/attendance/mark` and `GET /api/v1/bot/location/{student_name}` schemas and align `attendance_manager.py` / `api_adapter.py` / `main_bot.py` if needed.
2. **Verify Health & Location Lookup**: Start Tejas's FastAPI backend locally, verify `GET /health` via `python src/networking/api_adapter.py`, then test Telegram bot queries against seeded Redis/PostgreSQL location records.
3. **Verify Attendance End-to-End**: Run `test_gsheet.py` (read-only), then test `classroom_scanner.py` against a live camera with a multi-photo student dataset and confirm rows appear once per TTL in both Google Sheets and PostgreSQL.
4. **Add Registration Sync**: Implement a concrete `EmbeddingSyncBackend` once Tejas exposes the Qdrant/PostgreSQL embedding ingestion endpoint.
5. **Four-Member Integration**: Connect Kavya's tracking outputs and Abhishek's cross-camera associations to Tejas's backend so `GET /api/v1/bot/location/{student_name}` reflects live multi-camera tracking.

---

## 9. Final Handover Checklist

- [x] All 6 core modules reviewed, fixed, and unit/E2E-tested (273/273 passing, 0 warnings).
- [x] Unified CLI launcher (`run_services.py` with `--bot`, `--scanner`, `--register`, `--all`) implemented and tested.
- [x] Synthetic reference fixtures provided under `tests/fixtures/`.
- [x] `.gitignore` and `.env.example` protect all secrets, credentials, photos, and real embeddings.
- [x] Unresolved backend contract items explicitly documented above (no schemas invented).
- [ ] Tejas confirms `POST /api/v1/attendance/mark` and `GET /api/v1/bot/location/{student_name}` schemas.
- [ ] Tejas defines embedding-sync endpoint for Qdrant/PostgreSQL.
- [ ] Live end-to-end and four-member integration testing completed.
