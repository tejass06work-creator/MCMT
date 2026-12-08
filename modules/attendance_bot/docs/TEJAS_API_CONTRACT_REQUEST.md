# API Contract Confirmation Request — For Tejas (FastAPI Backend)

Hi Tejas,

My individual MCMT module (`Face Registration`, `Classroom Scanner`, `Attendance Manager`, `NLP Parser`, `Telegram Bot`, `API Adapter`, and `run_services.py`) is implemented and passes all local mocked tests. Before I lock in the final HTTP request/response schemas and implement backend embedding sync, please confirm the exact contracts below.

---

## A. Student Registration Sync (PostgreSQL / Qdrant)

Currently `src/face_reid/register_students.py` generates validated 512-dimensional `Facenet512` embeddings (`float32` lists) and provides an `EmbeddingSyncBackend` hook, but does not assume an endpoint or schema.

Please confirm:
1. **Exact HTTP Method & Endpoint Path** (e.g., `POST /api/v1/students/register` or similar).
2. **Authentication**: Required headers/tokens (if any).
3. **Exact Request JSON Schema**:
   - Field names for student name / student ID.
   - Embedding format: single 512-d list (`list[float]`) per request vs. list of multiple 512-d embeddings (`list[list[float]]`) per student, and whether L2-normalized vectors are expected by Qdrant.
4. **Expected Success Response** (HTTP status code & JSON body).
5. **Duplicate-Registration & Error Behavior**: How re-registering an existing student is handled (upsert / append / HTTP `409`).

---

## B. Attendance Marking (`POST /api/v1/attendance/mark`)

There is currently a small schema mismatch between two files in my module that needs your canonical schema confirmation before I align them:
- `src/logic/attendance_manager.py` sends:
  ```json
  {
    "student_name": "string",
    "confidence": 0.95,
    "timestamp": "2026-01-01T09:00:00+00:00",
    "camera_id": "classroom_entrance"
  }
  ```
- `src/networking/api_adapter.py` sends the same fields **plus** `"status": "PRESENT"` (and optional `"user_id"`).

Please confirm:
1. **Exact Request JSON Schema** (required vs. optional fields, exact types).
2. **Is `"status": "PRESENT"` required, optional, or disallowed?**
3. **Expected Success Response** (status code `200`/`201` and JSON body).
4. **Duplicate Attendance Behavior**: What status code/response is returned if the backend receives a duplicate within the cooldown window?

---

## C. Student Location Lookup (`GET /api/v1/bot/location/{student_name}`)

`src/networking/api_adapter.py` URL-encodes `{student_name}` and sends `GET /api/v1/bot/location/{student_name}`. `src/bot/main_bot.py` currently accepts flat or `{"data": {...}}` JSON objects and looks for `location` / `last_known_location` / `camera_location` / `camera_id` and `timestamp` / `last_seen` / `updated_at`.

Please confirm:
1. **Exact Success Response JSON** (e.g., `{"location": "Cafeteria", "timestamp": "11:42 AM"}` vs. nested object).
2. **Exact Location Field Name** (`location` vs. `last_known_location`).
3. **Exact Camera Field Name** (`camera_id` vs. `camera_location`, if included).
4. **Exact Timestamp Field Name & Format** (`timestamp` vs. `last_seen`, ISO-8601 vs. formatted string).
5. **404 Not Found Behavior**: Confirm HTTP `404` is returned when a student has not been tracked yet (and exact JSON error body, e.g., `{"detail": "..."}`).

---

## D. Authentication & Environment Details

Please confirm:
1. **Development Base URL** (currently defaulting to `http://localhost:8000` via `API_BASE_URL`).
2. **Health Check Path** (currently defaulting to `GET /health` via `BACKEND_HEALTH_PATH`).
3. **Authentication Mechanism** (none in local dev, API key header, or Bearer token) and exact required headers.

---

Once you share these details, I will align the payloads, implement the concrete registration sync adapter, add mocked contract tests, and join you for live end-to-end integration testing.
