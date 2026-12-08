# Technical Test Report — MCMT Face Recognition, Attendance & NLP Chatbot Module

---

## 1. Project and Testing Overview

This report documents the automated unit and component test suite for the **Face Recognition, Classroom Attendance, and Natural-Language Telegram Chatbot** module of the **Multi-Camera Multi-Target Tracking & Re-Identification (MCMT)** system (`D:\MCMT_Face_Attendance_NLP`).

All automated tests execute in complete isolation without requiring a physical webcam, RTSP camera stream, live Telegram bot token, Google Sheets service-account credentials, OpenAI API key, or Tejas's FastAPI backend.

> **Important Scope Statement:** Mocked unit and component tests validate code logic, error handling, concurrency safety, and data/API interfaces. They do **not** establish real-world face-recognition accuracy, multi-person webcam performance, or live backend/Google Sheets/Telegram integration.

---

## 2. Testing Environment

| Property | Value |
| :--- | :--- |
| **Operating System** | Windows (`win32`) |
| **Python Version** | `3.13.5` |
| **Virtual Environment** | `D:\MCMT_Face_Attendance_NLP\.venv` |
| **Dependency Integrity (`pip check`)** | `No broken requirements found.` |
| **Pytest Configuration** | `pytest.ini` (`testpaths = tests`, `asyncio_default_fixture_loop_scope = function`, `asyncio_default_test_loop_scope = function`) |

---

## 3. Testing Tools and Frameworks

- **`pytest` (`9.2.0`)** — primary test runner and parametrization framework.
- **`pytest-asyncio` (`1.5.0`)** — async test support for `APIAdapter` and Telegram bot handlers.
- **`unittest.IsolatedAsyncioTestCase` & `unittest.mock`** (`MagicMock`, `AsyncMock`) — mocking DeepFace, OpenCV, Google Sheets (`gspread`), Telegram updates, and optional LLM calls.
- **`httpx.MockTransport`** — deterministic in-process HTTP request/response mocking for `APIAdapter`.
- **`pytest` `tmp_path` & `monkeypatch`** — isolated temporary directories and environment/attribute overrides so real student files and credentials are never touched.
- **Deterministic `FakeClock` & `threading.Barrier`** — deterministic `TTLCache` expiration and multi-threaded concurrency race tests.

---

## 4. Module-Wise Implementation and Test Coverage

| Module / Component | Test File | Tests | Key Scenarios Verified |
| :--- | :--- | :---: | :--- |
| **API Adapter** (`src/networking/api_adapter.py`) | `tests/test_api_adapter.py` | 73 | Original 10 `unittest` tests + constructor validation (`base_url`, `timeout`, `health_path`), instance-level `health_path`, `health_check` 404/500/503/timeout/connection failures, `mark_attendance` payload & boundary/invalid confidence & name validation, 404 (`APINotFoundError`), 400/422/500/503 (`APIRequestError`), timeout/connection (`APIConnectionError`), invalid JSON & non-dict JSON (`list`, `str`, `int`, `null`), URL encoding for spaces and special characters. |
| **NLP Parser** (`src/bot/nlp_parser.py`) | `tests/test_nlp_parser.py` | 48 | Direct `Where is...`, `"was last seen"`, sighting (`Was ... seen`), `"location of"`, `"find/locate/track"`, extra spaces/punctuation/fillers, generic phrase & missing-name clarification (`"this student"`, `"someone"`, `"today"`, `"last seen"`, bare commands), unsupported intents, input validation, rule-based operation without `OPENAI_API_KEY`, mocked LLM success and automatic rule-based fallback on LLM failure. |
| **Classroom Scanner** (`src/face_reid/classroom_scanner.py`) | `tests/test_classroom_scanner.py` | 37 | `CAMERA_SOURCE` webcam/RTSP parsing, `EmbeddingStore` 512-d validation & unit-norm normalization, cosine similarity properties, registered match, unknown rejection, two-student ambiguity-margin rejection (while multi-photo same-student matches succeed), consistent DeepFace config (`Facenet512`, `retinaface`, `align=True`, `normalization="base"`), zero/low `face_confidence` rejection, full-frame fallback box rejection, invalid bounding boxes, independent multi-face recognition & attendance filtering, transient camera failure recovery & limit stop, `draw_result` green/red colors, `release()` cleanup. |
| **Attendance Manager** (`src/logic/attendance_manager.py`) | `tests/test_attendance_manager.py` | 35 | `TTLCache` duplicate prevention, deterministic fake-clock TTL expiry, capacity eviction, `clear_student`, 6-thread concurrent same-student TOCTOU race test (exactly 1 write), concurrent different-student non-blocking barrier test, Google Sheets failure (raises, not cached, releases in-flight reservation), Backend failure (cached, prevents duplicate Sheets rows), naive UTC timestamp normalization, mocked `gspread` row format, HTTP retry on timeout/500/connection error & no-retry on 422, constructor/input validation. |
| **Telegram Bot** (`src/bot/main_bot.py`) | `tests/test_main_bot.py` | 24 | Valid location replies (flat & nested `{"data": {...}}`), ambiguous & unknown intent routing without backend calls, 404 (`None`), timeout/connection/500 safe error messages, `update=None` and missing `update.message`, non-text messages, empty/whitespace messages, malformed backend payloads, `TELEGRAM_ALLOWED_USER_IDS` unauthorized blocking & authorized access, token redaction in `error_handler` logs, `/start` & `/help` commands, missing token `RuntimeError`. |
| **Student Registration** (`src/face_reid/register_students.py`) | `tests/test_register_students.py` | 23 | Valid registration & exact DeepFace config verification, missing image, no face, multiple faces, invalid dimensions (`128`, `256`, `511`, `513`, 2-D), `NaN`/`±Inf`, zero vector, malformed DeepFace output, missing students directory, multi-student & multi-image registration, corrupt-image resilience, preserving existing JSON when all fail, atomic temp-file save & `.tmp` cleanup on write error, optional `backend_sync` hook & failure isolation. |
| **Service Launcher** (`run_services.py`) | `tests/test_run_services.py` | 26 | Import safety (no auto-start), `--help`, missing flags, conflicting mutually exclusive flags, valid `--bot`/`--scanner`/`--register`/`--all` invocations, concurrent `--all` startup without registration, scanner/bot startup & runtime crash cleanup, `TimeoutExpired` kill escalation, missing config errors without secrets, clean `KeyboardInterrupt` exit. |
| **End-to-End Mocked Pipeline** (all 6 modules) | `tests/test_e2e_pipeline.py` | 4 | Full 13-step synthetic flow (register → store → multi-face classroom scan → TTL duplicate prevention → mocked Sheets & backend POST → Telegram query → NLP → APIAdapter GET → formatted reply), exact PDF NLP/location examples (`"Hey, do you know where Rahul is right now?"`, `"Find Rahul."`, `{"location": "Cafeteria", "timestamp": "11:42 AM"}`), and graceful `404` fallback. |
| **Synthetic Fixtures** (`tests/fixtures/*`) | `tests/test_synthetic_fixtures.py` | 3 | Schema compatibility of `sample_embeddings.json` with `EmbeddingStore`/`FaceRecognizer`, schema & formatting compatibility of `sample_api_payloads.json`, positive verification that only `"Sample_Student_*"` identifiers are used. |

---

## 5. Exact Test Counts Summary

| Test Suite | Passed | Failed | Skipped |
| :--- | :---: | :---: | :---: |
| `tests/test_api_adapter.py` | 73 | 0 | 0 |
| `tests/test_nlp_parser.py` | 48 | 0 | 0 |
| `tests/test_classroom_scanner.py` | 37 | 0 | 0 |
| `tests/test_attendance_manager.py` | 35 | 0 | 0 |
| `tests/test_run_services.py` | 26 | 0 | 0 |
| `tests/test_main_bot.py` | 24 | 0 | 0 |
| `tests/test_register_students.py` | 23 | 0 | 0 |
| `tests/test_e2e_pipeline.py` | 4 | 0 | 0 |
| `tests/test_synthetic_fixtures.py` | 3 | 0 | 0 |
| **Total** | **273** | **0** | **0** |

---

## 6. Test Execution Command

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 7. Mocked vs. Live Testing Distinction

| Category | Status | Details |
| :--- | :--- | :--- |
| **Automated Unit, Component & Mocked E2E Tests** | **273 / 273 PASSED** | All logic, validation, concurrency, error-handling, and mocked transport/interface/E2E paths executed via `pytest`. |
| **Tests Requiring Real Hardware (Webcam / RTSP)** | **NOT EXECUTED (Pending)** | Live webcam capture, RTSP stream reconnection, and real multi-person classroom recognition require physical camera hardware. |
| **Tests Requiring Live Credentials** | **NOT EXECUTED (Pending)** | Live Google Sheets write/read (`test_gsheet.py`), live Telegram polling, and live OpenAI LLM queries require real credentials and were intentionally excluded from automated runs. |
| **Tests Requiring Tejas's Backend** | **NOT EXECUTED (Pending)** | Real HTTP calls against `GET /health`, `POST /api/v1/attendance/mark`, `GET /api/v1/bot/location/{student_name}`, and future embedding sync require Tejas's running FastAPI/PostgreSQL/Qdrant/Redis stack. |

---

## 8. Security and Privacy Testing

- Verified `main_bot.error_handler()` redacts `TELEGRAM_BOT_TOKEN` as `[REDACTED]` in logs.
- Verified unexpected backend exceptions do not expose internal error strings or credentials to Telegram users.
- Verified `TELEGRAM_ALLOWED_USER_IDS` blocks unauthorized users across `/start`, `/help`, and text messages without calling the backend.
- Verified `run_services.py` reports missing config cleanly without printing secret values.
- Verified `tests/test_synthetic_fixtures.py` and `tests/fixtures/*` contain only synthetic `"Sample_Student_*"` identifiers and orthogonal basis vectors, never real student data or private files.
- Verified `pytest.ini` (`testpaths = tests`) prevents `test_gsheet.py` from being collected or writing to the live Google Sheet.

---

## 9. Known Limitations

1. Only one real photograph per student is currently enrolled locally; real-world accuracy across pose, lighting, and distance variations has not been benchmarked.
2. Live threshold calibration (`RECOGNITION_THRESHOLD` default `0.85` vs. FaceNet512's standard ~`0.70` operating point) requires testing with multiple real photos per student.
3. `requirements.txt` passed `pip check` in the existing `.venv` but has not yet been tested in a fresh virtual environment.
4. Optional LangChain/OpenAI parsing was verified via mocks only (no live OpenAI API call).

---

## 10. Pending Integration Tests

1. End-to-end attendance logging from `classroom_scanner.py` → `attendance_manager.py` → live Google Sheets + Tejas's `POST /api/v1/attendance/mark`.
2. End-to-end Telegram bot query → `nlp_parser.py` → `api_adapter.py` → Tejas's `GET /api/v1/bot/location/{student_name}` → Telegram reply.
3. Student embedding synchronization from `register_students.py` to Tejas's Qdrant/FastAPI service once the contract is finalized.
4. Multi-person live classroom webcam and RTSP stream testing.
5. Four-member system integration testing (Kavya + Abhishek + Tejas + this module).

---

## 11. Final Test Summary

- **Executed**: 273 automated unit, component, and mocked E2E tests
- **Passed**: **273**
- **Failed**: **0**
- **Skipped**: **0**
- **Warnings**: **0**
