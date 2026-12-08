"""
End-to-End Mocked Pipeline Integration Tests
=============================================

Tests the complete synthetic data flow across all six assigned modules
without touching real student photos, real biometric embeddings, real
Google Sheets, live Telegram servers, physical cameras, or Tejas's live
FastAPI backend:

    1. Register fictional students (register_students.py)
    2. Save & load 512-d synthetic embeddings (EmbeddingStore)
    3. Simulate multi-face classroom camera frame (classroom_scanner.py)
    4. Match faces & reject unknown/ambiguous faces (FaceRecognizer)
    5. Mark attendance with TTLCache duplicate prevention (attendance_manager.py)
    6. Verify Google Sheets row & mocked backend POST payload
    7. Simulate Telegram user query (main_bot.py)
    8. Extract intent & student name (nlp_parser.py)
    9. Query mocked FastAPI location endpoint (api_adapter.py)
   10. Verify formatted Telegram response (including 404 fallback)
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest

from src.bot import main_bot
from src.bot.nlp_parser import parse_query
from src.face_reid import classroom_scanner as cs
from src.face_reid import register_students as reg
from src.logic import attendance_manager as am
from src.networking.api_adapter import APIAdapter


def _basis_vector(index: int, dim: int = 512) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


@pytest.mark.asyncio
async def test_full_synthetic_e2e_pipeline_registration_to_telegram_reply(
    monkeypatch, tmp_path
):
    """
    Exercise the full 13-step synthetic pipeline from student registration
    through classroom recognition, TTL-cached attendance, NLP parsing,
    mocked FastAPI location lookup, and Telegram reply formatting.
    """

    # ------------------------------------------------------------
    # STEP 1-3: Register fictional students into temporary JSON
    # ------------------------------------------------------------
    students_dir = tmp_path / "students"
    embeddings_file = tmp_path / "data" / "registered_embeddings.json"

    img_a = students_dir / "Sample_Student_A" / "1.jpg"
    img_b = students_dir / "Sample_Student_B" / "1.jpg"
    img_a.parent.mkdir(parents=True, exist_ok=True)
    img_b.parent.mkdir(parents=True, exist_ok=True)
    img_a.write_bytes(b"synthetic-image-a")
    img_b.write_bytes(b"synthetic-image-b")

    vec_a = _basis_vector(0)
    vec_b = _basis_vector(1)
    vec_unknown = _basis_vector(2)

    def fake_register_represent(img_path, **kwargs):
        if "Sample_Student_A" in str(img_path):
            return [{"embedding": vec_a}]
        return [{"embedding": vec_b}]

    monkeypatch.setattr(reg.DeepFace, "represent", fake_register_represent)

    registered = reg.register_students(
        students_dir=students_dir,
        embeddings_file=embeddings_file,
    )
    assert set(registered.keys()) == {"Sample_Student_A", "Sample_Student_B"}
    assert embeddings_file.is_file()

    # ------------------------------------------------------------
    # STEP 4-8: Classroom scanner -> AttendanceManager -> Sheets & Backend
    # ------------------------------------------------------------
    store = cs.EmbeddingStore(embeddings_file=embeddings_file)
    store.load()
    recognizer = cs.FaceRecognizer(
        embedding_store=store,
        threshold=0.85,
        ambiguity_margin=0.05,
    )

    recorded_sheet_events: list[am.AttendanceEvent] = []
    sheets_mock = MagicMock()
    sheets_mock.mark_attendance.side_effect = (
        lambda event: recorded_sheet_events.append(event)
    )

    recorded_backend_payloads: list[dict] = []

    def fake_httpx_post(url, json=None, timeout=None):
        recorded_backend_payloads.append({"url": url, "json": json})
        req = httpx.Request("POST", url)
        return httpx.Response(200, request=req, json={"ok": True})

    monkeypatch.setattr(am.httpx, "post", fake_httpx_post)

    backend_client = am.AttendanceBackendClient(
        base_url="http://testserver",
        timeout=5.0,
        max_retries=1,
        retry_delay=0.0,
    )
    attendance_mgr = am.AttendanceManager(
        sheets_service=sheets_mock,
        backend_client=backend_client,
        cache_ttl=3600.0,
    )

    scanner = cs.ClassroomScanner(
        attendance_manager=attendance_mgr,
        camera_source=0,
        frame_skip=1,
        camera_id="CAM_SAMPLE_01",
    )

    # Simulate 2 consecutive frames containing Sample_Student_A + an Unknown face
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    fake_cap = MagicMock()
    fake_cap.read.side_effect = [(True, frame), (True, frame)]
    scanner.cap = fake_cap

    monkeypatch.setattr(
        cs.DeepFace,
        "represent",
        MagicMock(
            return_value=[
                {
                    "embedding": vec_a,
                    "facial_area": {"x": 50, "y": 50, "w": 120, "h": 120},
                    "face_confidence": 0.99,
                },
                {
                    "embedding": vec_unknown,
                    "facial_area": {"x": 300, "y": 50, "w": 120, "h": 120},
                    "face_confidence": 0.96,
                },
            ]
        ),
    )
    monkeypatch.setattr(cs.cv2, "imshow", MagicMock())
    # First frame continues (0), second frame quits ('q')
    monkeypatch.setattr(cs.cv2, "waitKey", MagicMock(side_effect=[0, ord("q")]))

    scanner.run(recognizer=recognizer)

    # Duplicate prevention: Sample_Student_A detected twice, logged ONCE; Unknown ignored
    assert len(recorded_sheet_events) == 1
    assert recorded_sheet_events[0].student_name == "Sample_Student_A"
    assert recorded_sheet_events[0].camera_id == "CAM_SAMPLE_01"

    assert len(recorded_backend_payloads) == 1
    assert recorded_backend_payloads[0]["url"] == (
        "http://testserver/api/v1/attendance/mark"
    )
    assert recorded_backend_payloads[0]["json"]["student_name"] == (
        "Sample_Student_A"
    )
    assert recorded_backend_payloads[0]["json"]["camera_id"] == "CAM_SAMPLE_01"

    # ------------------------------------------------------------
    # STEP 9-13: Telegram message -> NLP -> APIAdapter -> Formatted reply
    # ------------------------------------------------------------
    def mock_location_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/bot/location/Sample_Student_A":
            return httpx.Response(
                200,
                json={
                    "location": "Sample Library",
                    "timestamp": "2026-01-01T09:05:00+00:00",
                },
            )
        return httpx.Response(404, json={"detail": "Not found"})

    adapter = APIAdapter(
        base_url="http://testserver",
        transport=httpx.MockTransport(mock_location_handler),
    )

    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", {42})
    monkeypatch.setattr(
        main_bot, "get_student_location", adapter.get_student_location
    )

    reply_mock = AsyncMock()
    update = SimpleNamespace(
        message=SimpleNamespace(
            text="Where was Sample_Student_A last seen?",
            reply_text=reply_mock,
        ),
        effective_user=SimpleNamespace(id=42),
    )

    await main_bot.handle_message(update, SimpleNamespace(error=None))

    final_reply = reply_mock.await_args_list[-1].args[0]
    assert "Student: Sample_Student_A" in final_reply
    assert "Last known location: Sample Library" in final_reply
    assert "2026-01-01T09:05:00+00:00" in final_reply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pdf_message",
    [
        "Hey, do you know where Rahul is right now?",
        "Find Rahul.",
    ],
)
async def test_pdf_exact_telegram_nlp_and_location_example(
    monkeypatch, pdf_message
):
    """
    Verify the exact NLP query examples and mocked Redis response shape
    documented in the original project PDF (Pages 2-3).
    """

    parsed = parse_query(pdf_message)
    assert parsed.intent == "locate_person"
    assert parsed.student_name == "Rahul"
    assert parsed.needs_clarification is False

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/v1/bot/location/Rahul"
        return httpx.Response(
            200,
            json={"location": "Cafeteria", "timestamp": "11:42 AM"},
        )

    adapter = APIAdapter(
        base_url="http://testserver",
        transport=httpx.MockTransport(handler),
    )

    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    monkeypatch.setattr(
        main_bot, "get_student_location", adapter.get_student_location
    )

    reply_mock = AsyncMock()
    update = SimpleNamespace(
        message=SimpleNamespace(text=pdf_message, reply_text=reply_mock),
        effective_user=SimpleNamespace(id=100),
    )

    await main_bot.handle_message(update, SimpleNamespace(error=None))

    final_reply = reply_mock.await_args_list[-1].args[0]
    assert "Student: Rahul" in final_reply
    assert "Last known location: Cafeteria" in final_reply
    assert "11:42 AM" in final_reply


@pytest.mark.asyncio
async def test_e2e_telegram_404_returns_polite_fallback_without_crashing(
    monkeypatch,
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Not tracked today"})

    adapter = APIAdapter(
        base_url="http://testserver",
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    monkeypatch.setattr(
        main_bot, "get_student_location", adapter.get_student_location
    )

    reply_mock = AsyncMock()
    update = SimpleNamespace(
        message=SimpleNamespace(
            text="Where is Sample_Student_B?",
            reply_text=reply_mock,
        ),
        effective_user=SimpleNamespace(id=100),
    )

    await main_bot.handle_message(update, SimpleNamespace(error=None))

    final_reply = reply_mock.await_args_list[-1].args[0]
    assert "No location information" in final_reply
    assert "Sample_Student_B" in final_reply
