"""
Validation tests for reusable synthetic fixtures under tests/fixtures/.

Ensures the sample files remain schema-compatible with project modules
and contain only clearly fictional data (never real student names or
biometric embeddings).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.bot.main_bot import format_location_response
from src.face_reid.classroom_scanner import EmbeddingStore, FaceRecognizer


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_EMBEDDINGS_FILE = FIXTURES_DIR / "sample_embeddings.json"
SAMPLE_PAYLOADS_FILE = FIXTURES_DIR / "sample_api_payloads.json"


def test_sample_embeddings_fixture_loads_and_matches():
    store = EmbeddingStore(embeddings_file=SAMPLE_EMBEDDINGS_FILE)
    store.load()

    assert set(store.embeddings.keys()) == {
        "Sample_Student_A",
        "Sample_Student_B",
    }

    recognizer = FaceRecognizer(embedding_store=store, threshold=0.85)
    query = np.zeros(512, dtype=np.float32)
    query[0] = 1.0

    name, sim = recognizer.recognize(query)
    assert name == "Sample_Student_A"
    assert sim >= 0.99


def test_sample_api_payloads_fixture_schema_and_bot_formatting():
    payloads = json.loads(SAMPLE_PAYLOADS_FILE.read_text(encoding="utf-8"))

    attendance = payloads["attendance_event"]
    assert set(attendance.keys()) == {
        "student_name",
        "confidence",
        "camera_id",
        "timestamp",
    }

    location_resp = payloads["location_response"]
    formatted = format_location_response(
        location_resp["student_name"],
        location_resp,
    )
    assert "Sample_Student_A" in formatted
    assert "Sample Library" in formatted


def test_fixtures_use_only_synthetic_student_identifiers():
    embeddings = json.loads(SAMPLE_EMBEDDINGS_FILE.read_text(encoding="utf-8"))
    payloads = json.loads(SAMPLE_PAYLOADS_FILE.read_text(encoding="utf-8"))

    assert embeddings
    assert all(name.startswith("Sample_Student_") for name in embeddings)
    assert payloads["attendance_event"]["student_name"].startswith("Sample_Student_")
    assert payloads["location_response"]["student_name"].startswith("Sample_Student_")
    assert payloads["google_sheets_row"][0].startswith("Sample_Student_")
