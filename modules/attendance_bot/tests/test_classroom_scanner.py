"""
Automated unit tests for Classroom Face Recognition Scanner.

All tests use synthetic 512-dimensional embeddings, mocked DeepFace
responses, mocked OpenCV camera/window calls, and a mocked
AttendanceManager. No webcam, real student photos, Google Sheets,
or backend services are used.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.face_reid import classroom_scanner as cs


def _unit_vector(dim: int = 512, index: int = 0) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _make_store_from_dict(
    tmp_path: Path,
    data: dict[str, list[list[float]]],
) -> cs.EmbeddingStore:
    emb_file = tmp_path / "synthetic_embeddings.json"
    emb_file.write_text(json.dumps(data), encoding="utf-8")
    store = cs.EmbeddingStore(embeddings_file=emb_file)
    store.load()
    return store


def _dummy_frame(height: int = 480, width: int = 640) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


# ============================================================
# CAMERA SOURCE PARSING
# ============================================================


@pytest.mark.parametrize(
    "raw,expected",
    [
        (0, 0),
        (2, 2),
        ("0", 0),
        ("  1  ", 1),
        ("rtsp://user:pass@192.168.1.10:554/stream", "rtsp://user:pass@192.168.1.10:554/stream"),
    ],
)
def test_parse_camera_source_valid(raw, expected):
    assert cs.parse_camera_source(raw) == expected


@pytest.mark.parametrize("bad_source", ["", "   ", -1, True, False, None])
def test_parse_camera_source_invalid(bad_source):
    with pytest.raises(ValueError):
        cs.parse_camera_source(bad_source)  # type: ignore[arg-type]


# ============================================================
# EMBEDDING STORE VALIDATION & NORMALIZATION
# ============================================================


def test_embedding_store_validates_dimensions_and_normalizes(tmp_path):
    valid_vec = (np.ones(512, dtype=np.float32) * 3.0).tolist()
    bad_dim_vec = [1.0] * 128
    zero_vec = [0.0] * 512

    store = _make_store_from_dict(
        tmp_path,
        {
            "Alice": [valid_vec, bad_dim_vec, zero_vec],
            "InvalidOnly": [bad_dim_vec],
        },
    )

    assert list(store.embeddings.keys()) == ["Alice"]
    assert len(store.embeddings["Alice"]) == 1
    loaded_vec = store.embeddings["Alice"][0]
    assert loaded_vec.shape == (512,)
    assert math.isclose(float(np.linalg.norm(loaded_vec)), 1.0, abs_tol=1e-5)


def test_embedding_store_rejects_missing_file(tmp_path):
    store = cs.EmbeddingStore(embeddings_file=tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        store.load()


def test_embedding_store_rejects_all_invalid_embeddings(tmp_path):
    emb_file = tmp_path / "bad.json"
    emb_file.write_text(
        json.dumps({"Alice": [[0.0] * 512, [1.0] * 10]}),
        encoding="utf-8",
    )
    store = cs.EmbeddingStore(embeddings_file=emb_file)
    with pytest.raises(ValueError, match="No valid student embeddings"):
        store.load()


# ============================================================
# COSINE SIMILARITY
# ============================================================


def test_cosine_similarity_properties():
    v1 = _unit_vector(512, 0)
    v2 = _unit_vector(512, 1)
    v_neg = -v1
    v_zero = np.zeros(512, dtype=np.float32)

    assert math.isclose(cs.FaceRecognizer.cosine_similarity(v1, v1 * 5.0), 1.0, abs_tol=1e-6)
    assert math.isclose(cs.FaceRecognizer.cosine_similarity(v1, v2), 0.0, abs_tol=1e-6)
    assert math.isclose(cs.FaceRecognizer.cosine_similarity(v1, v_neg), -1.0, abs_tol=1e-6)
    assert cs.FaceRecognizer.cosine_similarity(v1, v_zero) == 0.0


# ============================================================
# RECOGNITION: MATCH, UNKNOWN, AMBIGUOUS
# ============================================================


def test_recognize_matches_correct_registered_student(tmp_path):
    v_alice = _unit_vector(512, 0)
    v_bob = _unit_vector(512, 1)
    store = _make_store_from_dict(
        tmp_path,
        {"Alice": [v_alice.tolist()], "Bob": [v_bob.tolist()]},
    )

    recognizer = cs.FaceRecognizer(
        embedding_store=store,
        threshold=0.85,
        ambiguity_margin=0.05,
    )

    # Close to Alice (~0.98 similarity)
    live = 0.98 * v_alice + 0.199 * _unit_vector(512, 2)
    live = live / np.linalg.norm(live)

    name, sim = recognizer.recognize(live)
    assert name == "Alice"
    assert sim >= 0.95


def test_recognize_rejects_unknown_below_threshold(tmp_path):
    v_alice = _unit_vector(512, 0)
    store = _make_store_from_dict(tmp_path, {"Alice": [v_alice.tolist()]})

    recognizer = cs.FaceRecognizer(
        embedding_store=store,
        threshold=0.85,
    )

    # Orthogonal vector -> similarity 0.0
    unknown_vec = _unit_vector(512, 10)
    name, sim = recognizer.recognize(unknown_vec)
    assert name == "Unknown"
    assert sim < 0.85


def test_recognize_rejects_ambiguous_identity_between_two_students(tmp_path):
    # Construct Alice and Bob close enough that a midpoint vector scores ~0.92 for both.
    base = _unit_vector(512, 0)
    delta_a = _unit_vector(512, 1)
    delta_b = _unit_vector(512, 2)

    v_alice = 0.93 * base + 0.367 * delta_a
    v_bob = 0.91 * base + 0.415 * delta_b

    store = _make_store_from_dict(
        tmp_path,
        {"Alice": [v_alice.tolist()], "Bob": [v_bob.tolist()]},
    )

    recognizer = cs.FaceRecognizer(
        embedding_store=store,
        threshold=0.85,
        ambiguity_margin=0.05,
    )

    # Gap between Alice (0.93) and Bob (0.91) is 0.02 < 0.05 -> must reject as Unknown!
    name, sim = recognizer.recognize(base)
    assert name == "Unknown"
    assert sim >= 0.90


def test_recognize_multiple_embeddings_same_student_not_ambiguous(tmp_path):
    v_alice_1 = _unit_vector(512, 0)
    v_alice_2 = 0.99 * _unit_vector(512, 0) + 0.14 * _unit_vector(512, 3)
    v_bob = _unit_vector(512, 1)

    store = _make_store_from_dict(
        tmp_path,
        {
            "Alice": [v_alice_1.tolist(), v_alice_2.tolist()],
            "Bob": [v_bob.tolist()],
        },
    )

    recognizer = cs.FaceRecognizer(
        embedding_store=store,
        threshold=0.85,
        ambiguity_margin=0.05,
    )

    name, sim = recognizer.recognize(v_alice_1)
    assert name == "Alice"
    assert math.isclose(sim, 1.0, abs_tol=1e-5)


# ============================================================
# GENERATE EMBEDDINGS: CONSISTENCY, FALLBACK & MULTI-FACE
# ============================================================


def test_generate_embeddings_uses_consistent_deepface_config(monkeypatch, tmp_path):
    store = _make_store_from_dict(tmp_path, {"Alice": [_unit_vector(512, 0).tolist()]})
    recognizer = cs.FaceRecognizer(embedding_store=store)
    frame = _dummy_frame()

    mock_represent = MagicMock(
        return_value=[
            {
                "embedding": (_unit_vector(512, 0) * 10.0).tolist(),
                "facial_area": {"x": 100, "y": 80, "w": 120, "h": 140},
                "face_confidence": 0.99,
            }
        ]
    )
    monkeypatch.setattr(cs.DeepFace, "represent", mock_represent)

    faces = recognizer.generate_embeddings(frame)

    assert len(faces) == 1
    assert math.isclose(float(np.linalg.norm(faces[0]["embedding"])), 1.0, abs_tol=1e-5)
    mock_represent.assert_called_once_with(
        img_path=frame,
        model_name="Facenet512",
        detector_backend="retinaface",
        enforce_detection=False,
        align=True,
        normalization="base",
    )


@pytest.mark.parametrize("bad_conf", [0, 0.0, -0.1, 0.25, float("nan"), "bad"])
def test_generate_embeddings_rejects_zero_or_low_confidence_faces(
    monkeypatch, tmp_path, bad_conf
):
    store = _make_store_from_dict(tmp_path, {"Alice": [_unit_vector(512, 0).tolist()]})
    recognizer = cs.FaceRecognizer(embedding_store=store, min_face_confidence=0.50)

    monkeypatch.setattr(
        cs.DeepFace,
        "represent",
        MagicMock(
            return_value=[
                {
                    "embedding": _unit_vector(512, 0).tolist(),
                    "facial_area": {"x": 100, "y": 80, "w": 120, "h": 140},
                    "face_confidence": bad_conf,
                }
            ]
        ),
    )

    assert recognizer.generate_embeddings(_dummy_frame()) == []


def test_generate_embeddings_rejects_full_frame_fallback(monkeypatch, tmp_path):
    store = _make_store_from_dict(tmp_path, {"Alice": [_unit_vector(512, 0).tolist()]})
    recognizer = cs.FaceRecognizer(embedding_store=store)
    frame = _dummy_frame(height=480, width=640)

    # Full-frame fallback box covering 100% of frame (even if confidence omitted)
    monkeypatch.setattr(
        cs.DeepFace,
        "represent",
        MagicMock(
            return_value=[
                {
                    "embedding": _unit_vector(512, 0).tolist(),
                    "facial_area": {"x": 0, "y": 0, "w": 640, "h": 480},
                }
            ]
        ),
    )

    assert recognizer.generate_embeddings(frame) == []


@pytest.mark.parametrize(
    "bad_box",
    [
        None,
        "invalid",
        {"x": 10, "y": 10, "w": 0, "h": 100},
        {"x": 10, "y": 10, "w": 100, "h": -5},
        {"x": 10, "y": 10},
    ],
)
def test_generate_embeddings_rejects_invalid_bounding_boxes(
    monkeypatch, tmp_path, bad_box
):
    store = _make_store_from_dict(tmp_path, {"Alice": [_unit_vector(512, 0).tolist()]})
    recognizer = cs.FaceRecognizer(embedding_store=store)

    monkeypatch.setattr(
        cs.DeepFace,
        "represent",
        MagicMock(
            return_value=[
                {
                    "embedding": _unit_vector(512, 0).tolist(),
                    "facial_area": bad_box,
                    "face_confidence": 0.95,
                }
            ]
        ),
    )

    assert recognizer.generate_embeddings(_dummy_frame()) == []


def test_multiple_faces_in_one_frame_recognized_independently(
    monkeypatch, tmp_path
):
    v_alice = _unit_vector(512, 0)
    v_bob = _unit_vector(512, 1)
    v_unknown = _unit_vector(512, 2)

    store = _make_store_from_dict(
        tmp_path,
        {"Alice": [v_alice.tolist()], "Bob": [v_bob.tolist()]},
    )
    recognizer = cs.FaceRecognizer(embedding_store=store, threshold=0.85)
    attendance_mock = MagicMock()
    attendance_mock.mark_attendance.return_value = True

    scanner = cs.ClassroomScanner(
        attendance_manager=attendance_mock,
        camera_source=0,
        frame_skip=1,
        camera_id="cam_test",
    )

    frame = _dummy_frame()
    fake_cap = MagicMock()
    fake_cap.read.return_value = (True, frame)
    scanner.cap = fake_cap

    monkeypatch.setattr(
        cs.DeepFace,
        "represent",
        MagicMock(
            return_value=[
                {
                    "embedding": v_alice.tolist(),
                    "facial_area": {"x": 20, "y": 30, "w": 100, "h": 100},
                    "face_confidence": 0.99,
                },
                {
                    "embedding": v_unknown.tolist(),
                    "facial_area": {"x": 200, "y": 30, "w": 100, "h": 100},
                    "face_confidence": 0.97,
                },
                {
                    "embedding": v_bob.tolist(),
                    "facial_area": {"x": 400, "y": 30, "w": 100, "h": 100},
                    "face_confidence": 0.98,
                },
            ]
        ),
    )
    monkeypatch.setattr(cs.cv2, "imshow", MagicMock())
    monkeypatch.setattr(cs.cv2, "waitKey", MagicMock(return_value=ord("q")))

    scanner.run(recognizer=recognizer)

    assert len(scanner.last_results) == 3
    names = [r["student_name"] for r in scanner.last_results]
    boxes = [r["facial_area"] for r in scanner.last_results]
    assert names == ["Alice", "Unknown", "Bob"]
    assert boxes[0]["x"] == 20 and boxes[1]["x"] == 200 and boxes[2]["x"] == 400

    # Attendance must be called ONLY for Alice and Bob, never for Unknown
    called_students = [
        call.kwargs["student_name"]
        for call in attendance_mock.mark_attendance.call_args_list
    ]
    assert called_students == ["Alice", "Bob"]


# ============================================================
# CAMERA FAILURE TOLERANCE, DRAW & CLEANUP
# ============================================================


def test_camera_transient_failures_recover_and_limit_stops(monkeypatch, tmp_path):
    store = _make_store_from_dict(tmp_path, {"Alice": [_unit_vector(512, 0).tolist()]})
    recognizer = cs.FaceRecognizer(embedding_store=store)
    attendance_mock = MagicMock()

    scanner = cs.ClassroomScanner(
        attendance_manager=attendance_mock,
        camera_source=0,
        frame_skip=5,
        max_read_failures=3,
    )

    frame = _dummy_frame()
    fake_cap = MagicMock()
    # 2 failures -> 1 success (resets counter) -> 3 consecutive failures (stops loop)
    fake_cap.read.side_effect = [
        (False, None),
        (False, None),
        (True, frame),
        (False, None),
        (False, None),
        (False, None),
    ]
    scanner.cap = fake_cap

    monkeypatch.setattr(cs.cv2, "imshow", MagicMock())
    monkeypatch.setattr(cs.cv2, "waitKey", MagicMock(return_value=0))

    scanner.run(recognizer=recognizer)

    assert scanner.frame_count == 1
    assert fake_cap.read.call_count == 6


def test_camera_release_cleans_up_resources(monkeypatch):
    attendance_mock = MagicMock()
    scanner = cs.ClassroomScanner(attendance_manager=attendance_mock)

    fake_cap = MagicMock()
    scanner.cap = fake_cap
    destroy_mock = MagicMock()
    monkeypatch.setattr(cs.cv2, "destroyAllWindows", destroy_mock)

    scanner.release()

    fake_cap.release.assert_called_once()
    assert scanner.cap is None
    destroy_mock.assert_called_once()


def test_draw_result_uses_distinct_colors_and_handles_invalid_boxes(monkeypatch):
    rect_mock = MagicMock()
    text_mock = MagicMock()
    monkeypatch.setattr(cs.cv2, "rectangle", rect_mock)
    monkeypatch.setattr(cs.cv2, "putText", text_mock)

    frame = _dummy_frame()

    # Known -> green (0, 255, 0)
    cs.ClassroomScanner.draw_result(
        frame, "Alice", 0.95, {"x": 10, "y": 20, "w": 80, "h": 90}
    )
    # Unknown -> red (0, 0, 255)
    cs.ClassroomScanner.draw_result(
        frame, "Unknown", 0.42, {"x": 150, "y": 20, "w": 80, "h": 90}
    )
    # Invalid box -> ignored
    cs.ClassroomScanner.draw_result(
        frame, "Alice", 0.95, {"x": 10, "y": 20, "w": 0, "h": 90}
    )

    assert rect_mock.call_count == 2
    assert rect_mock.call_args_list[0].args[3] == (0, 255, 0)
    assert rect_mock.call_args_list[1].args[3] == (0, 0, 255)


def test_process_recognition_ignores_unknown_and_handles_attendance_error():
    attendance_mock = MagicMock()
    attendance_mock.mark_attendance.side_effect = RuntimeError("Sheets error")
    scanner = cs.ClassroomScanner(attendance_manager=attendance_mock)

    # Unknown must not call attendance_manager at all
    scanner.process_recognition("Unknown", 0.50)
    attendance_mock.mark_attendance.assert_not_called()

    # Known student calls attendance_manager; exception is caught safely
    scanner.process_recognition("Alice", 0.92)
    attendance_mock.mark_attendance.assert_called_once_with(
        student_name="Alice",
        confidence=0.92,
        camera_id=scanner.camera_id,
    )
