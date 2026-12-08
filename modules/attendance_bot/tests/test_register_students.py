"""
Automated tests for MCMT Student Face Registration.

All tests use mocked DeepFace responses, synthetic 512-dimensional
vectors, and temporary directories so real student photographs and
data/registered_embeddings.json are never modified.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.face_reid import register_students as reg


def _make_synthetic_embedding(seed: int = 0, dim: int = 512) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(loc=0.0, scale=1.0, size=dim).astype(np.float32)
    return vec.tolist()


def _create_dummy_image(path: Path, content: bytes = b"fake-jpeg-bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


# ============================================================
# generate_embedding() VALIDATION TESTS
# ============================================================


def test_generate_embedding_valid_and_deepface_config(monkeypatch, tmp_path):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "1.jpg")
    expected_vec = _make_synthetic_embedding(seed=1)

    mock_represent = MagicMock(return_value=[{"embedding": expected_vec}])
    monkeypatch.setattr(reg.DeepFace, "represent", mock_represent)

    result = reg.generate_embedding(img_path)

    assert isinstance(result, list)
    assert len(result) == 512
    assert np.allclose(result, expected_vec, atol=1e-6)

    mock_represent.assert_called_once_with(
        img_path=str(img_path),
        model_name="Facenet512",
        detector_backend="retinaface",
        enforce_detection=True,
        align=True,
        normalization="base",
    )


def test_generate_embedding_missing_image_raises_file_not_found(tmp_path):
    missing = tmp_path / "does_not_exist.jpg"
    with pytest.raises(FileNotFoundError):
        reg.generate_embedding(missing)


def test_generate_embedding_no_face_detected_raises(monkeypatch, tmp_path):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "no_face.jpg")
    monkeypatch.setattr(reg.DeepFace, "represent", MagicMock(return_value=[]))

    with pytest.raises(ValueError, match="No face detected"):
        reg.generate_embedding(img_path)


def test_generate_embedding_multiple_faces_raises(monkeypatch, tmp_path):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "group.jpg")
    vec1 = _make_synthetic_embedding(seed=10)
    vec2 = _make_synthetic_embedding(seed=20)
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=[{"embedding": vec1}, {"embedding": vec2}]),
    )

    with pytest.raises(ValueError, match="Expected exactly one face"):
        reg.generate_embedding(img_path)


@pytest.mark.parametrize("bad_dim", [128, 256, 511, 513])
def test_generate_embedding_invalid_dimensions_raises(
    monkeypatch, tmp_path, bad_dim
):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "bad_dim.jpg")
    bad_vec = _make_synthetic_embedding(seed=3, dim=bad_dim)
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=[{"embedding": bad_vec}]),
    )

    with pytest.raises(ValueError, match="Expected 512 dimensions"):
        reg.generate_embedding(img_path)


def test_generate_embedding_2d_vector_raises(monkeypatch, tmp_path):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "2d.jpg")
    two_d = [[0.1] * 512]
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=[{"embedding": two_d}]),
    )

    with pytest.raises(ValueError, match="one-dimensional"):
        reg.generate_embedding(img_path)


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_generate_embedding_nan_or_inf_raises(monkeypatch, tmp_path, bad_val):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "nonfinite.jpg")
    vec = _make_synthetic_embedding(seed=5)
    vec[42] = bad_val
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=[{"embedding": vec}]),
    )

    with pytest.raises(ValueError, match="invalid numerical values"):
        reg.generate_embedding(img_path)


def test_generate_embedding_zero_vector_raises(monkeypatch, tmp_path):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "zeros.jpg")
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=[{"embedding": [0.0] * 512}]),
    )

    with pytest.raises(ValueError, match="zero vector"):
        reg.generate_embedding(img_path)


@pytest.mark.parametrize(
    "malformed_result",
    [
        [{}],
        ["not-a-dict"],
        [{"embedding": ["not", "numbers"]}],
    ],
)
def test_generate_embedding_malformed_deepface_result_raises(
    monkeypatch, tmp_path, malformed_result
):
    img_path = _create_dummy_image(tmp_path / "StudentA" / "malformed.jpg")
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=malformed_result),
    )

    with pytest.raises(ValueError):
        reg.generate_embedding(img_path)


# ============================================================
# register_students() END-TO-END (MOCKED) TESTS
# ============================================================


def test_register_students_missing_directory_raises(tmp_path):
    missing_dir = tmp_path / "missing_students"
    out_file = tmp_path / "data" / "registered_embeddings.json"

    with pytest.raises(FileNotFoundError, match="Student images directory"):
        reg.register_students(
            students_dir=missing_dir,
            embeddings_file=out_file,
        )


def test_register_students_multiple_students_and_multiple_images(
    monkeypatch, tmp_path
):
    students_dir = tmp_path / "students"
    out_file = tmp_path / "data" / "registered_embeddings.json"

    _create_dummy_image(students_dir / "Alice" / "1.jpg")
    _create_dummy_image(students_dir / "Alice" / "2.png")
    _create_dummy_image(students_dir / "Alice" / "notes.txt", b"ignored")
    _create_dummy_image(students_dir / "Bob" / "1.jpeg")

    vec_map = {
        "1.jpg": _make_synthetic_embedding(seed=101),
        "2.png": _make_synthetic_embedding(seed=102),
        "1.jpeg": _make_synthetic_embedding(seed=201),
    }

    def fake_represent(img_path, **kwargs):
        name = Path(img_path).name
        return [{"embedding": vec_map[name]}]

    monkeypatch.setattr(reg.DeepFace, "represent", fake_represent)

    registered = reg.register_students(
        students_dir=students_dir,
        embeddings_file=out_file,
    )

    assert set(registered.keys()) == {"Alice", "Bob"}
    assert len(registered["Alice"]) == 2
    assert len(registered["Bob"]) == 1
    assert all(len(e) == 512 for e in registered["Alice"] + registered["Bob"])

    # Verify JSON compatibility with classroom_scanner.py
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert set(saved.keys()) == {"Alice", "Bob"}
    assert len(saved["Alice"]) == 2
    assert len(saved["Bob"]) == 1
    assert len(saved["Alice"][0]) == 512


def test_register_students_handles_corrupt_and_invalid_images_gracefully(
    monkeypatch, tmp_path
):
    students_dir = tmp_path / "students"
    out_file = tmp_path / "data" / "registered_embeddings.json"

    _create_dummy_image(students_dir / "Alice" / "good.jpg")
    _create_dummy_image(students_dir / "Alice" / "corrupt.jpg")
    _create_dummy_image(students_dir / "Bob" / "no_face.jpg")
    (students_dir / "EmptyStudent").mkdir(parents=True)

    good_vec = _make_synthetic_embedding(seed=301)

    def fake_represent(img_path, **kwargs):
        name = Path(img_path).name
        if name == "good.jpg":
            return [{"embedding": good_vec}]
        if name == "corrupt.jpg":
            raise RuntimeError("Corrupt image file")
        return []

    monkeypatch.setattr(reg.DeepFace, "represent", fake_represent)

    registered = reg.register_students(
        students_dir=students_dir,
        embeddings_file=out_file,
    )

    assert list(registered.keys()) == ["Alice"]
    assert len(registered["Alice"]) == 1
    assert out_file.is_file()


def test_register_students_does_not_overwrite_existing_file_when_all_fail(
    monkeypatch, tmp_path
):
    students_dir = tmp_path / "students"
    out_file = tmp_path / "data" / "registered_embeddings.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    original_content = json.dumps({"ExistingStudent": [[0.5] * 512]})
    out_file.write_text(original_content, encoding="utf-8")

    _create_dummy_image(students_dir / "BadStudent" / "1.jpg")
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(side_effect=ValueError("Face could not be detected")),
    )

    registered = reg.register_students(
        students_dir=students_dir,
        embeddings_file=out_file,
    )

    assert registered == {}
    assert out_file.read_text(encoding="utf-8") == original_content


# ============================================================
# ATOMIC SAVE & BACKEND SYNC HOOK TESTS
# ============================================================


def test_save_embeddings_atomic_preserves_existing_file_on_write_error(
    monkeypatch, tmp_path
):
    out_file = tmp_path / "data" / "registered_embeddings.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    original_content = json.dumps({"Existing": [[0.25] * 512]})
    out_file.write_text(original_content, encoding="utf-8")

    # NaN fails json.dump(..., allow_nan=False)
    bad_data = {"Broken": [[float("nan")] * 512]}

    with pytest.raises(ValueError):
        reg.save_embeddings(bad_data, embeddings_file=out_file)

    # Original file must remain intact and no .tmp files left behind.
    assert out_file.read_text(encoding="utf-8") == original_content
    leftover_tmp = list(out_file.parent.glob("*.tmp"))
    assert leftover_tmp == []


def test_register_students_calls_optional_backend_sync_hook(
    monkeypatch, tmp_path
):
    students_dir = tmp_path / "students"
    out_file = tmp_path / "data" / "registered_embeddings.json"
    _create_dummy_image(students_dir / "Alice" / "1.jpg")

    vec = _make_synthetic_embedding(seed=401)
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=[{"embedding": vec}]),
    )

    sync_mock = MagicMock()
    registered = reg.register_students(
        students_dir=students_dir,
        embeddings_file=out_file,
        backend_sync=sync_mock,
    )

    sync_mock.sync_embeddings.assert_called_once_with(registered)


def test_register_students_backend_sync_failure_preserves_local_json(
    monkeypatch, tmp_path
):
    students_dir = tmp_path / "students"
    out_file = tmp_path / "data" / "registered_embeddings.json"
    _create_dummy_image(students_dir / "Alice" / "1.jpg")

    vec = _make_synthetic_embedding(seed=402)
    monkeypatch.setattr(
        reg.DeepFace,
        "represent",
        MagicMock(return_value=[{"embedding": vec}]),
    )

    sync_mock = MagicMock()
    sync_mock.sync_embeddings.side_effect = RuntimeError("Backend offline")

    registered = reg.register_students(
        students_dir=students_dir,
        embeddings_file=out_file,
        backend_sync=sync_mock,
    )

    assert "Alice" in registered
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert "Alice" in saved
