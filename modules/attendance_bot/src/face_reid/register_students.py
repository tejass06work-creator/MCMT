
"""
MCMT Student Face Registration
------------------------------
1. Reads student photographs from individual folders.
2. Detects faces using RetinaFace.
3. Generates 512-dimensional FaceNet embeddings.
4. Validates every embedding.
5. Saves registered embeddings safely to JSON.

Expected folder structure:

MCMT_Face_Attendance_NLP/
|
|-- src/
|   |-- face_reid/
|       |-- register_students.py
|       |-- students/
|           |-- Vinuthna/
|           |   |-- 1.jpg
|           |   |-- 2.jpg
|           |
|           |-- Kavya/
|               |-- 1.jpg
|
|-- data/
    |-- registered_embeddings.json
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile

from pathlib import Path
from typing import Dict, Optional, Protocol

# Enforce CPU-only TensorFlow/DeepFace and legacy Keras before importing DeepFace.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
from deepface import DeepFace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STUDENTS_DIR = (
    PROJECT_ROOT
    / "src"
    / "face_reid"
    / "students"
)

EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "data"
    / "registered_embeddings.json"
)

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "retinaface"
ALIGN_FACES = True
NORMALIZATION = "base"

EXPECTED_EMBEDDING_DIMENSION = 512

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("student_registration")


# ============================================================
# FUTURE BACKEND SYNC INTERFACE
# ============================================================

class EmbeddingSyncBackend(Protocol):
    """
    Integration hook for synchronizing registered student embeddings
    with Tejas's central FastAPI/Qdrant backend.
    """

    def sync_embeddings(
        self,
        registered_students: dict[str, list[list[float]]],
    ) -> None:
        """Send validated student embeddings to the backend."""
        ...


_ROLL_PREFIX_RE = re.compile(r"^([0-9A-Za-z]*\d[0-9A-Za-z]*)[_-](.+)$")


def l2_normalize_vector(vector: list[float]) -> list[float]:
    """Return an L2-normalized 512-D float list."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.all(np.isfinite(arr)):
        raise ValueError("Cannot normalize zero or non-finite embedding vector.")
    return (arr / norm).tolist()


def parse_student_folder_name(
    folder_name: str,
    roll_map: Optional[Dict[str, str]] = None,
) -> tuple[str, Optional[str]]:
    """Extract (student_name, roll_number) from '<ROLL>_<NAME>' or an explicit roll map."""
    cleaned = folder_name.strip()
    match = _ROLL_PREFIX_RE.match(cleaned)
    if match:
        roll_no, name = match.group(1).strip(), match.group(2).strip()
        return name, roll_no

    if roll_map:
        for key, val in roll_map.items():
            if key.strip().lower() == cleaned.lower():
                return cleaned, val.strip()

    return cleaned, None


class BackendEmbeddingSync:
    """Concrete EmbeddingSyncBackend syncing students & 512-D faces to FastAPI + Qdrant."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        roll_map: Optional[Dict[str, str]] = None,
    ) -> None:
        from clients.dev3_attendance_bot_client import AttendanceBotClient
        from config.loader import get_api_base_url

        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.roll_map = dict(roll_map or {})
        self._client_cls = AttendanceBotClient

    def sync_embeddings(
        self,
        registered_students: dict[str, list[list[float]]],
    ) -> None:
        import httpx

        with self._client_cls(base_url=self.base_url, timeout=15.0) as client:
            for raw_key, vectors in registered_students.items():
                student_name, roll_no = parse_student_folder_name(raw_key, self.roll_map)
                if not roll_no:
                    roll_no = f"ROLL_{student_name.upper().replace(' ', '_')}"

                try:
                    client.register_student(name=student_name, roll_number=roll_no)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 400:
                        raise

                for vec in vectors:
                    norm_vec = l2_normalize_vector(vec)
                    client.register_face(
                        roll_number=roll_no,
                        name=student_name,
                        face_vector=norm_vec,
                    )


# ============================================================
# FACE EMBEDDING GENERATION
# ============================================================

def generate_embedding(image_path: Path) -> list[float]:
    """
    Generate one FaceNet512 embedding from an image.

    Exactly one face must be detected.

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If zero or multiple faces are detected,
                    or if the embedding is invalid.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    results = DeepFace.represent(
        img_path=str(image_path),
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=True,
        align=ALIGN_FACES,
        normalization=NORMALIZATION,
    )

    # DeepFace returns a list of detected face representations.
    if not isinstance(results, list) or not results:
        raise ValueError("No face detected in the image.")

    if len(results) != 1:
        raise ValueError(
            f"Expected exactly one face, "
            f"but detected {len(results)} faces."
        )

    face_result = results[0]

    if not isinstance(face_result, dict) or "embedding" not in face_result:
        raise ValueError("Malformed face representation returned by DeepFace.")

    try:
        embedding = np.asarray(
            face_result["embedding"],
            dtype=np.float32,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Embedding contains non-numeric or malformed values."
        ) from error

    # Validate dimensions.
    if embedding.ndim != 1:
        raise ValueError(
            "Embedding must be a one-dimensional vector."
        )

    if embedding.shape[0] != EXPECTED_EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_EMBEDDING_DIMENSION} dimensions, "
            f"received {embedding.shape[0]}."
        )

    # Reject NaN and infinity values.
    if not np.all(np.isfinite(embedding)):
        raise ValueError(
            "Embedding contains invalid numerical values."
        )

    # Reject zero vectors.
    if float(np.linalg.norm(embedding)) == 0.0:
        raise ValueError("Embedding is a zero vector.")

    return embedding.tolist()


# ============================================================
# STUDENT REGISTRATION
# ============================================================

def register_students(
    students_dir: Path = STUDENTS_DIR,
    embeddings_file: Path = EMBEDDINGS_FILE,
    backend_sync: Optional[EmbeddingSyncBackend] = None,
) -> dict[str, list[list[float]]]:
    """
    Process student folders and generate embeddings.

    Folder name represents the student's identity.

    Args:
        students_dir: Directory containing one subfolder per student.
        embeddings_file: Destination JSON file for registered embeddings.
        backend_sync: Optional future backend sync implementation.

    Returns:
        Dictionary containing student names and embeddings.
    """

    students_dir = Path(students_dir)
    embeddings_file = Path(embeddings_file)

    if not students_dir.is_dir():
        raise FileNotFoundError(
            f"Student images directory not found: {students_dir}"
        )

    registered_students: dict[
        str,
        list[list[float]]
    ] = {}

    total_images = 0
    failed_images = 0

    print("\n" + "=" * 60)
    print("MCMT STUDENT FACE REGISTRATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Process student directories
    # --------------------------------------------------------

    student_directories = sorted(
        (
            path
            for path in students_dir.iterdir()
            if path.is_dir()
        ),
        key=lambda path: path.name.casefold(),
    )

    for student_dir in student_directories:

        student_name = student_dir.name.strip()

        if not student_name:
            logger.warning("Skipping folder with empty student name.")
            continue

        logger.info("Processing student: %s", student_name)

        student_embeddings: list[list[float]] = []

        image_paths = sorted(
            (
                path
                for path in student_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )

        if not image_paths:
            logger.warning(
                "No supported images found for %s.",
                student_name,
            )
            continue

        # ----------------------------------------------------
        # Generate embeddings for each image
        # ----------------------------------------------------

        for image_path in image_paths:

            logger.info(
                "Processing image: %s",
                image_path.name,
            )

            try:
                embedding = generate_embedding(image_path)

                student_embeddings.append(embedding)
                total_images += 1

                logger.info(
                    "Face registered successfully | "
                    "student=%s | dimensions=%d",
                    student_name,
                    len(embedding),
                )

            except Exception as error:
                failed_images += 1

                logger.error(
                    "Image registration failed | "
                    "student=%s | image=%s | reason=%s",
                    student_name,
                    image_path.name,
                    error,
                )

        # ----------------------------------------------------
        # Store student's embeddings
        # ----------------------------------------------------

        if student_embeddings:

            registered_students[student_name] = (
                student_embeddings
            )

            logger.info(
                "Student completed | name=%s | valid_images=%d",
                student_name,
                len(student_embeddings),
            )

        else:
            logger.warning(
                "No valid embeddings generated for %s.",
                student_name,
            )

    # --------------------------------------------------------
    # Do not overwrite existing data if registration failed
    # completely.
    # --------------------------------------------------------

    if not registered_students:

        logger.error(
            "No valid student embeddings generated. "
            "Existing registration data was not changed."
        )

        return {}

    # --------------------------------------------------------
    # Save JSON safely using atomic replacement
    # --------------------------------------------------------

    save_embeddings(
        registered_students,
        embeddings_file=embeddings_file,
    )

    # --------------------------------------------------------
    # Optional backend synchronization hook (future integration)
    # --------------------------------------------------------

    if backend_sync is not None:
        try:
            backend_sync.sync_embeddings(registered_students)
            logger.info("Registered embeddings synced with backend.")
        except Exception:
            logger.exception(
                "Backend embedding synchronization failed; "
                "local embeddings JSON remains saved."
            )

    # --------------------------------------------------------
    # Registration summary
    # --------------------------------------------------------

    total_students = len(registered_students)

    print("\n" + "=" * 60)
    print("REGISTRATION COMPLETED")
    print("=" * 60)

    print(f"Students registered : {total_students}")
    print(f"Images processed    : {total_images}")
    print(f"Images failed       : {failed_images}")
    print(f"Embedding size      : {EXPECTED_EMBEDDING_DIMENSION}")
    print(f"Model               : {MODEL_NAME}")
    print(f"Detector            : {DETECTOR_BACKEND}")
    print(f"Saved to            : {embeddings_file}")

    print("=" * 60)

    return registered_students


# ============================================================
# SAFE JSON STORAGE
# ============================================================

def save_embeddings(
    registered_students: dict[str, list[list[float]]],
    embeddings_file: Path = EMBEDDINGS_FILE,
) -> None:
    """
    Save embeddings using a temporary file and atomic replace.

    If writing fails, the existing JSON file remains untouched.
    """

    embeddings_file = Path(embeddings_file)

    embeddings_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=embeddings_file.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            json.dump(
                registered_students,
                temporary_file,
                indent=4,
                allow_nan=False,
            )

        # Replace destination only after successful JSON writing.
        temporary_path.replace(embeddings_file)

        logger.info(
            "Embeddings successfully saved to %s",
            embeddings_file,
        )

    except Exception:

        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

        raise


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    try:
        register_students()

    except Exception:
        logger.exception("Student registration failed.")
        raise
