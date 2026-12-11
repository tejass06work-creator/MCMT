"""
Classroom Face Recognition Scanner

Responsibilities:
    1. Read frames from a classroom entrance camera.
    2. Detect faces using RetinaFace through DeepFace.
    3. Generate FaceNet512 embeddings.
    4. Compare live embeddings against registered students.
    5. Return the best matching student when confidence exceeds
       the configured threshold.
    6. Send valid recognition events to AttendanceManager.
    7. AttendanceManager handles duplicate prevention through TTL.
    8. Display recognition results on the camera frame.

Current development mode:
    - Camera source: local webcam
    - Registered identities:
      data/registered_embeddings.json

Final integration:
    - Camera source can be an RTSP classroom camera.
    - Registered embeddings can be retrieved through the backend.
"""

from __future__ import annotations

# ============================================================
# STANDARD LIBRARY
# ============================================================

import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

from dotenv import load_dotenv


# ============================================================
# PROJECT PATH
# ============================================================

# Project root:
# MCMT_Face_Attendance_NLP/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]

# Make project root and repo root available when this file is executed directly.
for _p in (str(REPO_ROOT), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

load_dotenv(REPO_ROOT / ".env")
load_dotenv(PROJECT_ROOT / ".env")

from config.loader import get_api_base_url, resolve_camera_id


# ============================================================
# TENSORFLOW / DEEPFACE COMPATIBILITY (CPU-ONLY)
# ============================================================

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


# ============================================================
# THIRD-PARTY IMPORTS
# ============================================================

import cv2
import numpy as np

from deepface import DeepFace

from src.logic.attendance_manager import (
    AttendanceManager,
    create_attendance_manager,
)


# ============================================================
# CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# Registered student embeddings
# ------------------------------------------------------------

EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "data"
    / "registered_embeddings.json"
)


# ------------------------------------------------------------
# Camera
# ------------------------------------------------------------

def parse_camera_source(
    raw_source: Union[str, int],
) -> Union[int, str]:
    """
    Parse CAMERA_SOURCE from configuration.

    Supports integer webcam indices (e.g. 0 or "0") as well as
    RTSP / video stream URLs (e.g. "rtsp://...").
    """

    if isinstance(raw_source, bool):
        raise ValueError("CAMERA_SOURCE cannot be a boolean.")

    if isinstance(raw_source, int):
        if raw_source < 0:
            raise ValueError("Webcam index must be non-negative.")
        return raw_source

    if isinstance(raw_source, str):
        cleaned = raw_source.strip()
        if not cleaned:
            raise ValueError("CAMERA_SOURCE cannot be empty.")
        if cleaned.isdigit():
            return int(cleaned)
        return cleaned

    raise ValueError("CAMERA_SOURCE must be an integer index or stream URL.")


# Development:
#     0 = default laptop webcam
#
# Production:
#     Set CAMERA_SOURCE in .env to an RTSP URL.
CAMERA_SOURCE = parse_camera_source(
    os.getenv("CAMERA_SOURCE", "0")
)


# Camera identifier resolved to canonical topology ID.
CAMERA_ID = resolve_camera_id(
    os.getenv(
        "CAMERA_ID",
        "Cam_01_Classroom",
    )
)

# Number of consecutive frame read failures tolerated before stopping.
MAX_CONSECUTIVE_READ_FAILURES = int(
    os.getenv(
        "MAX_CONSECUTIVE_READ_FAILURES",
        "10",
    )
)


# ------------------------------------------------------------
# Face recognition
# ------------------------------------------------------------

MODEL_NAME = "Facenet512"

DETECTOR_BACKEND = "retinaface"

ALIGN_FACES = True

NORMALIZATION = "base"


# The project specification gives > 0.85
# as an example threshold.
#
# Keep this configurable so we can tune it later.
RECOGNITION_THRESHOLD = float(
    os.getenv(
        "RECOGNITION_THRESHOLD",
        "0.70",
    )
)

# Minimum gap between best and second-best distinct student scores.
# Prevents uncertain identity assignments when two students score closely.
AMBIGUITY_MARGIN = float(
    os.getenv(
        "AMBIGUITY_MARGIN",
        "0.05",
    )
)

# Minimum face detection confidence required from RetinaFace.
# Rejects zero-confidence fallback outputs when enforce_detection=False.
MIN_FACE_CONFIDENCE = float(
    os.getenv(
        "MIN_FACE_CONFIDENCE",
        "0.50",
    )
)

# Reject detections whose bounding box covers almost the entire frame
# (typical of DeepFace full-frame fallback when no real face is present).
MAX_FULL_FRAME_COVERAGE = float(
    os.getenv(
        "MAX_FULL_FRAME_COVERAGE",
        "0.95",
    )
)


# ------------------------------------------------------------
# Performance
# ------------------------------------------------------------

# Process only every Nth frame.
#
# Example:
# FRAME_SKIP = 5
#
# means:
# frame 1 -> ignore
# frame 2 -> ignore
# frame 3 -> ignore
# frame 4 -> ignore
# frame 5 -> process
FRAME_SKIP = int(
    os.getenv(
        "FRAME_SKIP",
        "5",
    )
)


MIN_FRAME_WIDTH = 320
MIN_FRAME_HEIGHT = 240


# ------------------------------------------------------------
# Display
# ------------------------------------------------------------

WINDOW_NAME = "Classroom Face Recognition"


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger(
    "classroom_scanner"
)


# ============================================================
# EMBEDDING STORE
# ============================================================

class EmbeddingStore:
    """
    Loads and validates registered student embeddings.

    Current implementation:
        JSON file

    Future production implementation:
        Backend / Qdrant
    """

    EXPECTED_EMBEDDING_DIMENSION = 512

    def __init__(
        self,
        embeddings_file: Path,
    ) -> None:

        self.embeddings_file = (
            embeddings_file
        )

        self.embeddings: dict[
            str,
            list[np.ndarray],
        ] = {}


    def load(self) -> None:
        """
        Load registered embeddings from JSON.

        Expected format:

        {
            "Vinuthna": [
                [512 floating-point values]
            ],
            "Kavya": [
                [512 floating-point values]
            ]
        }
        """

        logger.info(
            "Loading registered embeddings from %s",
            self.embeddings_file,
        )

        if not self.embeddings_file.exists():

            raise FileNotFoundError(
                "Registered embeddings file not found: "
                f"{self.embeddings_file}"
            )

        try:

            with self.embeddings_file.open(
                "r",
                encoding="utf-8",
            ) as file:

                raw_data = json.load(file)

        except json.JSONDecodeError as error:

            raise ValueError(
                "Registered embeddings JSON is invalid."
            ) from error


        if not isinstance(
            raw_data,
            dict,
        ):

            raise ValueError(
                "Registered embeddings must be "
                "a JSON object."
            )


        loaded_students = 0
        loaded_embeddings = 0


        for (
            student_name,
            embedding_list,
        ) in raw_data.items():

            # ------------------------------------------------
            # Validate student name
            # ------------------------------------------------

            if not isinstance(
                student_name,
                str,
            ):

                logger.warning(
                    "Skipping invalid student name: %r",
                    student_name,
                )

                continue


            student_name = student_name.strip()


            if not student_name:

                logger.warning(
                    "Skipping empty student name."
                )

                continue


            # ------------------------------------------------
            # Validate embedding list
            # ------------------------------------------------

            if not isinstance(
                embedding_list,
                list,
            ):

                logger.warning(
                    "Skipping %s: "
                    "embeddings are not a list.",
                    student_name,
                )

                continue


            student_vectors: list[
                np.ndarray
            ] = []


            # ------------------------------------------------
            # Process each registered embedding
            # ------------------------------------------------

            for embedding in embedding_list:

                vector = np.asarray(
                    embedding,
                    dtype=np.float32,
                )


                # --------------------------------------------
                # Dimension validation
                # --------------------------------------------

                if vector.ndim != 1:

                    logger.warning(
                        "Skipping invalid embedding "
                        "for %s: embedding is not "
                        "one-dimensional.",
                        student_name,
                    )

                    continue


                if (
                    vector.shape[0]
                    != self.EXPECTED_EMBEDDING_DIMENSION
                ):

                    logger.warning(
                        "Skipping embedding for %s: "
                        "expected %d dimensions, "
                        "got %d.",
                        student_name,
                        self.EXPECTED_EMBEDDING_DIMENSION,
                        vector.shape[0],
                    )

                    continue


                # --------------------------------------------
                # Numerical validation
                # --------------------------------------------

                if not np.all(
                    np.isfinite(vector)
                ):

                    logger.warning(
                        "Skipping invalid numerical "
                        "embedding for %s.",
                        student_name,
                    )

                    continue


                # --------------------------------------------
                # Normalize embedding
                # --------------------------------------------

                norm = np.linalg.norm(
                    vector
                )


                if norm == 0:

                    logger.warning(
                        "Skipping zero-vector "
                        "embedding for %s.",
                        student_name,
                    )

                    continue


                normalized_vector = (
                    vector / norm
                )


                student_vectors.append(
                    normalized_vector
                )


            # ------------------------------------------------
            # Store valid student's embeddings
            # ------------------------------------------------

            if student_vectors:

                self.embeddings[
                    student_name
                ] = student_vectors

                loaded_students += 1

                loaded_embeddings += len(
                    student_vectors
                )


        # ----------------------------------------------------
        # Final validation
        # ----------------------------------------------------

        if not self.embeddings:

            raise ValueError(
                "No valid student embeddings were loaded."
            )


        logger.info(
            "Loaded %d student(s) with "
            "%d embedding(s).",
            loaded_students,
            loaded_embeddings,
        )


# ============================================================
# FACE RECOGNIZER
# ============================================================

class FaceRecognizer:
    """
    Generates live face embeddings and matches
    them against registered student embeddings.
    """

    def __init__(
        self,
        embedding_store: Optional[EmbeddingStore],
        threshold: float = RECOGNITION_THRESHOLD,
        ambiguity_margin: float = AMBIGUITY_MARGIN,
        min_face_confidence: float = MIN_FACE_CONFIDENCE,
        max_full_frame_coverage: float = MAX_FULL_FRAME_COVERAGE,
        use_qdrant_search: bool = False,
        api_base_url: Optional[str] = None,
    ) -> None:

        self.embedding_store = (
            embedding_store
        )
        self.use_qdrant_search = use_qdrant_search
        self.api_base_url = (api_base_url or get_api_base_url()).rstrip("/")

        self.threshold = threshold
        self.ambiguity_margin = ambiguity_margin
        self.min_face_confidence = min_face_confidence
        self.max_full_frame_coverage = max_full_frame_coverage

        if not 0.0 < threshold <= 1.0:

            raise ValueError(
                "Recognition threshold must be "
                "between 0 and 1."
            )

        if not 0.0 <= ambiguity_margin < 1.0:

            raise ValueError(
                "Ambiguity margin must be "
                "in [0, 1)."
            )

        if not 0.0 <= min_face_confidence <= 1.0:

            raise ValueError(
                "Minimum face confidence must be "
                "between 0 and 1."
            )

        if not 0.0 < max_full_frame_coverage <= 1.0:

            raise ValueError(
                "Maximum full-frame coverage must be "
                "between 0 and 1."
            )


    # ========================================================
    # COSINE SIMILARITY
    # ========================================================

    @staticmethod
    def cosine_similarity(
        vector_a: np.ndarray,
        vector_b: np.ndarray,
    ) -> float:
        """
        Calculate cosine similarity between
        two face embeddings.
        """

        norm_a = np.linalg.norm(
            vector_a
        )

        norm_b = np.linalg.norm(
            vector_b
        )


        if norm_a == 0 or norm_b == 0:

            return 0.0


        similarity = (
            np.dot(
                vector_a,
                vector_b,
            )
            / (norm_a * norm_b)
        )


        return float(
            similarity
        )


    # ========================================================
    # FACIAL AREA VALIDATION
    # ========================================================

    def _is_valid_facial_area(
        self,
        facial_area: object,
        frame_height: int,
        frame_width: int,
    ) -> bool:
        """
        Validate bounding-box coordinates and reject full-frame fallback
        boxes produced when DeepFace runs with enforce_detection=False.
        """

        if not isinstance(facial_area, dict):
            return False

        try:
            x = float(facial_area["x"])
            y = float(facial_area["y"])
            w = float(facial_area["w"])
            h = float(facial_area["h"])
        except (KeyError, TypeError, ValueError):
            return False

        if not all(math.isfinite(v) for v in (x, y, w, h)):
            return False

        if w <= 0 or h <= 0:
            return False

        frame_area = float(frame_width * frame_height)
        if frame_area <= 0:
            return False

        box_area = w * h
        area_ratio = box_area / frame_area

        # Reject boxes that cover almost the entire frame (full-frame fallback).
        if area_ratio >= self.max_full_frame_coverage:
            logger.warning(
                "Skipping full-frame fallback bounding box | "
                "area_ratio=%.3f | box=(%d,%d,%d,%d)",
                area_ratio,
                int(x),
                int(y),
                int(w),
                int(h),
            )
            return False

        return True

    # ========================================================
    # GENERATE LIVE EMBEDDING
    # ========================================================

    def generate_embeddings(
        self,
        frame: np.ndarray,
    ) -> list[dict]:
        """
        Detect all faces in a frame and generate one FaceNet512
        embedding for each usable face.

        Returns a list of dictionaries containing:
            - embedding: normalized 512-dimensional NumPy vector
            - facial_area: bounding-box coordinates from DeepFace
            - face_confidence: detector confidence score (if provided)
        """

        face_results: list[dict] = []

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim < 2
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
        ):
            logger.warning("Skipping invalid or empty camera frame.")
            return face_results

        frame_height, frame_width = frame.shape[:2]

        try:
            results = DeepFace.represent(
                img_path=frame,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False,
                align=ALIGN_FACES,
                normalization=NORMALIZATION,
            )

            if not isinstance(results, list) or not results:
                return face_results

            for result in results:
                try:
                    if not isinstance(result, dict):
                        logger.warning("Skipping non-dict face result.")
                        continue

                    # Reject zero-confidence or low-confidence detections
                    # (including enforce_detection=False fallbacks).
                    raw_confidence = result.get("face_confidence")
                    if raw_confidence is not None:
                        if isinstance(raw_confidence, bool) or not isinstance(
                            raw_confidence, (int, float)
                        ):
                            logger.warning(
                                "Skipping face with invalid face_confidence: %r",
                                raw_confidence,
                            )
                            continue

                        face_confidence = float(raw_confidence)
                        if (
                            not math.isfinite(face_confidence)
                            or face_confidence <= 0.0
                            or face_confidence < self.min_face_confidence
                        ):
                            logger.warning(
                                "Skipping low-confidence face detection | "
                                "face_confidence=%.4f | min=%.4f",
                                face_confidence,
                                self.min_face_confidence,
                            )
                            continue
                    else:
                        face_confidence = None

                    facial_area = result.get("facial_area")

                    if not self._is_valid_facial_area(
                        facial_area,
                        frame_height=frame_height,
                        frame_width=frame_width,
                    ):
                        logger.warning(
                            "Skipping face because facial-area data is invalid."
                        )
                        continue

                    embedding = np.asarray(
                        result["embedding"],
                        dtype=np.float32,
                    )

                    if (
                        embedding.ndim != 1
                        or embedding.shape[0]
                        != EmbeddingStore.EXPECTED_EMBEDDING_DIMENSION
                    ):
                        logger.warning(
                            "Skipping face with invalid embedding dimension: %s",
                            embedding.shape,
                        )
                        continue

                    if not np.all(np.isfinite(embedding)):
                        logger.warning(
                            "Skipping face with non-finite embedding values."
                        )
                        continue

                    norm = float(np.linalg.norm(embedding))

                    if norm == 0.0:
                        logger.warning(
                            "Skipping face with a zero-vector embedding."
                        )
                        continue

                    embedding = embedding / norm

                    face_results.append(
                        {
                            "embedding": embedding,
                            "facial_area": facial_area,
                            "face_confidence": face_confidence,
                        }
                    )

                except (KeyError, TypeError, ValueError) as error:
                    logger.warning(
                        "Skipping malformed face result: %s",
                        error,
                    )

        except Exception:
            logger.exception(
                "Face detection or embedding generation failed."
            )

        return face_results


    # ========================================================
    # RECOGNITION
    # ========================================================

    def recognize(
        self,
        live_embedding: np.ndarray,
    ) -> tuple[str, float]:
        """
        Compare a live embedding against all registered students.

        Computes each student's best similarity across their enrolled
        embeddings, then checks both the recognition threshold and
        the ambiguity margin against the second-best distinct student.

        Returns:
            (student_name, similarity)
            or ("Unknown", best_similarity) if below threshold or ambiguous.
        """

        vector = np.asarray(live_embedding, dtype=np.float32)

        if (
            vector.ndim != 1
            or vector.shape[0] != EmbeddingStore.EXPECTED_EMBEDDING_DIMENSION
            or not np.all(np.isfinite(vector))
            or float(np.linalg.norm(vector)) == 0.0
        ):
            logger.warning("Invalid live embedding supplied to recognize().")
            return ("Unknown", 0.0)

        if self.use_qdrant_search or self.embedding_store is None or not self.embedding_store.embeddings:
            try:
                import httpx
                norm_vec = (vector / float(np.linalg.norm(vector))).tolist()
                resp = httpx.post(
                    f"{self.api_base_url}/api/v1/attendance/face/search",
                    json={"face_vector": norm_vec, "threshold": self.threshold, "limit": 10},
                    timeout=5.0,
                )
                if resp.is_success:
                    matches = resp.json().get("matches", [])
                    if matches:
                        best_m = matches[0]
                        best_name = str(best_m.get("student_name", "Unknown"))
                        best_score = float(best_m.get("score", 0.0))
                        for alt in matches[1:]:
                            alt_name = str(alt.get("student_name", "Unknown"))
                            if alt_name != best_name:
                                if (best_score - float(alt.get("score", 0.0))) < self.ambiguity_margin:
                                    return ("Unknown", best_score)
                                break
                        return (best_name, best_score)
                    return ("Unknown", 0.0)
            except Exception as exc:
                logger.warning("Qdrant face search failed; falling back if local store exists: %s", exc)
            if self.embedding_store is None or not self.embedding_store.embeddings:
                return ("Unknown", 0.0)

        student_scores: list[tuple[str, float]] = []

        for (
            student_name,
            registered_embeddings,
        ) in self.embedding_store.embeddings.items():

            student_best = -1.0

            for registered_embedding in registered_embeddings:
                similarity = self.cosine_similarity(
                    vector,
                    registered_embedding,
                )
                if similarity > student_best:
                    student_best = similarity

            if student_best > -1.0:
                student_scores.append((student_name, student_best))

        if not student_scores:
            return ("Unknown", -1.0)

        student_scores.sort(key=lambda item: item[1], reverse=True)

        best_student, best_similarity = student_scores[0]

        # ----------------------------------------------------
        # Threshold decision
        # ----------------------------------------------------

        if best_similarity < self.threshold:
            return (
                "Unknown",
                best_similarity,
            )

        # ----------------------------------------------------
        # Ambiguity margin check across distinct students
        # ----------------------------------------------------

        if len(student_scores) > 1:
            second_student, second_similarity = student_scores[1]
            margin = best_similarity - second_similarity

            if margin < self.ambiguity_margin:
                logger.warning(
                    "Ambiguous face match rejected | "
                    "best=%s (%.4f) | second=%s (%.4f) | "
                    "margin=%.4f < required=%.4f",
                    best_student,
                    best_similarity,
                    second_student,
                    second_similarity,
                    margin,
                    self.ambiguity_margin,
                )
                return (
                    "Unknown",
                    best_similarity,
                )

        return (
            best_student,
            best_similarity,
        )


# ============================================================
# CLASSROOM SCANNER
# ============================================================

class ClassroomScanner:
    """
    Handles:

        Camera input
        ↓
        Face detection
        ↓
        Face embedding
        ↓
        Face recognition
        ↓
        AttendanceManager
    """

    def __init__(
        self,
        attendance_manager: AttendanceManager,
        camera_source: Union[int, str] = CAMERA_SOURCE,
        frame_skip: int = FRAME_SKIP,
        camera_id: str = CAMERA_ID,
        max_read_failures: int = MAX_CONSECUTIVE_READ_FAILURES,
        base_timestamp: Optional[float] = None,
        headless: bool = False,
        vision_target_dims: tuple[int, int] = (640, 640),
        save_annotated: Optional[str] = None,
        window_title: str = "Cam_01_Classroom - Face Attendance",
        window_resizable: bool = False,
        vision_gated: bool = False,
    ) -> None:

        self.attendance_manager = (
            attendance_manager
        )

        self.camera_source = parse_camera_source(
            camera_source
        )

        self.frame_skip = frame_skip

        self.camera_id = resolve_camera_id(camera_id)

        self.max_read_failures = max_read_failures
        self.base_timestamp = base_timestamp
        self.headless = headless
        self.vision_target_dims = vision_target_dims
        self.save_annotated = save_annotated
        self.window_title = window_title
        self.window_resizable = window_resizable
        self.vision_gated = vision_gated
        self._anchored_students: set[str] = set()

        if frame_skip < 1:

            raise ValueError(
                "frame_skip must be at least 1."
            )

        if max_read_failures < 1:

            raise ValueError(
                "max_read_failures must be at least 1."
            )

        self.cap: Optional[
            cv2.VideoCapture
        ] = None

        self.frame_count = 0

        # Recognition results for every face in the latest
        # processed frame.
        self.last_results: list[dict] = []


    # ========================================================
    # CAMERA OPEN
    # ========================================================

    def open(self) -> None:
        """
        Open the configured camera source.
        """

        logger.info(
            "Opening camera source: %s",
            self.camera_source,
        )


        self.cap = cv2.VideoCapture(
            self.camera_source
        )


        if not self.cap.isOpened():

            raise RuntimeError(
                "Unable to open camera source: "
                f"{self.camera_source}"
            )


        width = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )


        height = int(
            self.cap.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )


        if (
            width < MIN_FRAME_WIDTH
            or height < MIN_FRAME_HEIGHT
        ):

            logger.warning(
                "Camera resolution is low: "
                "%dx%d",
                width,
                height,
            )


        logger.info(
            "Camera opened successfully | "
            "resolution=%dx%d | camera_id=%s",
            width,
            height,
            self.camera_id,
        )


    # ========================================================
    # CAMERA RELEASE
    # ========================================================

    def release(self) -> None:
        """
        Release camera resources.
        """

        if self.cap is not None:

            self.cap.release()

            self.cap = None


        cv2.destroyAllWindows()


        logger.info(
            "Camera resources released."
        )


    # ========================================================
    # DRAW RESULT
    # ========================================================

    @staticmethod
    def draw_result(
        frame: np.ndarray,
        student_name: str,
        confidence: float,
        facial_area: dict,
    ) -> None:
        """
        Draw recognition result on the camera frame.
        """

        if not isinstance(facial_area, dict):
            return

        if not isinstance(frame, np.ndarray) or frame.ndim < 2:
            return

        frame_height, frame_width = frame.shape[:2]

        try:
            x = int(facial_area.get("x", 0))
            y = int(facial_area.get("y", 0))
            w = int(facial_area.get("w", 0))
            h = int(facial_area.get("h", 0))
        except (TypeError, ValueError):
            return

        if w <= 0 or h <= 0:
            return

        x1 = max(0, min(x, frame_width - 1))
        y1 = max(0, min(y, frame_height - 1))
        x2 = max(0, min(x + w, frame_width - 1))
        y2 = max(0, min(y + h, frame_height - 1))

        if x2 <= x1 or y2 <= y1:
            return

        if student_name == "Unknown":
            label = f"Unknown ({confidence:.2f})"
            color = (0, 0, 255)  # Red for unknown/unverified faces
        else:
            label = f"{student_name} ({confidence:.2f})"
            color = (0, 255, 0)  # Green for recognized students

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        cv2.putText(
            frame,
            label,
            (
                x1,
                max(y1 - 10, 20),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )


    # ========================================================
    # PROCESS RECOGNITION RESULT
    # ========================================================

    def _ensure_anchored_after_skip(
        self,
        student_name: str,
        timestamp: Optional[datetime],
        face_bbox: Optional[list[int]],
    ) -> None:
        if student_name in self._anchored_students:
            return
        backend_client = getattr(self.attendance_manager, "backend_client", None)
        if backend_client is None or not hasattr(backend_client, "_resolve_roll_number"):
            return
        base_url = getattr(backend_client, "base_url", "")
        if "testserver" in base_url or "mock" in base_url:
            return
        try:
            import httpx

            roll_no = backend_client._resolve_roll_number(student_name, None)
            ts_val = (
                float(timestamp.timestamp())
                if timestamp is not None
                else float(datetime.now(timezone.utc).timestamp())
            )
            body: dict = {
                "student_name": student_name,
                "student_roll_no": roll_no,
                "camera_id": resolve_camera_id(self.camera_id),
                "timestamp": ts_val,
                "window_seconds": 15.0,
            }
            if face_bbox is not None and len(face_bbox) == 4:
                body["face_bbox"] = [int(v) for v in face_bbox]
            resp = httpx.post(f"{base_url}/api/v1/tracking/anchor", json=body, timeout=5.0)
            if resp.is_success and resp.json().get("status") == "anchored":
                self._anchored_students.add(student_name)
                logger.info(
                    "Identity anchor retry succeeded | student=%s | resp=%s",
                    student_name,
                    resp.json(),
                )
        except Exception as exc:
            logger.debug("Anchor retry failed for %s: %s", student_name, exc)

    def process_recognition(
        self,
        student_name: str,
        confidence: float,
        timestamp: Optional[datetime] = None,
        face_bbox: Optional[list[int]] = None,
    ) -> None:
        """
        Process a successful recognition.

        Unknown faces are ignored.

        Known students are passed to AttendanceManager.

        AttendanceManager is responsible for:
            - TTL duplicate prevention
            - Google Sheets logging
            - Backend attendance API
        """

        if student_name == "Unknown":

            logger.info(
                "Unknown face detected | "
                "similarity=%.4f",
                confidence,
            )

            return


        logger.info(
            "Recognized student | "
            "student=%s | similarity=%.4f",
            student_name,
            confidence,
        )


        # ====================================================
        # ATTENDANCE INTEGRATION
        # ====================================================

        try:
            mark_kwargs: dict = {
                "student_name": student_name,
                "confidence": confidence,
                "camera_id": self.camera_id,
            }
            if timestamp is not None:
                mark_kwargs["timestamp"] = timestamp
            if face_bbox is not None:
                mark_kwargs["face_bbox"] = face_bbox

            attendance_recorded = (
                self.attendance_manager.mark_attendance(**mark_kwargs)
            )


            if attendance_recorded:

                logger.info(
                    "ATTENDANCE RECORDED | "
                    "student=%s | "
                    "camera=%s | "
                    "similarity=%.4f",
                    student_name,
                    self.camera_id,
                    confidence,
                )
                self._ensure_anchored_after_skip(
                    student_name=student_name,
                    timestamp=timestamp,
                    face_bbox=face_bbox,
                )

            else:

                logger.info(
                    "ATTENDANCE SKIPPED | "
                    "student=%s | "
                    "reason=already_marked_within_ttl",
                    student_name,
                )
                self._ensure_anchored_after_skip(
                    student_name=student_name,
                    timestamp=timestamp,
                    face_bbox=face_bbox,
                )


        except Exception:

            # Attendance failure should not
            # crash the camera scanner.
            logger.exception(
                "Attendance processing failed | "
                "student=%s",
                student_name,
            )


    def _scale_face_area_to_vision(
        self,
        facial_area: dict,
        frame_w: int,
        frame_h: int,
    ) -> Optional[list[int]]:
        if not isinstance(facial_area, dict) or frame_w <= 0 or frame_h <= 0:
            return None
        try:
            x = float(facial_area.get("x", 0))
            y = float(facial_area.get("y", 0))
            w = float(facial_area.get("w", 0))
            h = float(facial_area.get("h", 0))
        except (TypeError, ValueError):
            return None
        if w <= 0 or h <= 0:
            return None
        vw, vh = self.vision_target_dims
        return [
            int(round(x * vw / frame_w)),
            int(round(y * vh / frame_h)),
            int(round((x + w) * vw / frame_w)),
            int(round((y + h) * vh / frame_h)),
        ]

    # ========================================================
    # MAIN SCANNER LOOP
    # ========================================================

    def _fetch_gated_frame_indices(self, video_fps: float, total_frames: int) -> Optional[list[int]]:
        """Query Vision tracklet timestamps in Qdrant so CPU RetinaFace skips empty frames."""
        if not self.vision_gated or self.base_timestamp is None or total_frames <= 0:
            return None
        backend_client = getattr(self.attendance_manager, "backend_client", None)
        base_url = getattr(backend_client, "base_url", get_api_base_url())
        try:
            import httpx

            resp = httpx.get(
                f"{base_url}/api/v1/tracking/unassociated",
                params={"limit": 2000, "include_vectors": False},
                timeout=8.0,
            )
            if not resp.is_success:
                return None
            tracklets = resp.json().get("tracklets", [])
            cam_times = sorted(
                float(t["payload"]["timestamp"])
                for t in tracklets
                if (t.get("payload") or {}).get("camera_id") == self.camera_id
                and (t.get("payload") or {}).get("timestamp") is not None
            )
            if not cam_times:
                return None

            # Merge into contiguous [t-1.0, t+1.0] active windows sampled every ~0.75s
            windows: list[tuple[float, float]] = []
            for ts in cam_times:
                s = max(0.0, (ts - self.base_timestamp) - 1.0)
                e = max(s, (ts - self.base_timestamp) + 1.0)
                if windows and s <= windows[-1][1] + 1.0:
                    windows[-1] = (windows[-1][0], max(windows[-1][1], e))
                else:
                    windows.append((s, e))

            indices: list[int] = []
            step_sec = 0.75
            for s, e in windows:
                t = s
                while t <= e:
                    fidx = int(round(t * video_fps))
                    if 0 <= fidx < total_frames and (not indices or fidx > indices[-1]):
                        indices.append(fidx)
                    t += step_sec
            logger.info(
                "Vision-gated scan enabled | active_windows=%d | target_frames=%d",
                len(windows),
                len(indices),
            )
            return indices or None
        except Exception as exc:
            logger.warning("Vision-gated timestamp lookup failed; using full scan: %s", exc)
            return None

    def run(
        self,
        recognizer: FaceRecognizer,
    ) -> None:
        """
        Run real-time multi-face classroom recognition.

        Every frame_skip-th frame is processed. Each detected face
        is recognized independently and sent to AttendanceManager
        when it matches a registered student.
        """

        if self.cap is None:
            self.open()

        is_video_file = isinstance(self.camera_source, str) and Path(self.camera_source).is_file()
        video_fps = 30.0
        if is_video_file and self.cap is not None:
            raw_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if raw_fps > 0.0:
                video_fps = raw_fps

        writer = None
        if self.save_annotated and is_video_file:
            out_path = Path(self.save_annotated)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_fps = max(1.0, video_fps / max(1, self.frame_skip))
            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                out_fps,
                (1280, 720),
            )

        if not self.headless and self.window_resizable:
            cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_title, 960, 540)

        logger.info("Classroom scanner started.")
        logger.info(
            "Recognition threshold: %.2f",
            recognizer.threshold,
        )
        logger.info("Frame skip: %d", self.frame_skip)
        logger.info("Camera ID: %s", self.camera_id)
        logger.info("Press 'q' to stop the scanner.")

        consecutive_failures = 0
        gated_indices = (
            self._fetch_gated_frame_indices(
                video_fps=video_fps,
                total_frames=int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            )
            if is_video_file and self.cap is not None
            else None
        )
        gated_cursor = 0

        try:
            while True:
                if self.cap is None:
                    logger.error("Camera is not initialized.")
                    break

                if gated_indices is not None:
                    if gated_cursor >= len(gated_indices):
                        logger.info("Completed all %d vision-gated frames.", len(gated_indices))
                        break
                    target_idx = gated_indices[gated_cursor]
                    gated_cursor += 1
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                    success, frame = self.cap.read()
                    if not success or frame is None:
                        continue
                    frame_idx = target_idx
                    self.frame_count = target_idx + 1
                else:
                    if is_video_file and (self.frame_count + 1) % self.frame_skip != 0:
                        if not self.cap.grab():
                            logger.info("End of video file reached (%s).", self.camera_source)
                            break
                        self.frame_count += 1
                        continue

                    success, frame = self.cap.read()

                    if not success or frame is None:
                        if is_video_file:
                            logger.info("End of video file reached (%s).", self.camera_source)
                            break

                        consecutive_failures += 1
                        logger.warning(
                            "Failed to read frame from camera (%d/%d).",
                            consecutive_failures,
                            self.max_read_failures,
                        )

                        if consecutive_failures >= self.max_read_failures:
                            logger.error(
                                "Reached maximum consecutive camera read failures (%d). "
                                "Stopping scanner.",
                                self.max_read_failures,
                            )
                            break

                        # Attempt reconnect for RTSP streams on transient failure.
                        if (
                            isinstance(self.camera_source, str)
                            and self.camera_source.lower().startswith("rtsp://")
                        ):
                            try:
                                self.cap.release()
                                self.cap = None
                                self.open()
                            except Exception as exc:
                                logger.warning(
                                    "RTSP reconnect attempt failed: %s",
                                    exc,
                                )

                        continue

                    consecutive_failures = 0
                    frame_idx = self.frame_count
                    self.frame_count += 1

                proc_frame = frame
                if is_video_file and isinstance(frame, np.ndarray) and frame.ndim >= 2:
                    fh, fw = frame.shape[:2]
                    if max(fw, fh) > 1920:
                        scale = 1920.0 / float(max(fw, fh))
                        proc_frame = cv2.resize(
                            frame,
                            (max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))),
                        )

                # Process only every Nth frame (or every vision-gated frame).
                if gated_indices is not None or self.frame_count % self.frame_skip == 0:
                    detected_faces = recognizer.generate_embeddings(proc_frame)

                    proc_h, proc_w = (
                        proc_frame.shape[:2]
                        if isinstance(proc_frame, np.ndarray) and proc_frame.ndim >= 2
                        else (0, 0)
                    )
                    event_ts = (
                        datetime.fromtimestamp(
                            self.base_timestamp + (frame_idx / video_fps),
                            tz=timezone.utc,
                        )
                        if self.base_timestamp is not None
                        else None
                    )

                    # Replace previous detections with results from this
                    # processed frame. An empty list clears old boxes.
                    self.last_results = []

                    for face in detected_faces:
                        student_name, confidence = recognizer.recognize(
                            face["embedding"]
                        )

                        result = {
                            "student_name": student_name,
                            "confidence": confidence,
                            "facial_area": face["facial_area"],
                        }

                        self.last_results.append(result)

                        vision_face_bbox = (
                            self._scale_face_area_to_vision(
                                face["facial_area"], proc_w, proc_h
                            )
                            if is_video_file or self.base_timestamp is not None
                            else None
                        )

                        # AttendanceManager handles duplicate prevention.
                        self.process_recognition(
                            student_name=student_name,
                            confidence=confidence,
                            timestamp=event_ts,
                            face_bbox=vision_face_bbox,
                        )

                    logger.info(
                        "Processed frame %d | faces_detected=%d",
                        self.frame_count,
                        len(detected_faces),
                    )

                if not self.headless or writer is not None:
                    # Draw every face result from the latest processed frame.
                    for result in self.last_results:
                        self.draw_result(
                            frame=proc_frame,
                            student_name=result["student_name"],
                            confidence=result["confidence"],
                            facial_area=result["facial_area"],
                        )

                    if writer is not None:
                        out_frame = proc_frame
                        if proc_frame.shape[1] != 1280 or proc_frame.shape[0] != 720:
                            out_frame = cv2.resize(proc_frame, (1280, 720))
                        writer.write(out_frame)

                    if not self.headless:
                        win = self.window_title if self.window_resizable else WINDOW_NAME
                        cv2.imshow(win, proc_frame)

                        key = cv2.waitKey(1) & 0xFF

                        if key == ord("q"):
                            logger.info("Scanner stop requested.")
                            break
        finally:
            if writer is not None:
                writer.release()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def parse_cli_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MCMT Classroom Face Recognition Scanner")
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional video file path, webcam index, or RTSP stream URL",
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default=None,
        help="Canonical or alias camera ID (defaults to CAMERA_ID / Cam_01_Classroom)",
    )
    parser.add_argument(
        "--base-timestamp",
        type=float,
        default=None,
        help="Optional UTC Unix epoch start timestamp for synchronized video playback",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless without OpenCV imshow window",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help="Process every Nth frame (default from FRAME_SKIP env or 5)",
    )
    parser.add_argument(
        "--save-annotated",
        type=str,
        default=None,
        help="Optional output path for annotated .mp4 playback copy",
    )
    parser.add_argument(
        "--vision-gated",
        action="store_true",
        help="Query backend unassociated timestamps to scan only active person frames at 1080p",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    """
    Application entry point.
    """
    args = parse_cli_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )

    logger.info(
        "Starting classroom face recognition scanner."
    )


    qdrant_mode = os.getenv("MCMT_QDRANT_FACE_SEARCH", "false").strip().lower() == "true"
    embedding_store: Optional[EmbeddingStore] = None
    if EMBEDDINGS_FILE.is_file():
        embedding_store = EmbeddingStore(embeddings_file=EMBEDDINGS_FILE)
        embedding_store.load()
    elif not qdrant_mode:
        raise FileNotFoundError(
            f"Registered embeddings file not found: {EMBEDDINGS_FILE}"
        )
    else:
        logger.warning(
            "Local embeddings file not found (%s); matching faces against Qdrant.",
            EMBEDDINGS_FILE,
        )

    recognizer = FaceRecognizer(
        embedding_store=embedding_store,
        threshold=RECOGNITION_THRESHOLD,
        use_qdrant_search=qdrant_mode,
    )


    # ========================================================
    # 3. Create attendance manager
    # ========================================================

    attendance_manager = (
        create_attendance_manager()
    )


    # ========================================================
    # 4. Create scanner
    # ========================================================

    effective_source = args.source if args.source is not None else CAMERA_SOURCE
    effective_cam_id = resolve_camera_id(args.camera_id) if args.camera_id else CAMERA_ID
    effective_skip = args.frame_skip if args.frame_skip is not None else FRAME_SKIP

    scanner = ClassroomScanner(
        attendance_manager=attendance_manager,
        camera_source=effective_source,
        frame_skip=effective_skip,
        camera_id=effective_cam_id,
        base_timestamp=args.base_timestamp,
        headless=args.headless,
        save_annotated=args.save_annotated,
        window_title=f"{effective_cam_id} - Face Attendance",
        window_resizable=True,
        vision_gated=args.vision_gated,
    )


    try:

        # ====================================================
        # 5. Open camera
        # ====================================================

        scanner.open()


        # ====================================================
        # 6. Start recognition loop
        # ====================================================

        scanner.run(
            recognizer=recognizer
        )


    except KeyboardInterrupt:

        logger.info(
            "Scanner interrupted by user."
        )


    except Exception:

        logger.exception(
            "Classroom scanner failed."
        )


    finally:

        # ====================================================
        # 7. Always release camera
        # ====================================================

        scanner.release()


        logger.info(
            "Classroom scanner stopped."
        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()