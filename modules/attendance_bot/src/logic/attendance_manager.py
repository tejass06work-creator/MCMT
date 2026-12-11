"""
Attendance Manager
==================

Production-oriented attendance management for the MCMT project.

Responsibilities
----------------
1. Prevent duplicate attendance using a TTL cache.
2. Record confirmed attendance in Google Sheets.
3. Notify the central FastAPI backend.
4. Handle Google Sheets/API failures safely.
5. Retry transient backend failures.
6. Provide structured logging.
7. Keep configuration outside source code where possible.

Project Flow
------------

Face Recognition
       |
       v
AttendanceManager
       |
       +----> TTL Cache
       |
       +----> Google Sheets
       |
       +----> FastAPI
              POST /api/v1/attendance/mark

Project specification:
    TTL = 3600 seconds (1 hour)

Backend endpoint:
    POST /api/v1/attendance/mark
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Optional

import gspread
import httpx
from cachetools import TTLCache
from dotenv import load_dotenv
from google.oauth2.service_account import Credentials


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.loader import get_api_base_url, resolve_camera_id

load_dotenv(REPO_ROOT / ".env")
load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("attendance_manager")


# ============================================================
# CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# Google Sheets
# ------------------------------------------------------------

CREDENTIALS_FILE = Path(
    os.getenv(
        "GOOGLE_CREDENTIALS_FILE",
        str(
            PROJECT_ROOT
            / "credentials"
            / "gsheet_key.json"
        ),
    )
)

GOOGLE_SHEET_NAME = os.getenv(
    "GOOGLE_SHEET_NAME",
    "MCMT Attendance",
)

GOOGLE_WORKSHEET_NAME = os.getenv(
    "GOOGLE_WORKSHEET_NAME",
    "Attendance",
)


# ------------------------------------------------------------
# Backend API
# ------------------------------------------------------------

API_BASE_URL = (
    os.getenv("MCMT_API_URL")
    or os.getenv("API_BASE_URL")
    or os.getenv("BACKEND_API_URL")
    or get_api_base_url()
).strip().rstrip("/")

API_TIMEOUT_SECONDS = float(
    os.getenv(
        "API_TIMEOUT",
        "10",
    )
)

# Number of backend retries after the first attempt.
API_MAX_RETRIES = int(
    os.getenv(
        "API_MAX_RETRIES",
        "2",
    )
)

# Initial delay before retrying.
API_RETRY_DELAY_SECONDS = float(
    os.getenv(
        "API_RETRY_DELAY",
        "1.0",
    )
)


# ------------------------------------------------------------
# Attendance
# ------------------------------------------------------------

CACHE_TTL_SECONDS = int(
    os.getenv("ATTENDANCE_COOLDOWN_SECONDS")
    or os.getenv("ATTENDANCE_CACHE_TTL")
    or "300"
)

# Prevent unbounded memory growth.
CACHE_MAX_SIZE = int(
    os.getenv(
        "ATTENDANCE_CACHE_MAX_SIZE",
        "10000",
    )
)


# ============================================================
# GOOGLE API SCOPES
# ============================================================

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


# ============================================================
# DATA MODEL
# ============================================================

@dataclass(frozen=True)
class AttendanceEvent:
    """
    Represents one confirmed face-recognition event.
    """

    student_name: str
    confidence: float
    timestamp: datetime
    camera_id: str = "classroom_entrance"
    student_roll_no: Optional[str] = None
    face_bbox: Optional[list[int]] = None


# ============================================================
# GOOGLE SHEETS SERVICE
# ============================================================

class GoogleSheetsAttendance:
    """
    Google Sheets persistence layer.

    Authentication is performed using the Google service
    account JSON stored in the project credentials directory.
    """

    def __init__(
        self,
        credentials_file: Path,
        spreadsheet_name: str,
        worksheet_name: str,
    ) -> None:

        self.credentials_file = credentials_file
        self.spreadsheet_name = spreadsheet_name
        self.worksheet_name = worksheet_name

        self.client: Optional[gspread.Client] = None
        self.worksheet: Any = None

        # Prevent multiple simultaneous connection attempts.
        self._connection_lock = Lock()

    # ========================================================
    # CONNECTION
    # ========================================================

    def connect(self) -> None:
        """
        Authenticate with Google and open the worksheet.

        Raises
        ------
        FileNotFoundError
            If the service-account JSON is missing.

        Exception
            If authentication or spreadsheet access fails.
        """

        if self.worksheet is not None:
            return

        with self._connection_lock:

            # Another thread may have connected while this
            # thread was waiting for the lock.
            if self.worksheet is not None:
                return

            if not self.credentials_file.exists():
                raise FileNotFoundError(
                    "Google service-account credentials "
                    f"were not found: {self.credentials_file}"
                )

            logger.info(
                "Connecting to Google Sheets..."
            )

            credentials = (
                Credentials.from_service_account_file(
                    str(self.credentials_file),
                    scopes=GOOGLE_SCOPES,
                )
            )

            self.client = gspread.authorize(
                credentials
            )

            spreadsheet = self.client.open(
                self.spreadsheet_name
            )

            self.worksheet = spreadsheet.worksheet(
                self.worksheet_name
            )

            logger.info(
                "Connected to Google Sheet | "
                "spreadsheet=%s | worksheet=%s",
                self.spreadsheet_name,
                self.worksheet_name,
            )

    # ========================================================
    # WRITE ATTENDANCE
    # ========================================================

    def mark_attendance(
        self,
        event: AttendanceEvent,
    ) -> None:
        """
        Append one attendance event to Google Sheets.

        Expected worksheet columns:

            Student Name
            Timestamp
            Camera ID
            Confidence
        """

        self.connect()

        if self.worksheet is None:
            raise RuntimeError(
                "Google Sheets worksheet is not initialized."
            )

        timestamp = event.timestamp.isoformat()

        row = [
            event.student_name,
            timestamp,
            event.camera_id,
            round(event.confidence, 4),
        ]

        self.worksheet.append_row(
            row,
            value_input_option="USER_ENTERED",
        )

        logger.info(
            "Google Sheets attendance recorded | "
            "student=%s | timestamp=%s | camera=%s",
            event.student_name,
            timestamp,
            event.camera_id,
        )


# ============================================================
# BACKEND API CLIENT
# ============================================================

class AttendanceBackendClient:
    """
    HTTP client responsible for notifying the central
    FastAPI backend.

    Endpoint:
        POST /api/v1/attendance/mark

    IMPORTANT:
        The final Pydantic schema must match the backend
        implementation maintained by the backend developer.
    """

    def __init__(
        self,
        base_url: str = API_BASE_URL,
        timeout: float = API_TIMEOUT_SECONDS,
        max_retries: int = API_MAX_RETRIES,
        retry_delay: float = API_RETRY_DELAY_SECONDS,
        roll_map: Optional[dict[str, str]] = None,
        anchor_on_mark: bool = True,
    ) -> None:

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_delay = max(0.0, retry_delay)
        self.roll_map: dict[str, str] = {
            k.strip().lower(): v.strip()
            for k, v in (roll_map or {}).items()
            if k and v
        }
        self.anchor_on_mark = anchor_on_mark

        self.endpoint = (
            f"{self.base_url}"
            "/api/v1/attendance/mark"
        )

    def _resolve_roll_number(
        self,
        student_name: str,
        explicit_roll_no: Optional[str] = None,
    ) -> Optional[str]:
        if explicit_roll_no and explicit_roll_no.strip():
            return explicit_roll_no.strip()

        key = student_name.strip().lower()
        if key in self.roll_map:
            return self.roll_map[key]

        # Avoid network lookups when running unit tests against http://testserver
        if "testserver" in self.base_url or "mock" in self.base_url:
            return None

        try:
            resp = httpx.get(
                f"{self.base_url}/api/v1/attendance/students",
                timeout=min(self.timeout, 5.0),
            )
            if resp.is_success:
                students = resp.json()
                if isinstance(students, list):
                    for s in students:
                        s_name = str(s.get("name", "")).strip().lower()
                        s_roll = str(s.get("roll_number", "")).strip()
                        if s_name and s_roll:
                            self.roll_map[s_name] = s_roll
                    return self.roll_map.get(key)
        except Exception as exc:
            logger.debug("Could not resolve roll_number from /students: %s", exc)
        return None

    # ========================================================
    # PAYLOAD
    # ========================================================

    @staticmethod
    def _build_payload(
        event: AttendanceEvent,
        resolved_roll_no: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Build the attendance payload sent to FastAPI.
        Uses canonical AttendanceRequest when student_roll_no is known.
        """
        roll_no = resolved_roll_no or event.student_roll_no
        if roll_no:
            return {
                "student_roll_no": roll_no,
                "camera_id": resolve_camera_id(event.camera_id),
                "confidence_score": float(event.confidence),
                "timestamp": float(event.timestamp.timestamp()),
            }

        return {
            "student_name": event.student_name,
            "confidence": event.confidence,
            "timestamp": event.timestamp.isoformat(),
            "camera_id": event.camera_id,
        }

    def _anchor_identity_best_effort(
        self,
        event: AttendanceEvent,
        roll_no: str,
    ) -> None:
        if not self.anchor_on_mark or "testserver" in self.base_url or "mock" in self.base_url:
            return
        try:
            anchor_body: dict[str, Any] = {
                "student_name": event.student_name,
                "student_roll_no": roll_no,
                "camera_id": resolve_camera_id(event.camera_id),
                "timestamp": float(event.timestamp.timestamp()),
                "window_seconds": 15.0,
            }
            if event.face_bbox is not None and len(event.face_bbox) == 4:
                anchor_body["face_bbox"] = [int(v) for v in event.face_bbox]

            anchor_resp = httpx.post(
                f"{self.base_url}/api/v1/tracking/anchor",
                json=anchor_body,
                timeout=min(self.timeout, 5.0),
            )
            if anchor_resp.is_success:
                logger.info(
                    "Identity anchor result | student=%s | resp=%s",
                    event.student_name,
                    anchor_resp.json(),
                )
        except Exception as exc:
            logger.warning("Best-effort identity anchor failed for %s: %s", event.student_name, exc)

    # ========================================================
    # SEND EVENT
    # ========================================================

    def mark_attendance(
        self,
        event: AttendanceEvent,
    ) -> None:
        """
        Send confirmed attendance to the backend.

        Retries temporary connection/timeout failures.

        Raises
        ------
        RuntimeError
            If all attempts fail.
        """

        resolved_roll_no = self._resolve_roll_number(
            event.student_name,
            event.student_roll_no,
        )
        payload = self._build_payload(event, resolved_roll_no=resolved_roll_no)

        total_attempts = self.max_retries + 1

        for attempt in range(
            1,
            total_attempts + 1,
        ):

            try:

                logger.info(
                    "Sending attendance to backend | "
                    "student=%s | attempt=%d/%d",
                    event.student_name,
                    attempt,
                    total_attempts,
                )

                response = httpx.post(
                    self.endpoint,
                    json=payload,
                    timeout=self.timeout,
                )

                response.raise_for_status()

                logger.info(
                    "Attendance successfully sent to backend | "
                    "student=%s | status=%d",
                    event.student_name,
                    response.status_code,
                )

                if resolved_roll_no:
                    self._anchor_identity_best_effort(event, resolved_roll_no)

                return

            except httpx.TimeoutException as exc:

                logger.warning(
                    "Backend request timed out | "
                    "student=%s | attempt=%d/%d",
                    event.student_name,
                    attempt,
                    total_attempts,
                )

                if attempt == total_attempts:

                    raise RuntimeError(
                        "Attendance backend request timed out."
                    ) from exc

            except httpx.HTTPStatusError as exc:

                status_code = (
                    exc.response.status_code
                    if exc.response is not None
                    else None
                )

                response_text = (
                    exc.response.text[:500]
                    if exc.response is not None
                    else ""
                )

                # Do not blindly retry client errors such as
                # malformed payloads or validation errors.
                if (
                    status_code is not None
                    and 400 <= status_code < 500
                    and status_code != 429
                ):

                    logger.error(
                        "Backend rejected attendance request | "
                        "status=%s | student=%s | response=%s",
                        status_code,
                        event.student_name,
                        response_text,
                    )

                    raise RuntimeError(
                        "Attendance backend rejected the request."
                    ) from exc

                logger.warning(
                    "Backend returned retryable HTTP error | "
                    "status=%s | student=%s | attempt=%d/%d",
                    status_code,
                    event.student_name,
                    attempt,
                    total_attempts,
                )

                if attempt == total_attempts:

                    raise RuntimeError(
                        "Attendance backend request failed."
                    ) from exc

            except httpx.RequestError as exc:

                logger.warning(
                    "Could not connect to attendance backend | "
                    "student=%s | attempt=%d/%d | error=%s",
                    event.student_name,
                    attempt,
                    total_attempts,
                    exc,
                )

                if attempt == total_attempts:

                    raise RuntimeError(
                        "Could not connect to attendance backend."
                    ) from exc

            # ------------------------------------------------
            # Retry delay
            # ------------------------------------------------

            delay = (
                self.retry_delay
                * (2 ** (attempt - 1))
            )

            logger.info(
                "Retrying backend request in %.2f seconds.",
                delay,
            )

            time.sleep(delay)


# ============================================================
# ATTENDANCE MANAGER
# ============================================================

class AttendanceManager:
    """
    Coordinates the complete attendance pipeline.

    Pipeline
    --------

    Recognition
        ↓
    Validate event
        ↓
    TTL duplicate check
        ↓
    Google Sheets
        ↓
    FastAPI backend
        ↓
    Add student to TTL cache

    TTL:
        3600 seconds / 1 hour
    """

    def __init__(
        self,
        sheets_service: Optional[GoogleSheetsAttendance],
        backend_client: Optional[
            AttendanceBackendClient
        ] = None,
        cache_ttl: float = CACHE_TTL_SECONDS,
        cache_max_size: int = CACHE_MAX_SIZE,
        cache_timer: Optional[Callable[[], float]] = None,
    ) -> None:

        if (
            isinstance(cache_ttl, bool)
            or not isinstance(cache_ttl, (int, float))
            or not math.isfinite(cache_ttl)
            or cache_ttl <= 0
        ):
            raise ValueError("cache_ttl must be a finite positive number.")

        if isinstance(cache_max_size, bool) or not isinstance(
            cache_max_size, int
        ) or cache_max_size < 1:
            raise ValueError("cache_max_size must be a positive integer.")

        self.sheets_service = sheets_service

        self.backend_client = (
            backend_client
            if backend_client is not None
            else AttendanceBackendClient()
        )

        self.cache_ttl = cache_ttl
        self.cache_max_size = cache_max_size

        cache_kwargs: dict[str, Any] = {
            "maxsize": cache_max_size,
            "ttl": cache_ttl,
        }
        if cache_timer is not None:
            cache_kwargs["timer"] = cache_timer

        self.marked_students: TTLCache = TTLCache(**cache_kwargs)

        # Tracks students currently being persisted so concurrent
        # detections of the same student cannot both pass the
        # duplicate check while network I/O is in flight.
        self._in_flight_students: set[str] = set()

        # Protects marked_students and _in_flight_students only
        # (never held during Google Sheets or HTTP network calls).
        self._cache_lock = Lock()

        logger.info(
            "Attendance Manager initialized | "
            "ttl=%s seconds | maxsize=%d",
            self.cache_ttl,
            self.cache_max_size,
        )

    # ========================================================
    # CACHE CHECK
    # ========================================================

    def is_already_marked(
        self,
        student_name: str,
    ) -> bool:
        """
        Return True if the student is currently inside
        the attendance cooldown cache.
        """

        student_name = student_name.strip()

        with self._cache_lock:

            return (
                student_name
                in self.marked_students
            )

    # ========================================================
    # MARK ATTENDANCE
    # ========================================================

    def mark_attendance(
        self,
        student_name: str,
        confidence: float,
        camera_id: str = "classroom_entrance",
        timestamp: Optional[datetime] = None,
        student_roll_no: Optional[str] = None,
        face_bbox: Optional[list[int]] = None,
    ) -> bool:
        """
        Process one confirmed face-recognition event.

        Parameters
        ----------
        student_name:
            Recognized registered student.

        confidence:
            Recognition similarity/confidence.

        camera_id:
            Camera that produced the recognition.

        timestamp:
            Recognition timestamp. If omitted, UTC now is used.

        Returns
        -------
        bool
            True  -> new attendance recorded.

            False -> attendance already exists in the
                     current TTL window.

        Important
        ---------
        Recognition itself is NOT performed here.
        classroom_scanner.py is responsible for deciding
        whether a face is a valid recognition.
        """

        # ====================================================
        # VALIDATE STUDENT
        # ====================================================

        if not isinstance(student_name, str):
            raise TypeError("Student name must be a string.")

        student_name = student_name.strip()

        if not student_name:

            raise ValueError(
                "Student name cannot be empty."
            )

        # ====================================================
        # VALIDATE CONFIDENCE
        # ====================================================

        if isinstance(confidence, bool) or not isinstance(
            confidence, (int, float)
        ):
            raise TypeError("Confidence must be a real number.")

        confidence = float(confidence)

        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:

            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        # ====================================================
        # VALIDATE CAMERA
        # ====================================================

        if not isinstance(camera_id, str):
            raise TypeError("Camera ID must be a string.")

        camera_id = camera_id.strip()

        if not camera_id:

            raise ValueError(
                "Camera ID cannot be empty."
            )

        # ====================================================
        # TIMESTAMP
        # ====================================================

        if timestamp is None:

            timestamp = datetime.now(
                timezone.utc
            )

        elif timestamp.tzinfo is None:

            # Interpret naive timestamps as UTC.
            timestamp = timestamp.replace(
                tzinfo=timezone.utc
            )

        # ====================================================
        # CREATE EVENT
        # ====================================================

        event = AttendanceEvent(
            student_name=student_name,
            confidence=confidence,
            timestamp=timestamp,
            camera_id=camera_id,
            student_roll_no=student_roll_no,
            face_bbox=face_bbox,
        )

        logger.info(
            "Attendance event received | "
            "student=%s | confidence=%.4f | camera=%s",
            student_name,
            confidence,
            camera_id,
        )

        # ====================================================
        # DUPLICATE CHECK & IN-FLIGHT RESERVATION
        # ====================================================

        with self._cache_lock:

            if student_name in self.marked_students:

                logger.info(
                    "Duplicate attendance ignored | "
                    "student=%s | ttl=%s seconds",
                    student_name,
                    self.cache_ttl,
                )

                return False

            if student_name in self._in_flight_students:

                logger.info(
                    "Concurrent duplicate attendance ignored (in-flight) | "
                    "student=%s",
                    student_name,
                )

                return False

            # Reserve this student before releasing the lock so
            # network calls do not block other students while
            # preventing duplicate writes for the same student.
            self._in_flight_students.add(student_name)

        try:
            # ====================================================
            # GOOGLE SHEETS
            # ====================================================

            if self.sheets_service is not None:
                try:
                    self.sheets_service.mark_attendance(event)
                except Exception:
                    logger.exception(
                        "Google Sheets persistence failed | "
                        "student=%s",
                        student_name,
                    )
                    raise
            else:
                logger.debug(
                    "Google Sheets disabled; persisting attendance via backend only | student=%s",
                    student_name,
                )

            # ====================================================
            # BACKEND
            # ====================================================

            backend_success = False

            try:

                self.backend_client.mark_attendance(
                    event
                )

                backend_success = True

            except Exception:

                logger.exception(
                    "Backend attendance notification failed | "
                    "student=%s",
                    student_name,
                )

                # Google Sheets already contains the attendance.
                #
                # Do NOT raise here because the scanner could
                # immediately retry and create another Google
                # Sheets row.
                #
                # A production deployment can later replace this
                # with an outbox/message-queue mechanism.

            # ====================================================
            # CACHE
            # ====================================================

            # Google Sheets is the persistence point that must
            # succeed before the cooldown cache is updated.
            #
            # Backend failure does NOT invalidate the attendance
            # event because Google Sheets already recorded it.

            with self._cache_lock:

                self.marked_students[
                    student_name
                ] = True
                self._in_flight_students.discard(
                    student_name
                )

            # ====================================================
            # FINAL LOG
            # ====================================================

            logger.info(
                "Attendance completed | "
                "student=%s | backend_success=%s | "
                "cache_ttl=%s seconds",
                student_name,
                backend_success,
                self.cache_ttl,
            )

            return True

        finally:
            with self._cache_lock:
                self._in_flight_students.discard(
                    student_name
                )

    # ========================================================
    # CLEAR STUDENT
    # ========================================================

    def clear_student(
        self,
        student_name: str,
    ) -> None:
        """
        Remove a student from the TTL cache.

        Useful for:
            - testing
            - administrative correction
            - development
        """

        student_name = student_name.strip()

        with self._cache_lock:

            self.marked_students.pop(
                student_name,
                None,
            )

        logger.info(
            "Student removed from attendance cache | "
            "student=%s",
            student_name,
        )

    # ========================================================
    # CACHE SIZE
    # ========================================================

    def cache_size(self) -> int:
        """
        Return the number of students currently stored
        in the TTL cache.
        """

        with self._cache_lock:

            return len(
                self.marked_students
            )


# ============================================================
# FACTORY
# ============================================================

def create_attendance_manager() -> AttendanceManager:
    """
    Create the complete attendance manager using
    project configuration.
    """
    gsheet_enabled = os.getenv("GSHEET_ENABLED", "true").strip().lower() != "false"
    sheets_service: Optional[GoogleSheetsAttendance] = None
    if gsheet_enabled and CREDENTIALS_FILE.is_file():
        sheets_service = GoogleSheetsAttendance(
            credentials_file=CREDENTIALS_FILE,
            spreadsheet_name=GOOGLE_SHEET_NAME,
            worksheet_name=GOOGLE_WORKSHEET_NAME,
        )
    elif gsheet_enabled:
        logger.warning(
            "Google Sheets credentials not found at %s; running with PostgreSQL backend only.",
            CREDENTIALS_FILE,
        )

    backend_client = AttendanceBackendClient(
        base_url=API_BASE_URL,
        timeout=API_TIMEOUT_SECONDS,
        max_retries=API_MAX_RETRIES,
        retry_delay=API_RETRY_DELAY_SECONDS,
    )

    return AttendanceManager(
        sheets_service=sheets_service,
        backend_client=backend_client,
    )


# ============================================================
# DEVELOPMENT TEST
# ============================================================

def main() -> None:
    """
    Local development test.

    This test does NOT write to Google Sheets.
    It only verifies:

        1. Manager creation
        2. TTL cache insertion
        3. Duplicate detection
        4. Cache removal
    """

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
        "Initializing Attendance Manager..."
    )

    manager = create_attendance_manager()

    logger.info(
        "Attendance Manager initialized."
    )

    logger.info(
        "Configuration | "
        "ttl=%d seconds | maxsize=%d",
        CACHE_TTL_SECONDS,
        CACHE_MAX_SIZE,
    )

    logger.info(
        "Google Sheet | "
        "spreadsheet=%s | worksheet=%s",
        GOOGLE_SHEET_NAME,
        GOOGLE_WORKSHEET_NAME,
    )

    logger.info(
        "Backend API | %s",
        API_BASE_URL,
    )

    # ========================================================
    # CACHE TEST
    # ========================================================

    test_student = (
        "__attendance_manager_test__"
    )

    with manager._cache_lock:

        manager.marked_students[
            test_student
        ] = True

    assert manager.is_already_marked(
        test_student
    )

    logger.info(
        "TTL cache duplicate test passed."
    )

    # ========================================================
    # CACHE SIZE TEST
    # ========================================================

    assert manager.cache_size() >= 1

    logger.info(
        "Cache size test passed."
    )

    # ========================================================
    # REMOVE TEST
    # ========================================================

    manager.clear_student(
        test_student
    )

    assert not manager.is_already_marked(
        test_student
    )

    logger.info(
        "Cache removal test passed."
    )

    logger.info(
        "Attendance Manager development test completed."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()