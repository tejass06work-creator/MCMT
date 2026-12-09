
"""
MCMT API Adapter
----------------
Async HTTP client for communicating with the central FastAPI backend.

Responsibilities:
    1. Send attendance events.
    2. Retrieve the last known location of students.
    3. Check backend health.
    4. Handle HTTP, connection and timeout errors.
    5. Validate backend JSON responses.

Expected backend endpoints:

    GET  /health
    POST /api/v1/attendance/mark
    GET  /api/v1/bot/location/{student_name}

The adapter does not directly access PostgreSQL or Redis.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import httpx
from dotenv import load_dotenv


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.loader import get_api_base_url, resolve_camera_id

load_dotenv(REPO_ROOT / ".env")
load_dotenv(PROJECT_ROOT / ".env")

API_BASE_URL = (
    os.getenv("MCMT_API_URL")
    or os.getenv("API_BASE_URL")
    or os.getenv("BACKEND_API_URL")
    or get_api_base_url()
).strip().rstrip("/")

API_TIMEOUT = float(
    os.getenv("API_TIMEOUT", "10")
)

HEALTH_PATH = os.getenv(
    "BACKEND_HEALTH_PATH",
    "/health",
).strip() or "/health"


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("api_adapter")


# ============================================================
# CUSTOM EXCEPTIONS
# ============================================================

class APIAdapterError(Exception):
    """Base exception for API adapter errors."""


class APIConnectionError(APIAdapterError):
    """Backend connection or timeout failure."""


class APIRequestError(APIAdapterError):
    """Backend returned an unexpected response."""


class APINotFoundError(APIAdapterError):
    """Requested API endpoint does not exist."""


# ============================================================
# API ADAPTER
# ============================================================

class APIAdapter:
    """
    Asynchronous HTTP client for the MCMT backend.

    A transport can be injected for automated testing.
    """

    def __init__(
        self,
        base_url: str = API_BASE_URL,
        timeout: float = API_TIMEOUT,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        health_path: str = HEALTH_PATH,
    ) -> None:

        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("Backend URL cannot be empty.")

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("API timeout must be a finite positive number.")

        if not isinstance(health_path, str) or not health_path.strip():
            raise ValueError("Health path cannot be empty.")

        self.base_url = base_url.strip().rstrip("/")
        self.timeout = float(timeout)
        self.transport = transport
        self.health_path = "/" + health_path.strip().lstrip("/")

        logger.info(
            "API Adapter initialized | backend=%s | timeout=%ss | health_path=%s",
            self.base_url,
            self.timeout,
            self.health_path,
        )

    # --------------------------------------------------------
    # INTERNAL HTTP CLIENT
    # --------------------------------------------------------

    def _create_client(self) -> httpx.AsyncClient:
        """Create an asynchronous HTTP client."""

        return httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=5.0,
                read=self.timeout,
                write=self.timeout,
                pool=5.0,
            ),
            follow_redirects=True,
            transport=self.transport,
        )

    # --------------------------------------------------------
    # INTERNAL INPUT VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _validate_student_name(student_name: Any) -> str:
        """Validate and normalize a student name."""

        if not isinstance(student_name, str):
            raise TypeError("student_name must be a string.")

        cleaned = student_name.strip()

        if not cleaned:
            raise ValueError("student_name cannot be empty.")

        return cleaned

    @staticmethod
    def _validate_confidence(confidence: Any) -> float:
        """Validate that confidence is a finite number in [0.0, 1.0]."""

        if isinstance(confidence, bool) or not isinstance(
            confidence, (int, float)
        ):
            raise TypeError("confidence must be a real number.")

        value = float(confidence)

        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                "confidence must be a finite number between 0.0 and 1.0."
            )

        return value

    # --------------------------------------------------------
    # INTERNAL RESPONSE VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _parse_json_response(
        response: httpx.Response,
    ) -> dict[str, Any]:
        """Parse and validate a JSON object response."""

        try:
            data = response.json()

        except ValueError as exc:
            raise APIRequestError(
                "Backend returned invalid JSON."
            ) from exc

        if not isinstance(data, dict):
            raise APIRequestError(
                "Backend response must be a JSON object."
            )

        return data

    @staticmethod
    def _raise_http_error(
        response: httpx.Response,
        operation: str,
    ) -> None:
        """Convert unsuccessful HTTP responses into adapter errors."""

        status = response.status_code

        if status == 404:
            raise APINotFoundError(
                f"{operation}: requested API endpoint was not found."
            )

        if status >= 400:
            raise APIRequestError(
                f"{operation}: backend returned HTTP {status}."
            )

        if status < 200 or status >= 300:
            raise APIRequestError(
                f"{operation}: unexpected HTTP status {status}."
            )

    # --------------------------------------------------------
    # HEALTH CHECK
    # --------------------------------------------------------

    async def health_check(self) -> bool:
        """Check whether the backend health endpoint is reachable."""

        url = f"{self.base_url}{self.health_path}"

        logger.info("Checking backend health | path=%s", self.health_path)

        try:
            async with self._create_client() as client:
                response = await client.get(url)

            if response.is_success:
                logger.info("Backend health check passed.")
                return True

            logger.warning(
                "Backend health check failed | status=%s",
                response.status_code,
            )

            return False

        except httpx.TimeoutException as exc:
            logger.warning(
                "Backend health check timed out | error=%s",
                exc,
            )
            return False

        except httpx.RequestError as exc:
            logger.warning(
                "Backend health check connection failed | error=%s",
                exc,
            )
            return False

    # --------------------------------------------------------
    # MARK ATTENDANCE
    # --------------------------------------------------------

    async def mark_attendance(
        self,
        student_name: str,
        confidence: Optional[float] = None,
        camera_id: Optional[str] = None,
        timestamp: Optional[str | float] = None,
        user_id: Optional[str] = None,
        student_roll_no: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Send an attendance event to the backend.

        When student_roll_no is supplied (or running against live backend),
        sends canonical AttendanceRequest {student_roll_no, camera_id, confidence_score, timestamp}.
        """

        student_name = self._validate_student_name(student_name)

        url = f"{self.base_url}/api/v1/attendance/mark"

        # Resolve roll number in live mode when omitted
        resolved_roll = student_roll_no.strip() if isinstance(student_roll_no, str) and student_roll_no.strip() else None
        if resolved_roll is None and self.transport is None:
            try:
                async with self._create_client() as client:
                    s_resp = await client.get(f"{self.base_url}/api/v1/attendance/students")
                if s_resp.is_success:
                    for s in s_resp.json():
                        if str(s.get("name", "")).strip().lower() == student_name.lower():
                            resolved_roll = str(s.get("roll_number", "")).strip() or None
                            break
            except Exception:
                pass

        if resolved_roll is not None:
            if isinstance(timestamp, (int, float)):
                ts_float = float(timestamp)
            elif isinstance(timestamp, str) and timestamp.strip():
                ts_float = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
            else:
                ts_float = datetime.now(timezone.utc).timestamp()

            payload: dict[str, Any] = {
                "student_roll_no": resolved_roll,
                "camera_id": resolve_camera_id(camera_id or "Cam_01_Classroom"),
                "confidence_score": self._validate_confidence(confidence if confidence is not None else 0.95),
                "timestamp": ts_float,
            }
        else:
            payload = {
                "student_name": student_name,
                "status": "PRESENT",
            }
            if confidence is not None:
                payload["confidence"] = self._validate_confidence(confidence)
            if camera_id is not None:
                payload["camera_id"] = camera_id
            if timestamp is not None:
                payload["timestamp"] = timestamp
            if user_id is not None:
                payload["user_id"] = user_id

        logger.info(
            "Sending attendance | student=%s | camera=%s",
            student_name,
            camera_id,
        )

        try:
            async with self._create_client() as client:
                response = await client.post(
                    url,
                    json=payload,
                )

        except httpx.TimeoutException as exc:
            logger.error(
                "Attendance request timed out | student=%s",
                student_name,
            )

            raise APIConnectionError(
                "Backend attendance request timed out."
            ) from exc

        except httpx.RequestError as exc:
            logger.error(
                "Attendance connection failed | student=%s",
                student_name,
            )

            raise APIConnectionError(
                "Could not connect to the backend."
            ) from exc

        self._raise_http_error(
            response,
            "Attendance request",
        )

        data = self._parse_json_response(response)

        logger.info(
            "Attendance request successful | student=%s",
            student_name,
        )

        return data

    # --------------------------------------------------------
    # GET STUDENT LOCATION
    # --------------------------------------------------------

    async def get_student_location(
        self,
        student_name: str,
    ) -> Optional[dict[str, Any]]:
        """
        Retrieve the last known location of a student.

        Endpoint:
            GET /api/v1/bot/location/{student_name}

        Returns:
            Dictionary containing location information.
            None if the student was not found.
        """

        student_name = self._validate_student_name(student_name)

        encoded_name = quote(
            student_name,
            safe="",
        )

        url = (
            f"{self.base_url}"
            f"/api/v1/bot/location/"
            f"{encoded_name}"
        )

        logger.info(
            "Requesting student location | student=%s",
            student_name,
        )

        try:
            async with self._create_client() as client:
                response = await client.get(url)

        except httpx.TimeoutException as exc:
            logger.error(
                "Location request timed out | student=%s",
                student_name,
            )

            raise APIConnectionError(
                "Location request timed out."
            ) from exc

        except httpx.RequestError as exc:
            logger.error(
                "Location connection failed | student=%s",
                student_name,
            )

            raise APIConnectionError(
                "Could not connect to the backend."
            ) from exc

        # A missing student is different from a missing endpoint.
        if response.status_code == 404:
            logger.warning(
                "Student location not found | student=%s",
                student_name,
            )
            return None

        self._raise_http_error(
            response,
            "Location request",
        )

        data = self._parse_json_response(response)

        logger.info(
            "Location retrieved | student=%s",
            student_name,
        )

        return data

    # --------------------------------------------------------
    # GET LIVE LOCATIONS & TRAJECTORY
    # --------------------------------------------------------

    async def get_live_locations(self) -> dict[str, Any]:
        """Retrieve all active live locations from GET /api/v1/bot/live."""
        url = f"{self.base_url}/api/v1/bot/live"
        try:
            async with self._create_client() as client:
                response = await client.get(url)
        except httpx.TimeoutException as exc:
            raise APIConnectionError("Live locations request timed out.") from exc
        except httpx.RequestError as exc:
            raise APIConnectionError("Could not connect to the backend.") from exc

        self._raise_http_error(response, "Live locations request")
        return self._parse_json_response(response)

    async def get_student_trajectory(
        self,
        student_name: str,
    ) -> Optional[dict[str, Any]]:
        """Retrieve cross-camera trajectory from GET /api/v1/tracking/trajectory/{student_name}."""
        student_name = self._validate_student_name(student_name)
        encoded_name = quote(student_name, safe="")
        url = f"{self.base_url}/api/v1/tracking/trajectory/{encoded_name}"

        try:
            async with self._create_client() as client:
                response = await client.get(url)
        except httpx.TimeoutException as exc:
            raise APIConnectionError("Trajectory request timed out.") from exc
        except httpx.RequestError as exc:
            raise APIConnectionError("Could not connect to the backend.") from exc

        if response.status_code == 404:
            return None

        self._raise_http_error(response, "Trajectory request")
        return self._parse_json_response(response)


# ============================================================
# SHARED ADAPTER INSTANCE
# ============================================================

api_adapter = APIAdapter()


# ============================================================
# CONVENIENCE FUNCTIONS
# ============================================================

async def mark_attendance(
    student_name: str,
    confidence: Optional[float] = None,
    camera_id: Optional[str] = None,
    timestamp: Optional[str | float] = None,
    user_id: Optional[str] = None,
    student_roll_no: Optional[str] = None,
) -> dict[str, Any]:

    return await api_adapter.mark_attendance(
        student_name=student_name,
        confidence=confidence,
        camera_id=camera_id,
        timestamp=timestamp,
        user_id=user_id,
        student_roll_no=student_roll_no,
    )


async def get_student_location(
    student_name: str,
) -> Optional[dict[str, Any]]:

    return await api_adapter.get_student_location(
        student_name
    )


async def get_live_locations() -> dict[str, Any]:
    return await api_adapter.get_live_locations()


async def get_student_trajectory(
    student_name: str,
) -> Optional[dict[str, Any]]:
    return await api_adapter.get_student_trajectory(student_name)


# ============================================================
# DEVELOPMENT TEST
# ============================================================

async def _development_test() -> None:
    """Check whether the configured backend is reachable."""

    print("=" * 60)
    print("MCMT API ADAPTER TEST")
    print("=" * 60)

    print(f"Backend URL: {API_BASE_URL}")
    print(f"Timeout: {API_TIMEOUT}s")

    adapter = APIAdapter()

    healthy = await adapter.health_check()

    if healthy:
        print("PASS: Backend is reachable.")
    else:
        print("NOT REACHABLE: Backend is not running or accessible.")

    print("=" * 60)


if __name__ == "__main__":

    import asyncio

    logging.basicConfig(level=logging.INFO)

    asyncio.run(_development_test())
