
"""
Automated tests for the MCMT API Adapter.

These tests use httpx.MockTransport.
They do not require Tejas's FastAPI backend.
"""

import json
import math
import unittest

import httpx
import pytest

from src.networking.api_adapter import (
    APIAdapter,
    APIConnectionError,
    APINotFoundError,
    APIRequestError,
)


BASE_URL = "http://testserver"


class TestAPIAdapter(unittest.IsolatedAsyncioTestCase):

    # --------------------------------------------------------
    # HEALTH CHECK
    # --------------------------------------------------------

    async def test_health_check_success(self):

        def handler(request):
            return httpx.Response(200, json={"status": "ok"})

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        result = await adapter.health_check()

        self.assertTrue(result)

    # --------------------------------------------------------
    # ATTENDANCE POST
    # --------------------------------------------------------

    async def test_attendance_success(self):

        def handler(request):

            self.assertEqual(request.method, "POST")

            self.assertEqual(
                request.url.path,
                "/api/v1/attendance/mark",
            )

            payload = request.read()
            self.assertIn(b"Rahul", payload)
            self.assertIn(b"PRESENT", payload)

            return httpx.Response(
                200,
                json={"success": True},
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        result = await adapter.mark_attendance(
            student_name="Rahul",
            confidence=0.95,
            camera_id="Cam_01",
        )

        self.assertTrue(result["success"])

    # --------------------------------------------------------
    # LOCATION GET
    # --------------------------------------------------------

    async def test_location_success(self):

        def handler(request):

            self.assertEqual(request.method, "GET")

            self.assertEqual(
                request.url.path,
                "/api/v1/bot/location/Rahul",
            )

            return httpx.Response(
                200,
                json={
                    "location": "Cafeteria",
                    "timestamp": "11:42 AM",
                },
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        result = await adapter.get_student_location("Rahul")

        self.assertEqual(
            result["location"],
            "Cafeteria",
        )

    # --------------------------------------------------------
    # URL ENCODING
    # --------------------------------------------------------

    async def test_location_name_with_spaces(self):

        def handler(request):

            self.assertEqual(
                request.url.raw_path,
                b"/api/v1/bot/location/Mary%20Jane",
            )

            return httpx.Response(
                200,
                json={"location": "Library"},
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        result = await adapter.get_student_location("Mary Jane")

        self.assertEqual(result["location"], "Library")

    # --------------------------------------------------------
    # STUDENT NOT FOUND
    # --------------------------------------------------------

    async def test_student_not_found(self):

        def handler(request):
            return httpx.Response(
                404,
                json={"detail": "Student not found"},
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        result = await adapter.get_student_location("Rahul")

        self.assertIsNone(result)

    # --------------------------------------------------------
    # CONNECTION FAILURE
    # --------------------------------------------------------

    async def test_connection_error(self):

        def handler(request):
            raise httpx.ConnectError(
                "Connection refused",
                request=request,
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        with self.assertRaises(APIConnectionError):
            await adapter.get_student_location("Rahul")

    # --------------------------------------------------------
    # TIMEOUT
    # --------------------------------------------------------

    async def test_timeout_error(self):

        def handler(request):
            raise httpx.ReadTimeout(
                "Request timed out",
                request=request,
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        with self.assertRaises(APIConnectionError):
            await adapter.get_student_location("Rahul")

    # --------------------------------------------------------
    # SERVER ERROR
    # --------------------------------------------------------

    async def test_server_error(self):

        def handler(request):
            return httpx.Response(
                500,
                json={"detail": "Internal server error"},
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        with self.assertRaises(APIRequestError):
            await adapter.get_student_location("Rahul")

    # --------------------------------------------------------
    # INVALID JSON
    # --------------------------------------------------------

    async def test_invalid_json(self):

        def handler(request):
            return httpx.Response(
                200,
                content=b"invalid json",
            )

        adapter = APIAdapter(
            base_url=BASE_URL,
            transport=httpx.MockTransport(handler),
        )

        with self.assertRaises(APIRequestError):
            await adapter.get_student_location("Rahul")

    # --------------------------------------------------------
    # EMPTY STUDENT NAME
    # --------------------------------------------------------

    async def test_empty_student_name(self):

        adapter = APIAdapter(base_url=BASE_URL)

        with self.assertRaises(ValueError):
            await adapter.get_student_location("   ")


# ============================================================
# ADDITIONAL PYTEST COVERAGE (CONSTRUCTOR, VALIDATION & ERRORS)
# ============================================================


@pytest.mark.parametrize("bad_url", ["", "   ", None, 123])
def test_constructor_rejects_invalid_base_url(bad_url):
    with pytest.raises(ValueError, match="Backend URL"):
        APIAdapter(base_url=bad_url)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_timeout",
    [0, -1, -0.5, float("nan"), float("inf"), float("-inf"), True, False, "10"],
)
def test_constructor_rejects_invalid_timeout(bad_timeout):
    with pytest.raises(ValueError, match="timeout"):
        APIAdapter(base_url=BASE_URL, timeout=bad_timeout)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_health_path", ["", "   ", None, 42])
def test_constructor_rejects_invalid_health_path(bad_health_path):
    with pytest.raises(ValueError, match="Health path"):
        APIAdapter(
            base_url=BASE_URL,
            health_path=bad_health_path,  # type: ignore[arg-type]
        )


def test_constructor_normalizes_base_url_and_health_path():
    adapter = APIAdapter(
        base_url="  http://testserver///  ",
        timeout=5,
        health_path="api/v1/health",
    )
    assert adapter.base_url == "http://testserver"
    assert adapter.timeout == 5.0
    assert adapter.health_path == "/api/v1/health"


@pytest.mark.asyncio
async def test_health_check_uses_instance_health_path():
    captured_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_paths.append(request.url.path)
        return httpx.Response(200, json={"status": "healthy"})

    adapter = APIAdapter(
        base_url=BASE_URL,
        health_path="/api/v1/health",
        transport=httpx.MockTransport(handler),
    )

    assert await adapter.health_check() is True
    assert captured_paths == ["/api/v1/health"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [404, 500, 503])
async def test_health_check_non_success_returns_false(status_code: int):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": "unhealthy"})

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    assert await adapter.health_check() is False


@pytest.mark.asyncio
async def test_health_check_timeout_returns_false():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    assert await adapter.health_check() is False


@pytest.mark.asyncio
async def test_health_check_connection_error_returns_false():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Refused", request=request)

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    assert await adapter.health_check() is False


@pytest.mark.asyncio
async def test_mark_attendance_sends_exact_optional_fields():
    received_body: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal received_body
        received_body = json.loads(request.read().decode("utf-8"))
        return httpx.Response(201, json={"recorded": True})

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    result = await adapter.mark_attendance(
        student_name="  Kavya  ",
        confidence=0.92,
        camera_id="classroom_entrance",
        timestamp="2026-12-05T08:00:00+00:00",
        user_id="stu_001",
    )

    assert result == {"recorded": True}
    assert received_body == {
        "student_name": "Kavya",
        "status": "PRESENT",
        "confidence": 0.92,
        "camera_id": "classroom_entrance",
        "timestamp": "2026-12-05T08:00:00+00:00",
        "user_id": "stu_001",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary_confidence", [0.0, 1.0, 0, 1])
async def test_mark_attendance_accepts_boundary_confidence(boundary_confidence):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    result = await adapter.mark_attendance(
        student_name="Vinuthna",
        confidence=boundary_confidence,
    )
    assert result == {"ok": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_name", [None, 123, ["Kavya"]])
async def test_mark_attendance_rejects_non_string_name(bad_name):
    adapter = APIAdapter(base_url=BASE_URL)
    with pytest.raises(TypeError, match="student_name"):
        await adapter.mark_attendance(student_name=bad_name)  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_name", ["", "   "])
async def test_mark_attendance_rejects_empty_name(bad_name):
    adapter = APIAdapter(base_url=BASE_URL)
    with pytest.raises(ValueError, match="student_name"):
        await adapter.mark_attendance(student_name=bad_name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_confidence",
    [-0.01, 1.01, -1.0, 2.0, math.nan, math.inf, -math.inf],
)
async def test_mark_attendance_rejects_out_of_range_or_non_finite_confidence(
    bad_confidence,
):
    adapter = APIAdapter(base_url=BASE_URL)
    with pytest.raises(ValueError, match="confidence"):
        await adapter.mark_attendance(
            student_name="Kavya",
            confidence=bad_confidence,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_confidence", [True, False, "0.9"])
async def test_mark_attendance_rejects_non_numeric_confidence(bad_confidence):
    adapter = APIAdapter(base_url=BASE_URL)
    with pytest.raises(TypeError, match="confidence"):
        await adapter.mark_attendance(
            student_name="Kavya",
            confidence=bad_confidence,  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_mark_attendance_404_raises_not_found_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Endpoint not found"})

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(APINotFoundError):
        await adapter.mark_attendance(student_name="Kavya")


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 422, 500, 503])
async def test_mark_attendance_http_errors_raise_request_error(status_code: int):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": "error"})

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(APIRequestError):
        await adapter.mark_attendance(student_name="Kavya")


@pytest.mark.asyncio
async def test_mark_attendance_timeout_raises_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(APIConnectionError):
        await adapter.mark_attendance(student_name="Kavya")


@pytest.mark.asyncio
async def test_mark_attendance_connection_error_raises_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(APIConnectionError):
        await adapter.mark_attendance(student_name="Kavya")


@pytest.mark.asyncio
async def test_mark_attendance_invalid_json_raises_request_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(APIRequestError, match="invalid JSON"):
        await adapter.mark_attendance(student_name="Kavya")


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [[1, 2, 3], "plain-string", 123, None])
async def test_mark_attendance_non_dict_json_raises_request_error(payload):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(APIRequestError, match="JSON object"):
        await adapter.mark_attendance(student_name="Kavya")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_name", [None, 42, ["Rahul"]])
async def test_location_rejects_non_string_name(bad_name):
    adapter = APIAdapter(base_url=BASE_URL)
    with pytest.raises(TypeError, match="student_name"):
        await adapter.get_student_location(bad_name)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_location_encodes_special_characters():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.raw_path == b"/api/v1/bot/location/A%2FB%20C%3FD"
        return httpx.Response(200, json={"location": "Lab 2"})

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    result = await adapter.get_student_location("  A/B C?D  ")
    assert result == {"location": "Lab 2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [["Cafeteria"], "Cafeteria", None])
async def test_location_non_dict_json_raises_request_error(payload):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    adapter = APIAdapter(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(APIRequestError, match="JSON object"):
        await adapter.get_student_location("Kavya")


if __name__ == "__main__":
    unittest.main(verbosity=2)
