"""
Automated unit tests for Attendance Manager.

All external services (Google Sheets and FastAPI HTTP backend) are
mocked. No real Google Sheets rows are written and no real network
requests are sent.
"""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from src.logic import attendance_manager as am


class FakeClock:
    """Deterministic clock for TTLCache expiration tests."""

    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_manager(
    sheets_mock: MagicMock | None = None,
    backend_mock: MagicMock | None = None,
    cache_ttl: float = 3600,
    cache_max_size: int = 100,
    cache_timer=None,
) -> tuple[am.AttendanceManager, MagicMock, MagicMock]:
    sheets = sheets_mock if sheets_mock is not None else MagicMock()
    backend = backend_mock if backend_mock is not None else MagicMock()
    manager = am.AttendanceManager(
        sheets_service=sheets,
        backend_client=backend,
        cache_ttl=cache_ttl,
        cache_max_size=cache_max_size,
        cache_timer=cache_timer,
    )
    return manager, sheets, backend


# ============================================================
# CACHE DUPLICATE PREVENTION, TTL EXPIRY & CAPACITY
# ============================================================


def test_duplicate_prevention_within_ttl():
    manager, sheets, backend = _make_manager(cache_ttl=3600)

    assert manager.mark_attendance("Kavya", 0.94, camera_id="cam_1") is True
    assert manager.mark_attendance("Kavya", 0.96, camera_id="cam_1") is False

    assert sheets.mark_attendance.call_count == 1
    assert backend.mark_attendance.call_count == 1
    assert manager.is_already_marked("Kavya") is True
    assert manager.cache_size() == 1


def test_ttl_expiry_allows_remarking_after_cooldown():
    clock = FakeClock(initial=1000.0)
    manager, sheets, backend = _make_manager(
        cache_ttl=60.0,
        cache_timer=clock,
    )

    assert manager.mark_attendance("Vinuthna", 0.92) is True
    clock.advance(59.0)
    assert manager.mark_attendance("Vinuthna", 0.92) is False
    assert sheets.mark_attendance.call_count == 1

    # Advance past 60s TTL
    clock.advance(2.0)
    assert manager.is_already_marked("Vinuthna") is False
    assert manager.mark_attendance("Vinuthna", 0.93) is True
    assert sheets.mark_attendance.call_count == 2
    assert backend.mark_attendance.call_count == 2


def test_cache_capacity_evicts_when_full():
    clock = FakeClock(initial=100.0)
    manager, sheets, _ = _make_manager(
        cache_ttl=3600.0,
        cache_max_size=2,
        cache_timer=clock,
    )

    assert manager.mark_attendance("Student1", 0.90) is True
    clock.advance(1.0)
    assert manager.mark_attendance("Student2", 0.90) is True
    clock.advance(1.0)
    assert manager.mark_attendance("Student3", 0.90) is True

    assert manager.cache_size() == 2
    assert manager.is_already_marked("Student1") is False
    assert manager.is_already_marked("Student2") is True
    assert manager.is_already_marked("Student3") is True


def test_clear_student_removes_from_cache():
    manager, _, _ = _make_manager()

    assert manager.mark_attendance("Kavya", 0.95) is True
    assert manager.is_already_marked("Kavya") is True

    manager.clear_student("  Kavya  ")
    assert manager.is_already_marked("Kavya") is False
    assert manager.cache_size() == 0


# ============================================================
# CONCURRENCY SAFETY (TOCTOU FIX)
# ============================================================


def test_concurrent_same_student_detections_write_exactly_once():
    num_threads = 6
    barrier = threading.Barrier(num_threads)

    sheets = MagicMock()
    backend = MagicMock()

    def slow_sheets_write(event):
        time.sleep(0.05)

    sheets.mark_attendance.side_effect = slow_sheets_write
    manager, _, _ = _make_manager(sheets_mock=sheets, backend_mock=backend)

    results: list[bool] = []
    results_lock = threading.Lock()

    def worker():
        barrier.wait(timeout=5)
        recorded = manager.mark_attendance("Kavya", 0.95, camera_id="cam_01")
        with results_lock:
            results.append(recorded)

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert results.count(True) == 1
    assert results.count(False) == num_threads - 1
    assert sheets.mark_attendance.call_count == 1
    assert backend.mark_attendance.call_count == 1


def test_concurrent_different_students_do_not_block_each_other():
    """
    Prove that _cache_lock is NOT held during network calls:
    two threads for different students must enter sheets.mark_attendance
    concurrently and meet at a 2-thread barrier without deadlocking.
    """

    sheets_barrier = threading.Barrier(2)
    sheets = MagicMock()
    backend = MagicMock()

    def concurrent_sheets_write(event):
        sheets_barrier.wait(timeout=3)

    sheets.mark_attendance.side_effect = concurrent_sheets_write
    manager, _, _ = _make_manager(sheets_mock=sheets, backend_mock=backend)

    outcomes: dict[str, bool] = {}

    def worker(name: str):
        outcomes[name] = manager.mark_attendance(name, 0.92)

    t1 = threading.Thread(target=worker, args=("Kavya",))
    t2 = threading.Thread(target=worker, args=("Vinuthna",))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert outcomes == {"Kavya": True, "Vinuthna": True}
    assert sheets.mark_attendance.call_count == 2
    assert backend.mark_attendance.call_count == 2


# ============================================================
# FAILURE HANDLING & RESERVATION CLEANUP
# ============================================================


def test_sheets_failure_raises_does_not_cache_and_releases_reservation():
    sheets = MagicMock()
    sheets.mark_attendance.side_effect = [
        RuntimeError("Google Sheets unavailable"),
        None,
    ]
    backend = MagicMock()

    manager, _, _ = _make_manager(sheets_mock=sheets, backend_mock=backend)

    # First attempt fails at Google Sheets
    with pytest.raises(RuntimeError, match="Google Sheets unavailable"):
        manager.mark_attendance("Kavya", 0.91)

    assert manager.is_already_marked("Kavya") is False
    assert backend.mark_attendance.call_count == 0
    assert "Kavya" not in manager._in_flight_students

    # Reservation was released, so a subsequent retry succeeds cleanly
    assert manager.mark_attendance("Kavya", 0.91) is True
    assert manager.is_already_marked("Kavya") is True
    assert backend.mark_attendance.call_count == 1


def test_backend_failure_still_caches_and_prevents_duplicate_sheet_rows():
    sheets = MagicMock()
    backend = MagicMock()
    backend.mark_attendance.side_effect = RuntimeError("Backend down")

    manager, _, _ = _make_manager(sheets_mock=sheets, backend_mock=backend)

    # First call succeeds in Sheets, backend fails -> does NOT raise, IS cached
    assert manager.mark_attendance("Kavya", 0.93) is True
    assert manager.is_already_marked("Kavya") is True
    assert "Kavya" not in manager._in_flight_students

    # Second detection within TTL is ignored -> NO duplicate Google Sheets row
    assert manager.mark_attendance("Kavya", 0.94) is False
    assert sheets.mark_attendance.call_count == 1
    assert backend.mark_attendance.call_count == 1


# ============================================================
# TIMESTAMPS & GOOGLE SHEETS ADAPTER (MOCKED)
# ============================================================


def test_naive_timestamp_normalized_to_utc():
    manager, sheets, _ = _make_manager()
    naive_ts = datetime(2026, 12, 5, 10, 30, 0)

    assert manager.mark_attendance("Kavya", 0.95, timestamp=naive_ts) is True

    recorded_event = sheets.mark_attendance.call_args.args[0]
    assert recorded_event.timestamp.tzinfo == timezone.utc
    assert recorded_event.camera_id == "classroom_entrance"


def test_google_sheets_service_missing_credentials_raises(tmp_path):
    service = am.GoogleSheetsAttendance(
        credentials_file=tmp_path / "missing_key.json",
        spreadsheet_name="Fake Sheet",
        worksheet_name="Attendance",
    )
    event = am.AttendanceEvent(
        student_name="Kavya",
        confidence=0.95,
        timestamp=datetime.now(timezone.utc),
    )

    with pytest.raises(FileNotFoundError):
        service.mark_attendance(event)


def test_google_sheets_service_appends_expected_row_format(monkeypatch, tmp_path):
    fake_cred_file = tmp_path / "fake_key.json"
    fake_cred_file.write_text("{}", encoding="utf-8")

    fake_worksheet = MagicMock()
    fake_spreadsheet = MagicMock()
    fake_spreadsheet.worksheet.return_value = fake_worksheet
    fake_client = MagicMock()
    fake_client.open.return_value = fake_spreadsheet

    monkeypatch.setattr(
        am.Credentials,
        "from_service_account_file",
        MagicMock(return_value=MagicMock()),
    )
    monkeypatch.setattr(am.gspread, "authorize", MagicMock(return_value=fake_client))

    service = am.GoogleSheetsAttendance(
        credentials_file=fake_cred_file,
        spreadsheet_name="Mock Sheet",
        worksheet_name="Attendance",
    )
    ts = datetime(2026, 12, 5, 8, 0, 0, tzinfo=timezone.utc)
    event = am.AttendanceEvent(
        student_name="Kavya",
        confidence=0.95126,
        timestamp=ts,
        camera_id="cam_01",
    )

    service.mark_attendance(event)

    fake_worksheet.append_row.assert_called_once_with(
        ["Kavya", ts.isoformat(), "cam_01", 0.9513],
        value_input_option="USER_ENTERED",
    )


# ============================================================
# BACKEND CLIENT HTTP RETRY BEHAVIOR (MOCKED)
# ============================================================


def _sample_event() -> am.AttendanceEvent:
    return am.AttendanceEvent(
        student_name="Kavya",
        confidence=0.95,
        timestamp=datetime(2026, 12, 5, 8, 0, 0, tzinfo=timezone.utc),
        camera_id="cam_01",
    )


def test_backend_client_retries_on_timeout_then_succeeds(monkeypatch):
    monkeypatch.setattr(am.time, "sleep", MagicMock())
    request = httpx.Request("POST", "http://testserver/api/v1/attendance/mark")
    ok_response = httpx.Response(200, request=request, json={"ok": True})

    post_mock = MagicMock(
        side_effect=[
            httpx.ReadTimeout("timeout", request=request),
            ok_response,
        ]
    )
    monkeypatch.setattr(am.httpx, "post", post_mock)

    client = am.AttendanceBackendClient(
        base_url="http://testserver",
        timeout=5.0,
        max_retries=2,
        retry_delay=0.1,
    )
    client.mark_attendance(_sample_event())

    assert post_mock.call_count == 2


def test_backend_client_retries_on_500_and_raises_after_exhaustion(monkeypatch):
    monkeypatch.setattr(am.time, "sleep", MagicMock())
    request = httpx.Request("POST", "http://testserver/api/v1/attendance/mark")
    err_response = httpx.Response(500, request=request, text="server error")

    post_mock = MagicMock(return_value=err_response)
    monkeypatch.setattr(am.httpx, "post", post_mock)

    client = am.AttendanceBackendClient(
        base_url="http://testserver",
        max_retries=2,
        retry_delay=0.1,
    )

    with pytest.raises(RuntimeError, match="Attendance backend request failed"):
        client.mark_attendance(_sample_event())

    assert post_mock.call_count == 3  # 1 initial + 2 retries


def test_backend_client_does_not_retry_on_400_client_error(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(am.time, "sleep", sleep_mock)
    request = httpx.Request("POST", "http://testserver/api/v1/attendance/mark")
    bad_req = httpx.Response(422, request=request, text="validation error")

    post_mock = MagicMock(return_value=bad_req)
    monkeypatch.setattr(am.httpx, "post", post_mock)

    client = am.AttendanceBackendClient(
        base_url="http://testserver",
        max_retries=2,
        retry_delay=0.1,
    )

    with pytest.raises(RuntimeError, match="rejected"):
        client.mark_attendance(_sample_event())

    assert post_mock.call_count == 1
    sleep_mock.assert_not_called()


def test_backend_client_connection_error_exhausts_retries(monkeypatch):
    monkeypatch.setattr(am.time, "sleep", MagicMock())
    request = httpx.Request("POST", "http://testserver/api/v1/attendance/mark")

    post_mock = MagicMock(
        side_effect=httpx.ConnectError("refused", request=request)
    )
    monkeypatch.setattr(am.httpx, "post", post_mock)

    client = am.AttendanceBackendClient(
        base_url="http://testserver",
        max_retries=1,
        retry_delay=0.1,
    )

    with pytest.raises(RuntimeError, match="Could not connect"):
        client.mark_attendance(_sample_event())

    assert post_mock.call_count == 2


# ============================================================
# INPUT & CONSTRUCTOR VALIDATION
# ============================================================


@pytest.mark.parametrize("bad_ttl", [0, -10, math.nan, math.inf, True])
def test_manager_rejects_invalid_cache_ttl(bad_ttl):
    with pytest.raises(ValueError, match="cache_ttl"):
        _make_manager(cache_ttl=bad_ttl)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_size", [0, -1, True])
def test_manager_rejects_invalid_cache_max_size(bad_size):
    with pytest.raises(ValueError, match="cache_max_size"):
        _make_manager(cache_max_size=bad_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_mark_attendance_rejects_empty_student_name(bad_name):
    manager, _, _ = _make_manager()
    with pytest.raises(ValueError, match="Student name"):
        manager.mark_attendance(bad_name, 0.95)


@pytest.mark.parametrize("bad_name", [None, 123])
def test_mark_attendance_rejects_non_string_student_name(bad_name):
    manager, _, _ = _make_manager()
    with pytest.raises(TypeError, match="Student name"):
        manager.mark_attendance(bad_name, 0.95)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_conf", [-0.1, 1.1, math.nan, math.inf])
def test_mark_attendance_rejects_invalid_confidence(bad_conf):
    manager, _, _ = _make_manager()
    with pytest.raises(ValueError, match="Confidence"):
        manager.mark_attendance("Kavya", bad_conf)


@pytest.mark.parametrize("bad_conf", [True, False, "0.9"])
def test_mark_attendance_rejects_non_numeric_confidence(bad_conf):
    manager, _, _ = _make_manager()
    with pytest.raises(TypeError, match="Confidence"):
        manager.mark_attendance("Kavya", bad_conf)  # type: ignore[arg-type]


def test_mark_attendance_rejects_empty_camera_id():
    manager, _, _ = _make_manager()
    with pytest.raises(ValueError, match="Camera ID"):
        manager.mark_attendance("Kavya", 0.95, camera_id="   ")
