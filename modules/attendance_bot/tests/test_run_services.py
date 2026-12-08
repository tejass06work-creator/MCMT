"""
Automated tests for run_services.py CLI launcher.

All service entry points and environment checks are mocked.
No real Telegram polling, webcam capture, registration, backend,
or Google Sheets calls are performed.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

import run_services


def test_importing_launcher_does_not_start_any_service(monkeypatch):
    bot_mock = MagicMock()
    scanner_mock = MagicMock()
    register_mock = MagicMock()

    monkeypatch.setattr("src.bot.main_bot.main", bot_mock)
    monkeypatch.setattr("src.face_reid.classroom_scanner.main", scanner_mock)
    monkeypatch.setattr(
        "src.face_reid.register_students.register_students", register_mock
    )

    importlib.reload(run_services)

    bot_mock.assert_not_called()
    scanner_mock.assert_not_called()
    register_mock.assert_not_called()


def test_cli_help_exits_zero_and_lists_services(capsys):
    with pytest.raises(SystemExit) as exc_info:
        run_services.main(["--help"])

    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--bot" in out
    assert "--scanner" in out
    assert "--register" in out
    assert "--all" in out


def test_missing_service_selection_exits_with_error(capsys):
    with pytest.raises(SystemExit) as exc_info:
        run_services.main([])

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "one of the arguments" in err.lower()


@pytest.mark.parametrize(
    "conflicting_args",
    [
        ["--bot", "--scanner"],
        ["--bot", "--register"],
        ["--scanner", "--register"],
        ["--bot", "--scanner", "--register"],
    ],
)
def test_conflicting_service_options_rejected(conflicting_args, capsys):
    with pytest.raises(SystemExit) as exc_info:
        run_services.main(conflicting_args)

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "not allowed with argument" in err.lower()


def test_valid_bot_selection_invokes_bot_main(monkeypatch):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-test-token")
    bot_mock = MagicMock()
    monkeypatch.setattr("src.bot.main_bot.main", bot_mock)

    exit_code = run_services.main(["--bot"])

    assert exit_code == 0
    bot_mock.assert_called_once_with()


def test_valid_scanner_selection_invokes_scanner_main(monkeypatch, tmp_path):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    emb_file = tmp_path / "registered_embeddings.json"
    emb_file.write_text("{}", encoding="utf-8")
    cred_file = tmp_path / "gsheet_key.json"
    cred_file.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(run_services, "DEFAULT_EMBEDDINGS_FILE", emb_file)
    monkeypatch.setenv("GOOGLE_CREDENTIALS_FILE", str(cred_file))

    scanner_mock = MagicMock()
    monkeypatch.setattr("src.face_reid.classroom_scanner.main", scanner_mock)

    exit_code = run_services.main(["--scanner"])

    assert exit_code == 0
    scanner_mock.assert_called_once_with()


def test_valid_register_selection_invokes_register_students(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    students_dir = tmp_path / "students"
    students_dir.mkdir()
    monkeypatch.setattr(run_services, "DEFAULT_STUDENTS_DIR", students_dir)

    register_mock = MagicMock(return_value={})
    monkeypatch.setattr(
        "src.face_reid.register_students.register_students", register_mock
    )

    exit_code = run_services.main(["--register"])

    assert exit_code == 0
    register_mock.assert_called_once_with()


def test_missing_bot_token_returns_friendly_error_without_secret(
    monkeypatch, capsys
):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    bot_mock = MagicMock()
    monkeypatch.setattr("src.bot.main_bot.main", bot_mock)

    exit_code = run_services.main(["--bot"])

    assert exit_code == 1
    bot_mock.assert_not_called()
    err = capsys.readouterr().err
    assert "TELEGRAM_BOT_TOKEN" in err


def test_missing_scanner_embeddings_returns_friendly_error(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    monkeypatch.setattr(
        run_services,
        "DEFAULT_EMBEDDINGS_FILE",
        tmp_path / "nonexistent.json",
    )
    scanner_mock = MagicMock()
    monkeypatch.setattr("src.face_reid.classroom_scanner.main", scanner_mock)

    exit_code = run_services.main(["--scanner"])

    assert exit_code == 1
    scanner_mock.assert_not_called()
    err = capsys.readouterr().err
    assert "Registered embeddings file not found" in err


def test_missing_scanner_credentials_returns_friendly_error(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    emb_file = tmp_path / "registered_embeddings.json"
    emb_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_services, "DEFAULT_EMBEDDINGS_FILE", emb_file)
    monkeypatch.setenv(
        "GOOGLE_CREDENTIALS_FILE", str(tmp_path / "missing_key.json")
    )

    scanner_mock = MagicMock()
    monkeypatch.setattr("src.face_reid.classroom_scanner.main", scanner_mock)

    exit_code = run_services.main(["--scanner"])

    assert exit_code == 1
    scanner_mock.assert_not_called()
    err = capsys.readouterr().err
    assert "Google Sheets credentials file not found" in err


def test_missing_students_dir_returns_friendly_error(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    monkeypatch.setattr(
        run_services, "DEFAULT_STUDENTS_DIR", tmp_path / "missing_students"
    )
    register_mock = MagicMock()
    monkeypatch.setattr(
        "src.face_reid.register_students.register_students", register_mock
    )

    exit_code = run_services.main(["--register"])

    assert exit_code == 1
    register_mock.assert_not_called()
    err = capsys.readouterr().err
    assert "Student images directory not found" in err


def test_keyboard_interrupt_handled_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-test-token")
    monkeypatch.setattr(
        "src.bot.main_bot.main", MagicMock(side_effect=KeyboardInterrupt)
    )

    exit_code = run_services.main(["--bot"])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "stopped by user" in out.lower()


# ============================================================
# COMBINED SERVICE ORCHESTRATION (--all) TESTS
# ============================================================


def _configure_valid_all_env(monkeypatch, tmp_path):
    monkeypatch.setattr(run_services, "load_dotenv", MagicMock())
    emb_file = tmp_path / "registered_embeddings.json"
    emb_file.write_text("{}", encoding="utf-8")
    cred_file = tmp_path / "gsheet_key.json"
    cred_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_services, "DEFAULT_EMBEDDINGS_FILE", emb_file)
    monkeypatch.setenv("GOOGLE_CREDENTIALS_FILE", str(cred_file))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-test-token")


def _make_fake_process(poll_sequence):
    proc = MagicMock()
    it = iter(poll_sequence)
    last = poll_sequence[-1]

    def _poll():
        nonlocal last
        try:
            last = next(it)
        except StopIteration:
            pass
        return last

    proc.poll.side_effect = _poll
    proc.wait.return_value = 0
    return proc


@pytest.mark.parametrize(
    "conflicting_args",
    [
        ["--all", "--bot"],
        ["--all", "--scanner"],
        ["--all", "--register"],
    ],
)
def test_all_conflicts_with_single_service_flags(conflicting_args, capsys):
    with pytest.raises(SystemExit) as exc_info:
        run_services.main(conflicting_args)

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "not allowed with argument" in err.lower()


def test_all_starts_scanner_and_bot_concurrently_without_register(
    monkeypatch, tmp_path
):
    _configure_valid_all_env(monkeypatch, tmp_path)
    monkeypatch.setattr(run_services.time, "sleep", MagicMock())

    # Both run concurrently for 2 poll cycles, then exit cleanly (0)
    scanner_proc = _make_fake_process([None, None, 0])
    bot_proc = _make_fake_process([None, None, 0])

    spawned_flags: list[str] = []

    def fake_spawn(flag: str):
        spawned_flags.append(flag)
        return scanner_proc if flag == "--scanner" else bot_proc

    monkeypatch.setattr(run_services, "_spawn_service_process", fake_spawn)
    register_mock = MagicMock()
    monkeypatch.setattr(
        "src.face_reid.register_students.register_students", register_mock
    )

    exit_code = run_services.main(["--all"])

    assert exit_code == 0
    assert spawned_flags == ["--scanner", "--bot"]
    register_mock.assert_not_called()


def test_all_scanner_startup_failure_reports_error_without_spawning_bot(
    monkeypatch, tmp_path, capsys
):
    _configure_valid_all_env(monkeypatch, tmp_path)

    spawned_flags: list[str] = []

    def fake_spawn(flag: str):
        spawned_flags.append(flag)
        raise OSError("Cannot spawn scanner")

    monkeypatch.setattr(run_services, "_spawn_service_process", fake_spawn)

    exit_code = run_services.main(["--all"])

    assert exit_code == 1
    assert spawned_flags == ["--scanner"]
    err = capsys.readouterr().err
    assert "Failed to start classroom scanner" in err


def test_all_bot_startup_failure_cleans_up_scanner(
    monkeypatch, tmp_path, capsys
):
    _configure_valid_all_env(monkeypatch, tmp_path)

    scanner_proc = _make_fake_process([None, None])

    def fake_spawn(flag: str):
        if flag == "--scanner":
            return scanner_proc
        raise OSError("Cannot spawn bot")

    monkeypatch.setattr(run_services, "_spawn_service_process", fake_spawn)

    exit_code = run_services.main(["--all"])

    assert exit_code == 1
    scanner_proc.terminate.assert_called()
    scanner_proc.wait.assert_called()
    err = capsys.readouterr().err
    assert "Failed to start Telegram bot" in err


def test_all_scanner_runtime_crash_stops_bot_cleanly(
    monkeypatch, tmp_path, capsys
):
    _configure_valid_all_env(monkeypatch, tmp_path)
    monkeypatch.setattr(run_services.time, "sleep", MagicMock())

    scanner_proc = _make_fake_process([None, 1])
    bot_proc = _make_fake_process([None, None, None])

    def fake_spawn(flag: str):
        return scanner_proc if flag == "--scanner" else bot_proc

    monkeypatch.setattr(run_services, "_spawn_service_process", fake_spawn)

    exit_code = run_services.main(["--all"])

    assert exit_code == 1
    bot_proc.terminate.assert_called_once()
    bot_proc.wait.assert_called_once()
    err = capsys.readouterr().err
    assert "Classroom scanner exited with error" in err


def test_all_bot_runtime_crash_stops_scanner_cleanly(
    monkeypatch, tmp_path, capsys
):
    _configure_valid_all_env(monkeypatch, tmp_path)
    monkeypatch.setattr(run_services.time, "sleep", MagicMock())

    scanner_proc = _make_fake_process([None, None, None])
    bot_proc = _make_fake_process([None, 2])

    def fake_spawn(flag: str):
        return scanner_proc if flag == "--scanner" else bot_proc

    monkeypatch.setattr(run_services, "_spawn_service_process", fake_spawn)

    exit_code = run_services.main(["--all"])

    assert exit_code == 1
    scanner_proc.terminate.assert_called_once()
    scanner_proc.wait.assert_called_once()
    err = capsys.readouterr().err
    assert "Telegram bot exited with error" in err


def test_all_keyboard_interrupt_stops_both_services_cleanly(
    monkeypatch, tmp_path, capsys
):
    _configure_valid_all_env(monkeypatch, tmp_path)

    scanner_proc = _make_fake_process([None, None])
    bot_proc = _make_fake_process([None, None])

    def fake_spawn(flag: str):
        return scanner_proc if flag == "--scanner" else bot_proc

    monkeypatch.setattr(run_services, "_spawn_service_process", fake_spawn)
    monkeypatch.setattr(
        run_services.time, "sleep", MagicMock(side_effect=KeyboardInterrupt)
    )

    exit_code = run_services.main(["--all"])

    assert exit_code == 0
    scanner_proc.terminate.assert_called_once()
    bot_proc.terminate.assert_called_once()
    out = capsys.readouterr().out
    assert "stopped by user" in out.lower()


def test_stop_process_escalates_to_kill_on_timeout():
    proc = _make_fake_process([None])
    proc.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="python", timeout=1.0),
        0,
    ]

    run_services._stop_process(proc, "scanner", timeout=1.0)

    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    assert proc.wait.call_count == 2


def test_all_missing_config_prevents_spawning_any_process(
    monkeypatch, tmp_path, capsys
):
    _configure_valid_all_env(monkeypatch, tmp_path)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)

    spawn_mock = MagicMock()
    monkeypatch.setattr(run_services, "_spawn_service_process", spawn_mock)

    exit_code = run_services.main(["--all"])

    assert exit_code == 1
    spawn_mock.assert_not_called()
    err = capsys.readouterr().err
    assert "TELEGRAM_BOT_TOKEN" in err
