"""
Automated unit tests for the MCMT Telegram Bot.

All Telegram updates, contexts, and backend API calls are mocked.
No real Telegram connection or backend HTTP requests are made.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.bot import main_bot
from src.networking.api_adapter import APIConnectionError, APIRequestError


def _make_update(
    text: object = "Where is Kavya?",
    user_id: int | None = 1001,
    has_message: bool = True,
):
    user = SimpleNamespace(id=user_id) if user_id is not None else None
    if not has_message:
        return SimpleNamespace(message=None, effective_user=user)
    message = SimpleNamespace(text=text, reply_text=AsyncMock())
    return SimpleNamespace(message=message, effective_user=user)


def _make_context(error: Exception | None = None):
    return SimpleNamespace(error=error)


# ============================================================
# 1. VALID LOCATION QUERIES
# ============================================================


@pytest.mark.asyncio
async def test_valid_location_query_returns_formatted_location(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(
        return_value={
            "location": "Library",
            "timestamp": "2026-12-05T10:15:00Z",
        }
    )
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where was Kavya last seen?")
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_awaited_once_with("Kavya")
    assert update.message.reply_text.await_count == 2
    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "Student: Kavya" in final_reply
    assert "Last known location: Library" in final_reply
    assert "2026-12-05T10:15:00Z" in final_reply


@pytest.mark.asyncio
async def test_valid_location_query_supports_nested_data_object(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(
        return_value={
            "data": {
                "last_known_location": "Block B Corridor",
                "last_seen": "11:05 AM",
            }
        }
    )
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Find Vinuthna.")
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_awaited_once_with("Vinuthna")
    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "Student: Vinuthna" in final_reply
    assert "Block B Corridor" in final_reply
    assert "11:05 AM" in final_reply


# ============================================================
# 2-3. AMBIGUOUS QUERIES & UNKNOWN INTENTS
# ============================================================


@pytest.mark.asyncio
async def test_ambiguous_query_returns_clarification_without_backend_call(
    monkeypatch,
):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock()
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where can I find this student?")
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_not_awaited()
    update.message.reply_text.assert_awaited_once()
    reply = update.message.reply_text.await_args.args[0]
    assert "student's name" in reply.lower()


@pytest.mark.asyncio
async def test_unknown_intent_returns_help_hint_without_backend_call(
    monkeypatch,
):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock()
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Good morning!")
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_not_awaited()
    update.message.reply_text.assert_awaited_once()
    reply = update.message.reply_text.await_args.args[0]
    assert "locate a student" in reply.lower()


# ============================================================
# 4-7. BACKEND 404, TIMEOUT, CONNECTION & SERVER ERRORS
# ============================================================


@pytest.mark.asyncio
async def test_student_not_found_404_returns_friendly_message(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where is Kavya?")
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_awaited_once_with("Kavya")
    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "No location information" in final_reply
    assert "Kavya" in final_reply


@pytest.mark.asyncio
async def test_backend_timeout_returns_safe_unavailable_message(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(
        side_effect=APIConnectionError("Location request timed out.")
    )
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where is Kavya?")
    await main_bot.handle_message(update, _make_context())

    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "currently unavailable" in final_reply.lower()


@pytest.mark.asyncio
async def test_backend_connection_failure_returns_safe_message(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(
        side_effect=APIConnectionError("Could not connect to the backend.")
    )
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where is Kavya?")
    await main_bot.handle_message(update, _make_context())

    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "currently unavailable" in final_reply.lower()


@pytest.mark.asyncio
async def test_backend_server_error_returns_safe_message(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(
        side_effect=APIRequestError("Location request: backend returned HTTP 500.")
    )
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where is Kavya?")
    await main_bot.handle_message(update, _make_context())

    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "currently unavailable" in final_reply.lower()
    assert "500" not in final_reply


# ============================================================
# 8-11. UPDATE SAFETY, NON-TEXT, EMPTY & MALFORMED RESPONSES
# ============================================================


@pytest.mark.asyncio
async def test_missing_update_message_does_not_crash():
    no_msg_update = _make_update(has_message=False)

    await main_bot.handle_message(no_msg_update, _make_context())
    await main_bot.start_command(no_msg_update, _make_context())
    await main_bot.help_command(no_msg_update, _make_context())
    await main_bot.handle_message(None, _make_context())  # type: ignore[arg-type]
    await main_bot.start_command(None, _make_context())  # type: ignore[arg-type]
    await main_bot.help_command(None, _make_context())  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize("non_text", [None, 12345, {"photo": "id"}])
async def test_non_text_telegram_messages_ignored_safely(monkeypatch, non_text):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock()
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text=non_text)
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_not_awaited()
    update.message.reply_text.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_text", ["", "   ", "\n\t"])
async def test_empty_messages_return_validation_prompt(monkeypatch, empty_text):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock()
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text=empty_text)
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_not_awaited()
    update.message.reply_text.assert_awaited_once_with(
        "Please send a valid message."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_payload,expected_fragment",
    [
        (["Lab 1"], "unexpected response"),
        ({"status": "ok"}, "did not provide a recognized location field"),
        ({"location": "   "}, "did not provide a recognized location field"),
    ],
)
async def test_malformed_backend_responses_handled_safely(
    monkeypatch, bad_payload, expected_fragment
):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(return_value=bad_payload)
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where is Kavya?")
    await main_bot.handle_message(update, _make_context())

    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert expected_fragment in final_reply.lower()


# ============================================================
# 12-13. TELEGRAM AUTHORIZATION (ALLOWLIST)
# ============================================================


@pytest.mark.asyncio
async def test_unauthorized_user_blocked_on_commands_and_queries(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", {111, 222})
    api_mock = AsyncMock()
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    for handler in (
        main_bot.start_command,
        main_bot.help_command,
        main_bot.handle_message,
    ):
        update = _make_update(text="Where is Kavya?", user_id=999)
        await handler(update, _make_context())
        update.message.reply_text.assert_awaited_once_with(
            "You are not authorized to use this bot."
        )

    api_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_authorized_user_allowed_when_allowlist_configured(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", {111, 222})
    api_mock = AsyncMock(return_value={"location": "Cafeteria"})
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where is Kavya?", user_id=111)
    await main_bot.handle_message(update, _make_context())

    api_mock.assert_awaited_once_with("Kavya")
    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "Cafeteria" in final_reply


# ============================================================
# 14-15. CREDENTIAL-SAFE ERROR HANDLING & COMMAND COMPATIBILITY
# ============================================================


@pytest.mark.asyncio
async def test_error_handler_redacts_bot_token_from_logs(monkeypatch, caplog):
    fake_token = "123456:FAKE_SECRET_TOKEN_FOR_TEST"
    monkeypatch.setattr(main_bot, "TELEGRAM_BOT_TOKEN", fake_token)

    err = RuntimeError(f"Failed request to https://api.telegram.org/bot{fake_token}/getUpdates")

    with caplog.at_level(logging.ERROR, logger="main_bot"):
        await main_bot.error_handler(_make_update(), _make_context(error=err))

    assert fake_token not in caplog.text
    assert "[REDACTED]" in caplog.text


@pytest.mark.asyncio
async def test_unexpected_exception_does_not_leak_internal_details(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())
    api_mock = AsyncMock(side_effect=RuntimeError("db_password=supersecret"))
    monkeypatch.setattr(main_bot, "get_student_location", api_mock)

    update = _make_update(text="Where is Kavya?")
    await main_bot.handle_message(update, _make_context())

    final_reply = update.message.reply_text.await_args_list[-1].args[0]
    assert "unexpected error" in final_reply.lower()
    assert "supersecret" not in final_reply


@pytest.mark.asyncio
async def test_start_and_help_commands_reply_for_authorized_user(monkeypatch):
    monkeypatch.setattr(main_bot, "ALLOWED_USER_IDS", set())

    start_update = _make_update(text="/start")
    await main_bot.start_command(start_update, _make_context())
    start_reply = start_update.message.reply_text.await_args.args[0]
    assert "Welcome" in start_reply

    help_update = _make_update(text="/help")
    await main_bot.help_command(help_update, _make_context())
    help_reply = help_update.message.reply_text.await_args.args[0]
    assert "Help" in help_reply


def test_main_raises_runtime_error_when_token_missing(monkeypatch):
    monkeypatch.setattr(main_bot, "TELEGRAM_BOT_TOKEN", "")
    with pytest.raises(RuntimeError, match="TELEGRAM_BOT_TOKEN"):
        main_bot.main()
