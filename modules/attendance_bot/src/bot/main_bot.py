
"""
MCMT Telegram Location Bot
--------------------------
Responsibilities:
    1. Receive messages from Telegram.
    2. Parse natural-language location queries.
    3. Extract student names.
    4. Request the student's latest location through the API adapter.
    5. Return readable responses to Telegram users.

The bot does not access PostgreSQL or Redis directly.
The central FastAPI backend handles data retrieval.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]

load_dotenv(REPO_ROOT / ".env")
load_dotenv(PROJECT_ROOT / ".env")

for _p in (str(REPO_ROOT), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ============================================================
# PROJECT MODULES
# ============================================================

from src.bot.nlp_parser import parse_query
from src.networking.api_adapter import (
    APIAdapterError,
    get_live_locations,
    get_student_location,
    get_student_trajectory,
)


# ============================================================
# CONFIGURATION
# ============================================================

TELEGRAM_BOT_TOKEN = os.getenv(
    "TELEGRAM_BOT_TOKEN", ""
).strip()

ALLOWED_USER_IDS = {
    int(value.strip())
    for value in os.getenv(
        "TELEGRAM_ALLOWED_USER_IDS", ""
    ).split(",")
    if value.strip().isdigit()
}


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("main_bot")

# Avoid logging Telegram API URLs containing the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def _sanitize_error_text(error: object) -> str:
    """Redact the configured Telegram bot token from logged error strings."""

    text = str(error)
    if TELEGRAM_BOT_TOKEN:
        text = text.replace(TELEGRAM_BOT_TOKEN, "[REDACTED]")
    return text


# ============================================================
# ACCESS CONTROL
# ============================================================

def is_authorized(update: Update) -> bool:
    """Check whether the Telegram user is authorized."""

    if update is None:
        return False

    user = getattr(update, "effective_user", None)

    if user is None:
        return False

    # Empty allowlist permits development testing.
    if not ALLOWED_USER_IDS:
        return True

    return getattr(user, "id", None) in ALLOWED_USER_IDS


# ============================================================
# LOCATION RESPONSE FORMATTER
# ============================================================

def format_location_response(
    student_name: str,
    data: dict[str, Any],
) -> str:
    """Convert backend location data into readable text."""

    if not isinstance(data, dict):
        return (
            f"I received an unexpected response format for {student_name}. "
            "Please try again later."
        )

    if isinstance(data.get("data"), dict):
        data = data["data"]

    location = (
        data.get("location")
        or data.get("last_known_location")
        or data.get("camera_location")
        or data.get("camera_id")
    )

    if isinstance(location, str):
        location = location.strip()

    timestamp = (
        data.get("timestamp")
        or data.get("last_seen")
        or data.get("updated_at")
    )

    if not location:
        return (
            f"I received a response for {student_name}, "
            "but the backend did not provide a recognized "
            "location field. Please check the backend response schema."
        )

    response = [
        f"Student: {student_name}",
        f"Last known location: {location}",
    ]

    if timestamp:
        response.append(f"Last detected: {timestamp}")

    response.append(
        "\nNote: This is the last known camera-based location, "
        "not necessarily the student's current real-time location."
    )

    return "\n".join(response)


def format_live_response(data: dict[str, Any]) -> str:
    """Format /api/v1/bot/live output into a readable campus presence list."""
    locations = data.get("locations", []) if isinstance(data, dict) else []
    if not locations:
        return "No active tracked identities are currently on campus."
    lines = [f"Active Campus Presence ({len(locations)}):"]
    for item in locations:
        name = item.get("student_name", "Unknown")
        cam = item.get("last_known_location", "Unknown")
        ts = item.get("timestamp", "")
        lines.append(f"- {name}: {cam}" + (f" ({ts})" if ts else ""))
    return "\n".join(lines)


def format_trajectory_response(student_name: str, data: dict[str, Any]) -> str:
    """Format /api/v1/tracking/trajectory/{student_name} into a camera path summary."""
    seq = data.get("camera_sequence", []) if isinstance(data, dict) else []
    total_obs = data.get("total_observations", 0) if isinstance(data, dict) else 0
    if not seq:
        return f"No trajectory observations found for {student_name}."
    path_str = " -> ".join(str(c) for c in seq)
    return (
        f"Student: {student_name}\n"
        f"Trajectory: {path_str}\n"
        f"Observations: {total_obs} across {len(seq)} segment(s)"
    )


async def lookup_student_location(student_name: str) -> str:
    """Direct helper for offline/scripted verification of location queries."""
    data = await get_student_location(student_name)
    if data is None:
        return f"No location information is currently available for {student_name}."
    return format_location_response(student_name, data)


async def lookup_campus_live() -> str:
    """Direct helper for offline/scripted verification of live campus presence."""
    data = await get_live_locations()
    return format_live_response(data)


async def lookup_student_trajectory(student_name: str) -> str:
    """Direct helper for offline/scripted verification of cross-camera trajectory."""
    data = await get_student_trajectory(student_name)
    if data is None:
        return f"No trajectory observations found for {student_name}."
    return format_trajectory_response(student_name, data)


async def live_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    if update is None or getattr(update, "message", None) is None:
        return
    if not is_authorized(update):
        await update.message.reply_text("You are not authorized to use this bot.")
        return
    try:
        reply = await lookup_campus_live()
    except APIAdapterError:
        reply = "The campus location service is currently unavailable. Please try again later."
    await update.message.reply_text(reply)


# ============================================================
# START COMMAND
# ============================================================

async def start_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:

    if update is None or getattr(update, "message", None) is None:
        return

    if not is_authorized(update):
        await update.message.reply_text(
            "You are not authorized to use this bot."
        )
        return

    welcome_message = (
        "Welcome to the MCMT Campus Location Assistant!\n\n"
        "I can help you find a student's last known "
        "camera-based location.\n\n"
        "Try asking:\n"
        "• Where is Rahul?\n"
        "• Find Kavya\n"
        "• Can you locate Vinuthna?\n\n"
        "Type /help for assistance."
    )

    await update.message.reply_text(welcome_message)


# ============================================================
# HELP COMMAND
# ============================================================

async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:

    if update is None or getattr(update, "message", None) is None:
        return

    if not is_authorized(update):
        await update.message.reply_text(
            "You are not authorized to use this bot."
        )
        return

    help_message = (
        "MCMT Location Assistant Help\n\n"
        "Ask questions in natural language.\n\n"
        "Supported examples:\n"
        "1. Where is Rahul?\n"
        "2. Find Kavya\n"
        "3. Locate Abhishek\n"
        "4. Where is Vinuthna right now?\n\n"
        "I will identify the student name and request "
        "the latest available location from the backend."
    )

    await update.message.reply_text(help_message)


# ============================================================
# MESSAGE HANDLER
# ============================================================

async def handle_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Process incoming Telegram text messages."""

    if update is None or getattr(update, "message", None) is None:
        return

    raw_text = getattr(update.message, "text", None)

    if not isinstance(raw_text, str):
        return

    if not is_authorized(update):
        await update.message.reply_text(
            "You are not authorized to use this bot."
        )
        return

    user_message = raw_text.strip()

    logger.info("Received a Telegram text message.")

    # --------------------------------------------------------
    # STEP 1: NLP PARSING
    # --------------------------------------------------------

    try:
        parsed_result = parse_query(user_message)

    except (ValueError, TypeError) as exc:
        logger.warning("Invalid user message: %s", exc)

        await update.message.reply_text(
            "Please send a valid message."
        )
        return

    except Exception:
        logger.exception("NLP parser failed.")

        await update.message.reply_text(
            "Sorry, I could not process your message."
        )
        return

    # --------------------------------------------------------
    # STEP 2: HANDLE UNCLEAR OR UNSUPPORTED MESSAGES
    # --------------------------------------------------------

    # If the user has expressed location intent but has not
    # supplied a valid name, request clarification.
    if parsed_result.needs_clarification:
        await update.message.reply_text(
            parsed_result.message
        )
        return

    if parsed_result.intent == "campus_presence":
        try:
            live_data = await get_live_locations()
            await update.message.reply_text(format_live_response(live_data))
        except APIAdapterError:
            await update.message.reply_text(
                "The campus location service is currently unavailable. Please try again later."
            )
        return

    if parsed_result.intent == "trajectory":
        target_name = parsed_result.student_name or ""
        try:
            traj_data = await get_student_trajectory(target_name)
            if traj_data is None:
                await update.message.reply_text(
                    f"No trajectory observations found for {target_name}."
                )
            else:
                await update.message.reply_text(
                    format_trajectory_response(target_name, traj_data)
                )
        except APIAdapterError:
            await update.message.reply_text(
                "The campus location service is currently unavailable. Please try again later."
            )
        return

    # If the message is unrelated to location lookup,
    # display the parser's actual fallback response.
    if parsed_result.intent != "locate_person":
        await update.message.reply_text(
            parsed_result.message
        )
        return

    student_name = parsed_result.student_name

    if not student_name:
        await update.message.reply_text(
            "Please provide the student's name."
        )
        return

    logger.info(
        "Location intent identified | student=%s",
        student_name,
    )

    await update.message.reply_text(
        f"Looking up the latest available location of "
        f"{student_name}..."
    )

    # --------------------------------------------------------
    # STEP 3: CALL CENTRAL BACKEND THROUGH API ADAPTER
    # --------------------------------------------------------

    try:
        location_data = await get_student_location(
            student_name
        )

    except APIAdapterError as exc:
        logger.error(
            "Backend request failed | student=%s | error=%s",
            student_name,
            exc,
        )

        await update.message.reply_text(
            "The campus location service is currently "
            "unavailable. Please try again later."
        )
        return

    except Exception:
        logger.exception(
            "Unexpected error during location lookup."
        )

        await update.message.reply_text(
            "An unexpected error occurred while retrieving "
            "the student's location."
        )
        return

    # --------------------------------------------------------
    # STEP 4: HANDLE STUDENT NOT FOUND
    # --------------------------------------------------------

    if location_data is None:
        await update.message.reply_text(
            f"No location information is currently available "
            f"for {student_name}."
        )
        return

    # --------------------------------------------------------
    # STEP 5: VALIDATE BACKEND RESPONSE
    # --------------------------------------------------------

    if not isinstance(location_data, dict):
        logger.error("Unexpected backend response type.")

        await update.message.reply_text(
            "The backend returned an unexpected response."
        )
        return

    # --------------------------------------------------------
    # STEP 6: FORMAT AND RETURN LOCATION
    # --------------------------------------------------------

    response_message = format_location_response(
        student_name,
        location_data,
    )

    await update.message.reply_text(response_message)

    logger.info(
        "Location response delivered | student=%s",
        student_name,
    )


# ============================================================
# TELEGRAM ERROR HANDLER
# ============================================================

async def error_handler(
    update: object,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:

    err = getattr(context, "error", None)
    if err is None:
        logger.error("Telegram application error (no exception attached).")
        return

    logger.error(
        "Telegram application error | type=%s | detail=%s",
        type(err).__name__,
        _sanitize_error_text(err),
    )


# ============================================================
# BOT INITIALIZATION
# ============================================================

def main() -> None:
    """Initialize and start the Telegram bot."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is missing from the .env file."
        )

    application = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .build()
    )

    # Register commands.
    application.add_handler(
        CommandHandler("start", start_command)
    )

    application.add_handler(
        CommandHandler("help", help_command)
    )

    application.add_handler(
        CommandHandler("live", live_command)
    )

    # Register ordinary text messages.
    application.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handle_message,
        )
    )

    # Register error handling.
    application.add_error_handler(error_handler)

    logger.info("MCMT Telegram bot initialized.")
    logger.info("Starting Telegram polling...")

    application.run_polling(
        allowed_updates=Update.ALL_TYPES
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"[SETUP REQUIRED] {exc}")
        raise SystemExit(1)
