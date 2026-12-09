"""
MCMT Individual Module Service Launcher
---------------------------------------
Provides a single CLI entry point for launching one assigned service
at a time:

    python run_services.py --register
    python run_services.py --scanner
    python run_services.py --bot
    python run_services.py --all

Importing this module does not start any service.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

# Enforce CPU-only TensorFlow/DeepFace before any module imports TF.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parents[1]

for _p in (str(REPO_ROOT), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_EMBEDDINGS_FILE = PROJECT_ROOT / "data" / "registered_embeddings.json"
DEFAULT_STUDENTS_DIR = PROJECT_ROOT / "src" / "face_reid" / "students"
DEFAULT_CREDENTIALS_FILE = PROJECT_ROOT / "credentials" / "gsheet_key.json"

logger = logging.getLogger("run_services")


class ConfigurationError(RuntimeError):
    """Raised when required service configuration or files are missing."""


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with mutually exclusive service flags."""

    parser = argparse.ArgumentParser(
        prog="run_services.py",
        description=(
            "Launch one MCMT Face Attendance & NLP Chatbot service at a time."
        ),
    )

    service_group = parser.add_mutually_exclusive_group(required=True)
    service_group.add_argument(
        "--bot",
        action="store_true",
        help="Start the Telegram location chatbot (src.bot.main_bot.main).",
    )
    service_group.add_argument(
        "--scanner",
        action="store_true",
        help=(
            "Start the classroom face recognition scanner "
            "(src.face_reid.classroom_scanner.main)."
        ),
    )
    service_group.add_argument(
        "--register",
        action="store_true",
        help=(
            "Run student face registration "
            "(src.face_reid.register_students.register_students)."
        ),
    )
    service_group.add_argument(
        "--all",
        action="store_true",
        help=(
            "Start both the classroom scanner and Telegram bot concurrently "
            "(does not run student registration)."
        ),
    )

    return parser


# ============================================================
# CONFIGURATION VALIDATION (SECRET-SAFE)
# ============================================================


def validate_bot_config() -> None:
    """Verify required Telegram bot configuration without exposing secrets."""

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise ConfigurationError(
            "TELEGRAM_BOT_TOKEN is missing. Copy .env.example to .env "
            "and configure your Telegram bot token."
        )


def validate_scanner_config(
    embeddings_file: Optional[Path] = None,
) -> None:
    """Verify required local files before starting the classroom scanner."""
    qdrant_mode = os.getenv("MCMT_QDRANT_FACE_SEARCH", "false").strip().lower() == "true"

    target_embeddings = (
        Path(embeddings_file)
        if embeddings_file is not None
        else DEFAULT_EMBEDDINGS_FILE
    )

    if not target_embeddings.is_file():
        if qdrant_mode:
            logger.warning(
                "Local embeddings file not found (%s); using Qdrant face_embeddings.",
                target_embeddings,
            )
        else:
            raise ConfigurationError(
                f"Registered embeddings file not found: {target_embeddings}. "
                "Run 'python run_services.py --register' first."
            )

    gsheet_enabled = os.getenv("GSHEET_ENABLED", "true").strip().lower() != "false"
    credentials_path = Path(
        os.getenv("GOOGLE_CREDENTIALS_FILE", str(DEFAULT_CREDENTIALS_FILE))
    )
    if gsheet_enabled and not credentials_path.is_file():
        raise ConfigurationError(
            f"Google Sheets credentials file not found: {credentials_path}. "
            "Place your service-account JSON at GOOGLE_CREDENTIALS_FILE or set GSHEET_ENABLED=false."
        )
    if not gsheet_enabled:
        logger.warning("GSHEET_ENABLED=false; Google Sheets export disabled (PostgreSQL primary).")


def validate_register_config(
    students_dir: Optional[Path] = None,
) -> None:
    """Verify the student photographs directory exists before registration."""

    target_dir = (
        Path(students_dir)
        if students_dir is not None
        else DEFAULT_STUDENTS_DIR
    )

    if not target_dir.is_dir():
        raise ConfigurationError(
            f"Student images directory not found: {target_dir}. "
            "Create one subfolder per student containing face photos."
        )


# ============================================================
# SERVICE LAUNCHERS (LAZY IMPORTS)
# ============================================================


def launch_bot() -> None:
    """Validate configuration and start the Telegram bot."""

    validate_bot_config()
    from src.bot.main_bot import main as bot_main

    bot_main()


def launch_scanner() -> None:
    """Validate configuration and start the classroom scanner."""

    validate_scanner_config()
    from src.face_reid.classroom_scanner import main as scanner_main

    scanner_main()


def launch_register() -> None:
    """Validate configuration and run student face registration."""

    validate_register_config()
    from src.face_reid.register_students import BackendEmbeddingSync, register_students

    registered = register_students()
    sync_enabled = os.getenv("MCMT_SYNC_BACKEND", "true").strip().lower() != "false"
    if registered and sync_enabled:
        try:
            BackendEmbeddingSync().sync_embeddings(registered)
            logger.info("Registered embeddings synced with backend.")
        except Exception:
            logger.exception(
                "Backend embedding synchronization failed; local embeddings JSON remains saved."
            )


def _spawn_service_process(flag: str) -> subprocess.Popen:
    """Spawn a child Python process for a single service flag."""

    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), flag],
        cwd=str(PROJECT_ROOT),
    )


def _stop_process(
    process: Optional[subprocess.Popen],
    service_name: str,
    timeout: float = 5.0,
) -> None:
    """Gracefully terminate a child process, escalating to kill on timeout."""

    if process is None or process.poll() is not None:
        return

    logger.info("Stopping %s process...", service_name)
    try:
        process.terminate()
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        logger.warning(
            "%s did not exit within %.1fs; forcing termination.",
            service_name,
            timeout,
        )
        process.kill()
        process.wait(timeout=timeout)
    except Exception:
        logger.exception("Error while stopping %s process.", service_name)


def launch_all(
    poll_interval: float = 0.25,
    shutdown_timeout: float = 5.0,
) -> int:
    """
    Validate configuration for both services and run the classroom scanner
    and Telegram bot concurrently in managed child processes.

    Registration is intentionally NOT run under --all.
    """

    validate_scanner_config()
    validate_bot_config()

    scanner_proc: Optional[subprocess.Popen] = None
    bot_proc: Optional[subprocess.Popen] = None

    try:
        try:
            scanner_proc = _spawn_service_process("--scanner")
        except Exception as exc:
            print(
                f"Failed to start classroom scanner: {exc}",
                file=sys.stderr,
            )
            return 1

        try:
            bot_proc = _spawn_service_process("--bot")
        except Exception as exc:
            print(
                f"Failed to start Telegram bot: {exc}. "
                "Stopping classroom scanner.",
                file=sys.stderr,
            )
            _stop_process(scanner_proc, "classroom scanner", shutdown_timeout)
            return 1

        logger.info(
            "Started classroom scanner and Telegram bot concurrently."
        )

        while True:
            scanner_rc = scanner_proc.poll()
            bot_rc = bot_proc.poll()

            if scanner_rc is not None and bot_rc is not None:
                if scanner_rc == 0 and bot_rc == 0:
                    return 0
                print(
                    "Services exited with errors "
                    f"(scanner={scanner_rc}, bot={bot_rc}).",
                    file=sys.stderr,
                )
                return 1

            if scanner_rc is not None:
                if scanner_rc != 0:
                    print(
                        f"Classroom scanner exited with error (code {scanner_rc}). "
                        "Stopping Telegram bot.",
                        file=sys.stderr,
                    )
                    return 1
                print("Classroom scanner stopped. Stopping Telegram bot.")
                return 0

            if bot_rc is not None:
                if bot_rc != 0:
                    print(
                        f"Telegram bot exited with error (code {bot_rc}). "
                        "Stopping classroom scanner.",
                        file=sys.stderr,
                    )
                    return 1
                print("Telegram bot stopped. Stopping classroom scanner.")
                return 0

            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print("\nService stopped by user.")
        return 0

    finally:
        _stop_process(bot_proc, "Telegram bot", shutdown_timeout)
        _stop_process(scanner_proc, "classroom scanner", shutdown_timeout)


# ============================================================
# CLI ENTRY POINT
# ============================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments and launch the requested service safely."""

    parser = build_parser()
    args = parser.parse_args(argv)

    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(PROJECT_ROOT / ".env")

    try:
        if args.bot:
            launch_bot()
            return 0
        if args.scanner:
            launch_scanner()
            return 0
        if args.register:
            launch_register()
            return 0
        if args.all:
            return launch_all()
        return 0

    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print("\nService stopped by user.")
        return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    sys.exit(main())
