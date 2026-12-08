"""
Manual Google Sheets connectivity check.

By default this script is READ-ONLY: it verifies service-account
authentication and confirms the target spreadsheet and worksheet exist
without inserting any rows.

To intentionally append a test row to the live sheet, you must BOTH:
    1. Set environment variable ALLOW_LIVE_GSHEET_WRITE=true
    2. Pass the --write-test-row command-line flag
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import gspread
from dotenv import load_dotenv
from google.oauth2.service_account import Credentials


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

CREDENTIALS_FILE = Path(
    os.getenv(
        "GOOGLE_CREDENTIALS_FILE",
        str(PROJECT_ROOT / "credentials" / "gsheet_key.json"),
    )
)

SPREADSHEET_NAME = os.getenv("GOOGLE_SHEET_NAME", "MCMT Attendance")
WORKSHEET_NAME = os.getenv("GOOGLE_WORKSHEET_NAME", "Attendance")

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


# ---------------------------------------------------------
# Manual Verification
# ---------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Google Sheets connectivity (read-only by default)."
    )
    parser.add_argument(
        "--write-test-row",
        action="store_true",
        help=(
            "Append a test row to the live Google Sheet. "
            "Requires ALLOW_LIVE_GSHEET_WRITE=true."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("GOOGLE SHEETS CONNECTION CHECK")
    print("=" * 60)
    print(f"Credentials : {CREDENTIALS_FILE}")
    print(f"Spreadsheet : {SPREADSHEET_NAME}")
    print(f"Worksheet   : {WORKSHEET_NAME}")

    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"Credentials file not found:\n{CREDENTIALS_FILE}"
        )

    credentials = Credentials.from_service_account_file(
        str(CREDENTIALS_FILE),
        scopes=SCOPES,
    )

    client = gspread.authorize(credentials)
    print("OK: Google authentication successful")

    spreadsheet = client.open(SPREADSHEET_NAME)
    print(f"OK: Spreadsheet found: {SPREADSHEET_NAME}")

    worksheet = spreadsheet.worksheet(WORKSHEET_NAME)
    print(f"OK: Worksheet found: {WORKSHEET_NAME}")

    if args.write_test_row:
        if os.getenv("ALLOW_LIVE_GSHEET_WRITE", "").lower() != "true":
            raise PermissionError(
                "Live sheet write blocked. Set ALLOW_LIVE_GSHEET_WRITE=true "
                "and pass --write-test-row to explicitly allow writing."
            )

        worksheet.append_row(
            [
                "TEST_STUDENT",
                "TEST_TIMESTAMP",
                "TEST_CAMERA",
                0.9999,
            ],
            value_input_option="USER_ENTERED",
        )
        print("OK: Explicit test row written to live sheet")
    else:
        print("SKIPPED WRITE: Read-only check completed (no rows modified).")

    print("=" * 60)
    print("GOOGLE SHEETS CHECK PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
