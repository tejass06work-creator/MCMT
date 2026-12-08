# GitHub Readiness Checklist

This checklist verifies that `D:\MCMT_Face_Attendance_NLP` is clean, documented, and safe before initializing Git or pushing to a **Private** GitHub repository.

---

## 1. Current Git Repository Status

- **Git Initialized**: **No** (no `.git/` directory currently exists in `D:\MCMT_Face_Attendance_NLP`).
- Because Git has not been initialized yet, `git status` and `git check-ignore -v` have **not** been executed. Run the verification commands in Section 4 immediately after `git init` and **before** `git add` or `git commit`.

---

## 2. Pre-Commit Security & Privacy Checklist

| # | Check | Status | Verification Basis |
| :---: | :--- | :---: | :--- |
| 1 | `.env` is excluded | **Configured** | `.gitignore` contains `.env` and `.env.*` |
| 2 | Google service-account credentials are excluded | **Configured** | `.gitignore` contains `credentials/`, `*gsheet_key*.json`, `*service_account*.json`, `*.key.json`, `*.pem` |
| 3 | Real student photographs are excluded | **Configured** | `.gitignore` contains `src/face_reid/students/` |
| 4 | `data/registered_embeddings.json` is excluded | **Configured** | `.gitignore` contains `data/` and `data/registered_embeddings.json` |
| 5 | `.venv` and cache directories are excluded | **Configured** | `.gitignore` contains `.venv/`, `venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `*.log`, `logs/`, `*.tmp` |
| 6 | `.env.example` is included | **Verified** | `.gitignore` has `!.env.example`; file exists with placeholder values only |
| 7 | Synthetic fixtures under `tests/fixtures/` are included | **Verified** | `tests/fixtures/sample_embeddings.json` and `sample_api_payloads.json` are not ignored and use only `"Sample_Student_*"` identifiers |
| 8 | Tests and documentation are included | **Verified** | `tests/` (273 passing tests), `README.md`, `pytest.ini`, `docs/TEST_REPORT.md`, `docs/TEJAS_HANDOVER.md`, `docs/TEJAS_API_CONTRACT_REQUEST.md`, `docs/PDF_REQUIREMENT_COMPLETION_MATRIX.md`, `docs/GITHUB_READINESS.md` |
| 9 | No actual Telegram token or API key in tracked files | **Verified** | Audited source, tests, `.env.example`, `README.md`, and `docs/`; no real tokens or keys present |
| 10 | No private student information in tracked files | **Verified** | Real photos (`src/face_reid/students/`) and real embeddings (`data/registered_embeddings.json`) are excluded; synthetic fixtures use fictional IDs only |
| 11 | `README.md` commands and folder structure are accurate | **Verified** | Verified against actual directory tree and `run_services.py --help` |
| 12 | Repository visibility recommendation | **Action Required** | Create the GitHub repository as **Private** initially |

---

## 3. Token & Credential Hygiene Reminder

- If the local Telegram bot token in `.env` was ever shared, pasted into logs, or exposed previously, **revoke it via `@BotFather` (`/revoke`) and generate a new token** before production use.
- Set `TELEGRAM_ALLOWED_USER_IDS` in `.env` before running the bot outside local development.
- Never run `test_gsheet.py --write-test-row` unless intentionally testing live Google Sheets writes with `ALLOW_LIVE_GSHEET_WRITE=true`.

---

## 4. Required Commands Before First Commit (Run After Approval)

When you are ready to initialize Git locally, run these checks **before committing**:

```powershell
# 1. Initialize Git locally
git init

# 2. Verify .gitignore blocks all sensitive local paths
git check-ignore -v .env credentials/gsheet_key.json data/registered_embeddings.json src/face_reid/students/ .venv/

# 3. Verify safe files ARE trackable (should return no match / exit code 1)
git check-ignore -v .env.example tests/fixtures/sample_embeddings.json tests/fixtures/sample_api_payloads.json

# 4. Inspect untracked files carefully before staging
git status --short
```

Confirm that `.env`, `credentials/`, `data/`, `src/face_reid/students/`, and `.venv/` do **not** appear in `git status --short` before running `git add` or `git commit`.
