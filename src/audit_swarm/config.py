"""Configuration & zero-dependency .env loader."""

import os
from datetime import date
from pathlib import Path

CUTOFF_DATE = date(2024, 7, 1)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_S3_BASE_URL = "https://indian-supreme-court-judgments.s3.amazonaws.com"


def load_dotenv(env_path: Path | None = None) -> None:
    """Populate os.environ from .env without overriding already-set variables."""
    target = env_path or (PROJECT_ROOT / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_gemini_api_key() -> str | None:
    load_dotenv()
    return os.environ.get("GEMINI_API_KEY")


def get_gemini_model() -> str:
    load_dotenv()
    return os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")


def get_data_dir() -> Path:
    load_dotenv()
    return PROJECT_ROOT / os.environ.get("AUDIT_DATA_DIR", "data")


def get_db_path() -> Path:
    load_dotenv()
    return PROJECT_ROOT / os.environ.get("AUDIT_DB_PATH", "data/legal_audit.db")
