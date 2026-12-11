"""Environment-driven configuration for MediSense AI backend and services."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Lightweight .env loader (only MediSense / Tesseract keys, ignoring unrelated project env vars)
_env_file = PROJECT_ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        _k = _k.strip()
        if _k.startswith("MEDISENSE_") or _k == "TESSERACT_CMD":
            os.environ.setdefault(_k, _v.strip())


def _resolve_path(raw: str, default_rel: str) -> Path:
    val = (raw or default_rel).strip()
    p = Path(val)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


class Settings:
    ENV: str = os.getenv("MEDISENSE_ENV", "development")
    SECRET_KEY: str = os.getenv("MEDISENSE_SECRET_KEY", "medisense-local-dev-key")
    HOST: str = os.getenv("MEDISENSE_HOST", "127.0.0.1")
    PORT: int = int(os.getenv("MEDISENSE_PORT", "5001"))
    API_URL: str = os.getenv("MEDISENSE_API_URL", f"http://127.0.0.1:{PORT}")

    DB_PATH: Path = _resolve_path(os.getenv("MEDISENSE_DB_PATH", ""), "backend/medisense.db")
    UPLOAD_FOLDER: Path = _resolve_path(os.getenv("MEDISENSE_UPLOAD_FOLDER", ""), "uploads")
    BACKUP_DIR: Path = _resolve_path(os.getenv("MEDISENSE_BACKUP_DIR", ""), "backend/backups")

    MAX_UPLOAD_BYTES: int = int(os.getenv("MEDISENSE_MAX_UPLOAD_MB", "10")) * 1024 * 1024
    ALLOWED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png"}

    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv(
            "MEDISENSE_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
        ).split(",")
        if o.strip()
    ]
    RATE_LIMIT_PER_MIN: int = int(os.getenv("MEDISENSE_RATE_LIMIT_PER_MIN", "120"))
    ADMIN_TOKEN: str = os.getenv("MEDISENSE_ADMIN_TOKEN", "medisense-demo-admin")
    TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "").strip()


settings = Settings()
