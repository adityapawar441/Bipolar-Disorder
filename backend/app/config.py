"""Local SQLite uses an install-specific signing key. Deployments supply their own."""
import os
import secrets
import tempfile
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / "backend" / ".env")


DATA_DIR = Path(os.getenv("MINDSCREEN_DATA_DIR") or (
    Path(os.getenv("LOCALAPPDATA") or os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "MindScreen"
)).expanduser().resolve()


def default_database():
    target = DATA_DIR / "mindscreen.db"
    legacy = ROOT / "mindscreen.db"
    if not os.getenv("MINDSCREEN_DATA_DIR") and not target.exists() and legacy.is_file():
        target = legacy
    else:
        DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    return f"sqlite:///{target.as_posix()}"


def get_signing_key(database_url):
    configured = os.getenv("SECRET_KEY", "").strip()
    if configured:
        if len(configured.encode()) < 32 or configured.startswith("mindscreen-research-secret-key"):
            raise ValueError("Set SECRET_KEY to a unique random secret of at least 32 bytes.")
        return configured
    if not database_url.startswith("sqlite"):
        raise ValueError("Set SECRET_KEY before starting with an external database.")

    DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = DATA_DIR / ".mindscreen-key"
    if not path.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=DATA_DIR, delete=False) as temp:
            temp.write(secrets.token_urlsafe(48))
        try:
            # Publish only a complete key, even when two workers start together.
            try:
                if os.name == "nt":
                    os.rename(temp.name, path)  # Windows rename never replaces an existing file.
                else:
                    os.link(temp.name, path)
            except FileExistsError:
                pass
        finally:
            Path(temp.name).unlink(missing_ok=True)
    key = path.read_text().strip()
    if len(key) < 32:
        raise ValueError("Local signing key is incomplete. Restore it or set SECRET_KEY.")
    return key


class Settings:
    PROJECT_NAME = "MindScreen AI"
    VERSION = "1.0.0"
    API_V1_STR = "/api"
    DATABASE_URL = os.getenv("DATABASE_URL") or default_database()
    SECRET_KEY = get_signing_key(DATABASE_URL)
    ALGORITHM = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7
    BACKEND_CORS_ORIGINS = [origin.strip() for origin in os.getenv(
        "BACKEND_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",") if origin.strip()]


settings = Settings()
