"""Start the browser-test backend with disposable accounts and history."""
import os
import secrets
import sys
import tempfile
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    with tempfile.TemporaryDirectory(prefix="mindscreen-e2e-") as temp:
        os.environ.update(
            MINDSCREEN_DATA_DIR=temp,
            DATABASE_URL=f"sqlite:///{(Path(temp) / 'test.db').as_posix()}",
            SECRET_KEY=secrets.token_urlsafe(48),
            BACKEND_CORS_ORIGINS="http://127.0.0.1:5193",
        )
        try:
            uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8193, access_log=False)
        finally:
            from backend.app.database import engine
            engine.dispose()
