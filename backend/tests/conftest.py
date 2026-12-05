"""Always run the application lifespan and API tests against private, temporary data."""
import os
import tempfile
import secrets
import pytest
from pathlib import Path

_test_dir = tempfile.TemporaryDirectory(prefix="mindscreen-tests-")
_test_path = Path(_test_dir.name)
os.environ["DATABASE_URL"] = f"sqlite:///{(_test_path / 'tests.db').as_posix()}"
os.environ["MINDSCREEN_DATA_DIR"] = str(_test_path)
os.environ["SECRET_KEY"] = secrets.token_urlsafe(48)


@pytest.fixture(scope="session", autouse=True)
def isolated_database():
    from backend.app.database import engine
    assert Path(engine.url.database).resolve() == (_test_path / "tests.db").resolve()



def pytest_sessionfinish(session, exitstatus):
    from backend.app.database import engine
    engine.dispose()
    _test_dir.cleanup()
