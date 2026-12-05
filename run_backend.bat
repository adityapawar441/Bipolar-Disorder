@echo off
setlocal
cd /d "%~dp0"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    "%VIRTUAL_ENV%\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
    exit /b
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
    exit /b
)
where uv >nul 2>nul
if not errorlevel 1 (
    uv run --python 3.13 --no-project --with-requirements backend/requirements.txt python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
    exit /b
)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
