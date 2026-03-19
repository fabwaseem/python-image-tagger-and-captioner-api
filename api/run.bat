@echo off
REM Run the Image Classification API server on Windows

REM Load environment variables from .env if it exists
if exist "api\.env" (
    for /f "usebackq tokens=*" %%a in ("api\.env") do set "%%a"
)

REM Run the FastAPI server
cd /d "%~dp0\.."
python -m uvicorn api.main:app  --reload
