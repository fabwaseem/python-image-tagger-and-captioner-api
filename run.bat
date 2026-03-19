@echo off
powershell -NoExit -ExecutionPolicy Bypass -Command ".\.venv\Scripts\Activate.ps1; python -m uvicorn api.main:app --reload"