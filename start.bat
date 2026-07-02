@echo off
REM docextract — launch the invoice app. Double-click this file.
cd /d "%~dp0"
echo Starting docextract on http://127.0.0.1:8800
echo (Make sure Ollama is running and qwen2.5:3b is pulled.)
echo Close this window to stop the app.
echo.
".venv\Scripts\python.exe" -m uvicorn docextract.api:app --host 127.0.0.1 --port 8800
pause
