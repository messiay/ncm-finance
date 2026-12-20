@echo off
title Multimodal Market NCM Radar & Paper-Trading System
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Please create the Python 3.11 virtual environment first.
    pause
    exit /b 1
)

if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
    echo Ensuring local Ollama server is running on http://localhost:11434 ...
    start /min "Ollama Server" cmd /c "\"%LOCALAPPDATA%\Programs\Ollama\ollama.exe\" serve"
    timeout /t 2 /nobreak >nul
)

echo Starting FastAPI Backend on http://localhost:8000 ...
start "Market NCM Backend" cmd /k ".venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

echo Starting React Spatial Dashboard on http://localhost:5173 ...
start "Market NCM Frontend" cmd /k "cd /d \"%~dp0frontend\" && npm run dev -- --port 5173"

timeout /t 3 /nobreak >nul
start http://localhost:5173
echo Both servers launched. Close their console windows to stop.
