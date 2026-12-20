@echo off
title Market NCM Hybrid Sync & Launch
cd /d "%~dp0"

echo [1/3] Syncing latest 24/7 cloud trades, T+1 settlements & RSI learner from GitHub...
git pull --rebase --autostash origin main
if errorlevel 1 (
    echo [WARN] Git pull had an issue or you are offline. Continuing with local state...
)

echo [2/3] Launching local Ollama + FastAPI + React Dashboard...
call "%~dp0start.bat"
