@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Existing EDITH setup is required.
  pause
  exit /b 1
)
set "EDITH_WAKE_ENGINE=trained"
set "EDITH_ASR_ENGINE=whisper"
.venv\Scripts\python.exe check_nex.py
pause
