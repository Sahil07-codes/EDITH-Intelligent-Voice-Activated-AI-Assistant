@echo off
setlocal
cd /d "%~dp0"
set "EDITH_WAKE_ENGINE=trained"
set "EDITH_ASR_ENGINE=vosk"
echo EDITH compatibility mode: Vosk, not the new accuracy engine.
.venv\Scripts\python.exe app.py
