@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv
  if errorlevel 1 goto failed
)
echo Installing offline accuracy engine. Existing task database and Vosk models are preserved.
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-voice.txt "numpy>=1.26,<3" -r requirements-accuracy.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe download_whisper.py
if errorlevel 1 goto failed
echo Accuracy setup complete. Run start-edith.bat.
pause
exit /b 0
:failed
echo Setup failed. Share the full error above. No task files were deleted.
echo Python 3.11 64-bit is recommended if native package installation fails.
pause
exit /b 1
