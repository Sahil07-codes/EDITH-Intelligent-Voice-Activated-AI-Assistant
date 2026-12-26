@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv
  if errorlevel 1 goto :failed
)
echo Installing EDITH fast wake dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-voice.txt -r requirements-fast-voice.txt
if errorlevel 1 goto :failed
.venv\Scripts\python.exe install_wake.py
if errorlevel 1 goto :failed
echo.
echo Fast wake model ready. Existing speech model, task database and token are unchanged.
echo Run start-edith.bat.
pause
exit /b 0
:failed
echo.
echo Fast wake setup failed. See the error above. No task database changes were made.
echo Use Python 3.11 64-bit if the existing Python has no compatible wheel.
pause
exit /b 1
