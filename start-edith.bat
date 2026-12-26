@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup-edith.bat first.
  pause
  exit /b 1
)
if not exist models\nex-personal.npz (
  echo Trained NEX model missing. Extract the complete update ZIP.
  pause
  exit /b 1
)
if not exist models\nex-robust.npz (
  echo Noise-adaptive NEX model missing. Extract the complete ZIP.
  pause
  exit /b 1
)
if not exist models\whisper-base\model.bin (
  echo Offline Whisper model is not installed. Run setup-accuracy.bat once.
  pause
  exit /b 1
)
set "EDITH_WAKE_ENGINE=trained"
set "EDITH_ASR_ENGINE=whisper"
echo EDITH is starting with noise-adaptive NEX and offline Whisper. If accuracy setup is missing, run setup-accuracy.bat.
echo Open http://127.0.0.1:8765
.venv\Scripts\python.exe app.py
