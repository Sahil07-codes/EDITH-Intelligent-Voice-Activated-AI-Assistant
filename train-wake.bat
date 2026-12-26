@echo off
cd /d "%~dp0"
echo Your trained NEX model is bundled in models\nex-personal.npz.
echo No further enrollment is needed. Checking the live microphone instead.
call check-nex.bat
