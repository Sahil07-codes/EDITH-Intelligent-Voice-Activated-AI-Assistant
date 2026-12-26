@echo off
cd /d "%~dp0"
call setup-accuracy.bat
exit /b %errorlevel%
