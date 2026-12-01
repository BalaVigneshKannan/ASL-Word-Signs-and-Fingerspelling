@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run Setup.cmd first.
    pause
    exit /b 1
)
set OMP_NUM_THREADS=2
".venv\Scripts\python.exe" "How2Sign Training\asl_project\scripts\live_demo.py" %*
if errorlevel 1 pause
