@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -m venv .venv
if errorlevel 1 (
    echo Install 64-bit Python 3.12 for Windows, then run Setup.cmd again.
    pause
    exit /b 1
)
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Setup failed. Check the error above and your internet connection.
    pause
    exit /b 1
)
echo Setup complete. Open Run ASL Reader.cmd.
pause
