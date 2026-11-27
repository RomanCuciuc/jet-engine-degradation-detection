@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Environment missing. Run setup.bat first.
    exit /b 1
)
".venv\Scripts\python.exe" setup_project.py --run
exit /b %errorlevel%
