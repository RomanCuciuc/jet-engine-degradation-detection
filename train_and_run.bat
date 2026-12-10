@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    call setup.bat
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -B launch.py train %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo Launch did not complete. See the message above.
pause
exit /b 1
