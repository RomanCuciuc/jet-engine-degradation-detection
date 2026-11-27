@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if not errorlevel 1 (
    py -3.14 setup_project.py
    exit /b
)
where python >nul 2>&1
if errorlevel 1 (
    echo Python 3.14 64-bit is required. Install Python and enable its PATH entry.
    exit /b 1
)
python setup_project.py
exit /b %errorlevel%
