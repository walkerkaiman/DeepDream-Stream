@echo off
echo DeepDream Stream - Production Version
echo.

REM Check virtual environment
if not exist "venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Run setup first: python3.11 -m venv venv
    pause
    exit /b 1
)

echo Activating environment...
call venv\Scripts\activate.bat

echo Launching DeepDream Stream with GPU acceleration...
python deepdream_pytorch.py

pause
