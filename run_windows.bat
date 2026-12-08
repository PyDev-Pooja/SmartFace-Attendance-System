@echo off
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv || goto :error
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt || goto :error
) else (
    call .venv\Scripts\activate.bat
)
python app.py
pause
exit /b 0
:error
echo Setup failed. Make sure Python 3.9+ is installed and on PATH.
pause
