@echo off
echo Starting Depression Detection API...

REM Activate virtual environment if it exists
if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
)

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Start the API server
echo Starting server on http://localhost:8000
python main.py

pause
