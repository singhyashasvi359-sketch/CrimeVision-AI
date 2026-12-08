@echo off
cd /d "%~dp0"
if not exist .venv ( python -m venv .venv || goto :fail )
call .venv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip
pip install -r requirements-ml.txt || goto :fail
python scripts\download_models.py || goto :fail
start "" http://127.0.0.1:5000
python app.py
goto :eof
:fail
echo Setup failed. Read the error above. Python 3.10 to 3.12 is recommended.
pause
