@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -m pip install -U pip
pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --clean --windowed --name TermAI termai.py
echo.
echo Built: dist\TermAI\TermAI.exe
pause
