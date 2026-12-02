@echo off
cd /d D:\Project\job-applier
call .venv\Scripts\activate.bat
python main.py --links links.txt --min-score 70
echo.
pause


