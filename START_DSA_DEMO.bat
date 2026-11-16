@echo off
cd /d "%~dp0"
echo Starting PerceptGuard Wildlife Studio (DSA mode)...
start http://127.0.0.1:8765
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" scripts\run_semester_demo.py
) else (
    py -3 scripts\run_semester_demo.py
)
pause
