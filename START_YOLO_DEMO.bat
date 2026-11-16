@echo off
cd /d "%~dp0"
echo ========================================================
echo Starting PerceptGuard - Agentic Security Game Demo
echo Opening browser at http://127.0.0.1:8765
echo ========================================================
start http://127.0.0.1:8765
if exist "venv-gpu\Scripts\python.exe" (
    "venv-gpu\Scripts\python.exe" scripts\run_semester_demo.py --live
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" scripts\run_semester_demo.py --live
) else (
    py -3 scripts\run_semester_demo.py --live
)
pause
