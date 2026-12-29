@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "PY=..\runtime\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -B -X utf8 view.py %*
set "rc=%errorlevel%"
if not "%rc%"=="0" (
  echo Please extract the complete simulator package and check README.md
  if not defined SIMULATION_TEST pause
)
exit /b %rc%
