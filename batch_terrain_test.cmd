@echo off
setlocal
cd /d "%~dp0BalanceJump"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "PY=..\runtime\python.exe"
if not exist "%PY%" set "PY=..\..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -B -X utf8 terrain_test.py --count 20 --speed 1.0 0.6 --jobs 6 %*
set "rc=%errorlevel%"
if not defined SIMULATION_TEST pause
exit /b %rc%
