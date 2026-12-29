@echo off
setlocal
cd /d "%~dp0"
"runtime\python.exe" -B -X utf8 "RandomPatrol30\repeat_experiment.py"
set "rc=%errorlevel%"
if not defined SIMULATION_TEST pause
exit /b %rc%
