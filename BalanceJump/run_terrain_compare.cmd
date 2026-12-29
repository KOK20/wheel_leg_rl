@echo off
setlocal
call "%~dp0launch.cmd" --terrain mixed %*
exit /b %errorlevel%
