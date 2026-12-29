@echo off
setlocal
call "%~dp0launch.cmd" --controller ppo_pd --terrain scree --seed 61807 %*
exit /b %errorlevel%
