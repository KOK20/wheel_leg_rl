@echo off
setlocal
call "%~dp0BalanceJump\launch.cmd" --controller ppo_pd --terrain scree --seed 61807 %*
exit /b %errorlevel%
