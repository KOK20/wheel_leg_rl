@echo off
setlocal
call "%~dp0BalanceJump\launch.cmd" --controller ppo_pd %*
exit /b %errorlevel%
