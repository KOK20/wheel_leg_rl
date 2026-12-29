@echo off
setlocal
call "%~dp0BalanceJump\launch.cmd" --controller ppo_pd --terrain basin --seed 331579167 %*
exit /b %errorlevel%
