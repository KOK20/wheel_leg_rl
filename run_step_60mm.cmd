@echo off
setlocal
call "%~dp0BalanceJump\launch.cmd" --controller lqr --step-mm 60 %*
exit /b %errorlevel%
