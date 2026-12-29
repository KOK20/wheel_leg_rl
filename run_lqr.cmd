@echo off
setlocal
call "%~dp0BalanceJump\launch.cmd" --controller lqr %*
exit /b %errorlevel%
