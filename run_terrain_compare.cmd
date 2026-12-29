@echo off
setlocal
call "%~dp0BalanceJump\launch.cmd" --terrain mixed %*
exit /b %errorlevel%
