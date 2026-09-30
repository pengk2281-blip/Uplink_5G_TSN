@echo off
REM ============================================================================
REM  Uplink_5G_TSN - R66 desktop full reproduction launcher
REM  Double-click to run. Stages (see tools/desktop_full_repro.py):
REM    1 calibration full pipeline (~12h)  2 fidelity RL training (slow)
REM    3 dual-track control (1000sf x 3)   4 verify
REM  Logs: logs\full_repro_r66\   Resume: rerun this bat after any failure.
REM ============================================================================
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

echo Using interpreter: %PYTHON%
%PYTHON% -u tools\desktop_full_repro.py
set RC=%ERRORLEVEL%

echo.
echo Exit code: %RC%
echo Logs: %~dp0logs\full_repro_r66\
pause
exit /b %RC%
