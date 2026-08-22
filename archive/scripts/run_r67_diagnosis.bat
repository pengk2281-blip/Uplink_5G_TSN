@echo off
REM ============================================================================
REM  Uplink_5G_TSN - R67 E2E transmittance diagnosis launcher
REM  tools/r67_e2e_transmission_diagnosis.py (1000sf x 1run, 3 combos)
REM  Diagnostic only; does NOT modify production config.
REM  Output: logs\r67_e2e_diagnosis.json
REM ============================================================================
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

echo Using interpreter: %PYTHON%
%PYTHON% -u tools\r67_e2e_transmission_diagnosis.py --subframes 1000
set RC=%ERRORLEVEL%

echo.
echo Exit code: %RC%
echo Output: %~dp0logs\r67_e2e_diagnosis.json
pause
exit /b %RC%
