@echo off
REM ============================================================================
REM  Uplink_5G_TSN - B4 BeH GB-success-inversion production diagnosis
REM  Part A: mechanism hooks (beta_heavy / poisson_heavy, density bins)
REM  Part B: 4 single-variable variants x 4 combos (1000sf x 3runs, agent,
REM          calibration), RNG-paired; constraint: must not regress 3q targets
REM  Log: logs\b4_run.log ; JSON: logs\b4_beh_diagnosis.json
REM ============================================================================
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

echo Using interpreter: %PYTHON%
%PYTHON% -u tools\b4_beh_gb_diagnosis.py --subframes 1000 --runs 3 --out logs\b4_beh_diagnosis.json > logs\b4_run.log 2>&1
set RC=%ERRORLEVEL%

echo Exit code: %RC% >> logs\b4_run.log
exit /b %RC%
