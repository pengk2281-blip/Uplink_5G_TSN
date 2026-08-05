@echo off
REM ============================================================================
REM  Uplink_5G_TSN - R67 Fig.8 full rerun after gateway capacity fix
REM  Reruns ONLY Fig.8 (1000sf x 10runs, agent, calibration) and merges into
REM  results\paper_figures_results.pkl (other figures carried forward).
REM  Log: logs\r67_fig8_rerun.log
REM ============================================================================
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

echo Using interpreter: %PYTHON%
%PYTHON% -u generate_paper_figures_v2.py --figures 8 --config-track calibration --num-subframes 1000 --eval-runs 10 > logs\r67_fig8_rerun.log 2>&1
set RC=%ERRORLEVEL%

echo Exit code: %RC% >> logs\r67_fig8_rerun.log
exit /b %RC%
