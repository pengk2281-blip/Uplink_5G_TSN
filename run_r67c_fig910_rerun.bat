@echo off
REM ============================================================================
REM  Uplink_5G_TSN - R67c Fig.9/10 full rerun after cap_first decision
REM  Reruns ONLY Fig.9/10 (1000sf x 10 tsn_trials, fig910_public, psfp_metered,
REM  stratified_frame, seed 42) and merges into results\paper_figures_results.pkl
REM  (other figures carried forward). Pre-run pkl backup:
REM  results\backup_pre_r67c_capfirst\paper_figures_results.pkl
REM  Log: logs\r67c_fig910_rerun.log
REM ============================================================================
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

echo Using interpreter: %PYTHON%
%PYTHON% -u generate_paper_figures_v2.py --figures 9-10 --skip-training --config-track calibration --num-subframes 1000 --tsn-trials 10 --seed 42 > logs\r67c_fig910_rerun.log 2>&1
set RC=%ERRORLEVEL%

echo Exit code: %RC% >> logs\r67c_fig910_rerun.log
exit /b %RC%
