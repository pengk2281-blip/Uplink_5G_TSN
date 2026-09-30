@echo off
REM ============================================================================
REM  Uplink_5G_TSN - R76b: retrain both tracks' agents under the R76 physics
REM  (fc=2.5GHz NR n41). Mirrors run_r71_adoption.bat stages 1-6.
REM  Backups: results|models/backup_pre_r76b_retrain/ (post-R76 pkls, R71-era agents)
REM ============================================================================
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

if "%1"=="" goto :usage
goto :stage_%1

:stage_1
echo [R76b-1] calibration retrain under fc=2.5GHz
%PYTHON% -u train_cmappo_aligned.py --episodes 300 --subframes 1000 --seed 42 > logs\r76b_calibration_retrain.log 2>&1
exit /b %ERRORLEVEL%

:stage_2
echo [R76b-2] Fig.8 rerun (calibration, retrained agents)
%PYTHON% -u generate_paper_figures_v2.py --figures 8 --skip-training --config-track calibration --num-subframes 1000 --eval-runs 10 --seed 42 > logs\r76b_fig8_rerun.log 2>&1
exit /b %ERRORLEVEL%

:stage_3
echo [R76b-3] Fig.11/12 rerun (calibration, in-run training)
%PYTHON% -u generate_paper_figures_v2.py --figures 11,12 --config-track calibration --num-subframes 1000 --seed 42 > logs\r76b_fig1112_rerun.log 2>&1
exit /b %ERRORLEVEL%

:stage_4
echo [R76b-4] fidelity retrain
%PYTHON% -u train_cmappo_aligned.py --fidelity-rl --episodes 300 --subframes 1000 --seed 42 > logs\r76b_fidelity_retrain.log 2>&1
exit /b %ERRORLEVEL%

:stage_5
echo [R76b-5] fidelity Fig.8+11/12 rerun
%PYTHON% -u generate_paper_figures_v2.py --figures 8,11,12 --config-track fidelity --fig67-track static --num-subframes 1000 --eval-runs 10 --seed 42 --results-file paper_figures_results_fidelity.pkl > logs\r76b_fidelity_rerun.log 2>&1
exit /b %ERRORLEVEL%

:usage
echo Usage: run_r76b_retrain.bat ^<stage 1-5^>  (stage 6 = ad-hoc verify)
exit /b 1
