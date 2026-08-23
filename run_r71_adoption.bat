@echo off
REM ============================================================================
REM  Uplink_5G_TSN - R71 adoption pipeline (Table III RL hyperparameters)
REM  lr=1e-3 / xi=0.9 / clip=0.1 adopted (commit a864640); P92 gate passed.
REM  Stages (idempotent-ish; logs under logs\r71_*):
REM    1. retrain 4 calibration agents   (train_cmappo_aligned.py)
REM    2. rerun  Fig.8  (calibration, --skip-training, 1000sf x 10 runs)
REM    3. rerun  Fig.11/12 (calibration, in-run training; overwrites .pt as in R68e)
REM    4. retrain 4 fidelity agents      (--fidelity-rl)
REM    5. rerun  Fig.8 + 11/12 (fidelity track -> paper_figures_results_fidelity.pkl)
REM    6. verify: python tools\p93_r71_adoption_verify.py
REM  Backups taken before stage 1 (2026-08-22):
REM    results\backup_pre_r71_rl_hyperparams\ , models\backup_pre_r71_rl_hyperparams\
REM ============================================================================
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHON=python
where python >nul 2>&1
if errorlevel 1 set PYTHON=E:\miniconda\python.exe

if "%1"=="" goto :usage
goto :stage_%1

:stage_1
echo [R71-1] calibration retrain
%PYTHON% -u train_cmappo_aligned.py --episodes 300 --subframes 1000 --seed 42 > logs\r71_calibration_retrain.log 2>&1
exit /b %ERRORLEVEL%

:stage_2
echo [R71-2] Fig.8 rerun (calibration, retrained agents)
%PYTHON% -u generate_paper_figures_v2.py --figures 8 --skip-training --config-track calibration --num-subframes 1000 --eval-runs 10 --seed 42 > logs\r71_fig8_rerun.log 2>&1
exit /b %ERRORLEVEL%

:stage_3
echo [R71-3] Fig.11/12 rerun (calibration, in-run training)
%PYTHON% -u generate_paper_figures_v2.py --figures 11,12 --config-track calibration --num-subframes 1000 --seed 42 > logs\r71_fig1112_rerun.log 2>&1
exit /b %ERRORLEVEL%

:stage_4
echo [R71-4] fidelity retrain
%PYTHON% -u train_cmappo_aligned.py --fidelity-rl --episodes 300 --subframes 1000 --seed 42 > logs\r71_fidelity_retrain.log 2>&1
exit /b %ERRORLEVEL%

:stage_5
echo [R71-5] fidelity Fig.8+11/12 rerun
REM no --skip-training: Fig.8 loads stage-4 _fidelity models first, then
REM Fig.11/12 trains in-run (overwrites _fidelity.pt, same ordering as R68e)
%PYTHON% -u generate_paper_figures_v2.py --figures 8,11,12 --config-track fidelity --fig67-track static --num-subframes 1000 --eval-runs 10 --seed 42 --results-file paper_figures_results_fidelity.pkl > logs\r71_fidelity_rerun.log 2>&1
exit /b %ERRORLEVEL%

:stage_6
echo [R71-6] verify
%PYTHON% -u tools\p93_r71_adoption_verify.py
exit /b %ERRORLEVEL%

:usage
echo Usage: run_r71_adoption.bat ^<stage 1-6^>
exit /b 1
