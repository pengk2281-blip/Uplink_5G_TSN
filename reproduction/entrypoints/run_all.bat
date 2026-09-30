@echo off
cd /d "%~dp0..\.."
setlocal enabledelayedexpansion

REM ============================================================================
REM  Uplink_5G_TSN - Full Paper Figure Generation (Fig.5-12)
REM
REM  Usage:
REM    run_all.bat               calibration track (default, R59 adaptive)
REM    run_all.bat calibration   same as above
REM    run_all.bat fidelity      paper-literal unified track (GAP-7 fix):
REM                              trains _fidelity models if missing, writes
REM                              artifacts\legacy_5g\results\paper_figures_results_fidelity.pkl
REM                              and figures_fidelity\ (never overwrites the
REM                              calibration-track products)
REM
REM  Full configuration matching paper reproduction requirements:
REM    - 1000 subframes, 10 eval runs, 10 TSN trials
REM    - 12 injection counts (5000-60000, step 5000)
REM    - 300 training episodes for Fig.11/12 (project_memory hard constraint)
REM    - paper_public assumption profile
REM ============================================================================

set TRACK=%~1
if "%TRACK%"=="" set TRACK=calibration
if /I not "%TRACK%"=="calibration" if /I not "%TRACK%"=="fidelity" (
    echo ERROR: unknown track "%TRACK%". Use: run_all.bat [calibration^|fidelity]
    exit /b 2
)

if /I "%TRACK%"=="fidelity" (
    set MODELSUFFIX=_fidelity
    set RESULTNAME=paper_figures_results_fidelity.pkl
    set OUTDIR=reproduction/outputs/figures_fidelity
    set TRAINFLAG=--fidelity-rl
) else (
    set MODELSUFFIX=
    set RESULTNAME=paper_figures_results.pkl
    set OUTDIR=reproduction/outputs/figures
    set TRAINFLAG=
)

echo ========================================================================
echo  Uplink_5G_TSN: Full Paper Figure Generation
echo  Figures: 5, 6, 7, 8, 9, 10, 11, 12
echo  Mode: all (simulate + save + plot)
echo  Config track: %TRACK%
echo  Results file: artifacts\legacy_5g\results\%RESULTNAME%
echo  Output dir:   %OUTDIR%
echo ========================================================================
echo.

REM Check Python availability
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+ and add to PATH.
    exit /b 1
)

REM Check required Python packages
python -c "import numpy, matplotlib, torch" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Missing Python packages. Install with: pip install numpy matplotlib torch
    exit /b 1
)

REM Create output directories
if not exist "%OUTDIR%" mkdir "%OUTDIR%"
if not exist "artifacts\legacy_5g\results" mkdir "artifacts\legacy_5g\results"
if not exist "artifacts\legacy_5g\models" mkdir "artifacts\legacy_5g\models"

REM Check if trained CMA-PPO models exist for THIS track. Fidelity also
REM requires sidecar metadata proving the full 300-episode training contract.
REM Fig.6/7 production protocol = --fig67-track static (R68e/R102/R116).
REM Fig.8 uses the agent track (requires pre-trained models):
REM   calibration -> artifacts\legacy_5g\models\cmappo_*.pt            (-m reproduction.entrypoints.train_cmappo_aligned)
REM   fidelity    -> artifacts\legacy_5g\models\cmappo_*_fidelity.pt   (add --fidelity-rl)
set MODELS_MISSING=0
for %%m in (light_beta light_poisson heavy_beta heavy_poisson) do (
    if not exist "artifacts\legacy_5g\models\cmappo_%%m!MODELSUFFIX!.pt" (
        echo   Missing: artifacts\legacy_5g\models\cmappo_%%m!MODELSUFFIX!.pt
        set MODELS_MISSING=1
    )
)
if /I "%TRACK%"=="fidelity" if !MODELS_MISSING! equ 0 (
    python -c "import json,pathlib,sys; names=['light_beta','light_poisson','heavy_beta','heavy_poisson']; bad=[]; [bad.append(str(p)) for n in names for p in [pathlib.Path('artifacts/legacy_5g/models')/('cmappo_'+n+'_fidelity.pt.metadata.json')] if (not p.exists()) or (not json.loads(p.read_text(encoding='utf-8')).get('config_track') == 'fidelity') or (not json.loads(p.read_text(encoding='utf-8')).get('training_episodes') == 300)]; print('Invalid fidelity metadata:', ', '.join(bad) if bad else 'none'); sys.exit(1 if bad else 0)"
    if errorlevel 1 set MODELS_MISSING=1
)
if !MODELS_MISSING! equ 1 (
    echo.
    echo ========================================================================
    echo  Trained CMA-PPO models missing for track '%TRACK%'. Training first...
    echo ========================================================================
    python -u -m reproduction.entrypoints.train_cmappo_aligned !TRAINFLAG! --episodes 300 --subframes 1000 --profile paper_public --seed 42
    if errorlevel 1 (
        echo.
        echo ========================================================================
        echo  ERROR: CMA-PPO training failed. Check output above for details.
        echo ========================================================================
        exit /b 1
    )
) else (
    echo All trained CMA-PPO models found for track '%TRACK%'.
)
echo.

REM Record start time
echo Start time: %date% %time%
echo.

REM Run with full configuration
REM   --mode all             : simulate, save pickle, and plot PNG
REM   --figures 5-12         : all 8 paper figures
REM   --num-subframes 1000   : paper-specified simulation length
REM   --eval-runs 10         : Monte Carlo runs for Fig.6/7
REM   --tsn-trials 10        : TSN trials per injection count
REM   --injection-counts     : 12 values from 5000 to 60000
REM   --train-episodes 300   : CMA-PPO/DDQN training for Fig.11/12
REM   --train-eval-runs 10   : evaluation runs during training
REM   --fig67-assumption-profile paper_public : conservative defaults
REM   --config-track         : GAP-1 flag, explicit track selection
REM   --seed 42              : reproducibility

python -u -m reproduction.entrypoints.generate_paper_figures_v2 ^
    --mode all ^
    --figures 5-12 ^
    --num-subframes 1000 ^
    --eval-runs 10 ^
    --tsn-trials 10 ^
    --injection-counts 5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000 ^
    --fig910-assumption-profile fig910_aos_tail ^
    --fig67-assumption-profile paper_public ^
    --fig67-track static ^
    --config-track %TRACK% ^
    --results-file %RESULTNAME% ^
    --output-dir %OUTDIR% ^
    --train-episodes 300 ^
    --train-eval-runs 10 ^
    --seed 42

if errorlevel 1 (
    echo.
    echo ========================================================================
    echo  ERROR: Figure generation failed. Check output above for details.
    echo ========================================================================
    exit /b 1
)

echo.
echo ========================================================================
echo  All figures generated successfully (track: %TRACK%).
echo  PNG files: %OUTDIR%\fig5_flow_distributions.png ... fig12_convergence_heavy.png
echo  Raw data:  artifacts\legacy_5g\results\%RESULTNAME%
echo ========================================================================
echo.

REM Run verification (track-aware since GAP-4)
echo Running result verification...
echo.
python -m reproduction.entrypoints.verify_results --results-file artifacts\legacy_5g\results\%RESULTNAME% --figures-dir %OUTDIR%

echo.
echo End time: %date% %time%
echo Done.
