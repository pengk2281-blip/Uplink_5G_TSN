@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM  Uplink_5G_TSN - Full Paper Figure Generation (Fig.5-12)
REM
REM  Full configuration matching paper reproduction requirements:
REM    - 1000 subframes, 10 eval runs, 10 TSN trials
REM    - 12 injection counts (5000-60000, step 5000)
REM    - 300 training episodes for Fig.11/12 (project_memory hard constraint)
REM    - paper_public assumption profile
REM ============================================================================

echo ========================================================================
echo  Uplink_5G_TSN: Full Paper Figure Generation
echo  Figures: 5, 6, 7, 8, 9, 10, 11, 12
echo  Mode: all (simulate + save + plot)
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
if not exist figures mkdir figures
if not exist results mkdir results
if not exist models mkdir models

REM Check if trained CMA-PPO models exist
REM Fig.6/7/8 use track="agent" by default, which requires pre-trained models.
REM If models are missing, train them first with train_cmappo_aligned.py.
set MODELS_MISSING=0
for %%m in (light_beta light_poisson heavy_beta heavy_poisson) do (
    if not exist "models\cmappo_%%m.pt" (
        echo   Missing: models\cmappo_%%m.pt
        set MODELS_MISSING=1
    )
)
if !MODELS_MISSING! equ 1 (
    echo.
    echo ========================================================================
    echo  Trained CMA-PPO models missing. Training first...
    echo  Required for Fig.6/7/8 agent track ^(default^).
    echo ========================================================================
    python -u train_cmappo_aligned.py --episodes 300 --subframes 1000 --profile paper_public --seed 42
    if errorlevel 1 (
        echo.
        echo ========================================================================
        echo  ERROR: CMA-PPO training failed. Check output above for details.
        echo ========================================================================
        exit /b 1
    )
) else (
    echo All trained CMA-PPO models found.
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
REM   --train-episodes 300   : CMA-PPO/DDQN training for Fig.11/12 (project_memory hard constraint)
REM   --train-eval-runs 10   : evaluation runs during training
REM   --fig67-assumption-profile paper_public : conservative defaults
REM   --seed 42              : reproducibility

python -u generate_paper_figures_v2.py ^
    --mode all ^
    --figures 5-12 ^
    --num-subframes 1000 ^
    --eval-runs 10 ^
    --tsn-trials 10 ^
    --injection-counts 5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000 ^
    --utilization-mode psfp_metered ^
    --gateway-aos-model stratified_frame ^
    --fig910-assumption-profile fig910_public ^
    --fig67-assumption-profile paper_public ^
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
echo  All figures generated successfully.
echo  PNG files: figures\fig5_flow_distributions.png ... fig12_convergence_heavy.png
echo  Raw data:  results\paper_figures_results.pkl
echo ========================================================================
echo.

REM Run verification
echo Running result verification...
echo.
python verify_results.py

echo.
echo End time: %date% %time%
echo Done.
