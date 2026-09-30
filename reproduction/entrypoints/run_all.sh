#!/usr/bin/env bash
# ============================================================================
#  Uplink_5G_TSN - Full Paper Figure Generation (Fig.5-12)
#
#  Usage:
#    ./run_all.sh               calibration track (default, R59 adaptive)
#    ./run_all.sh calibration   same as above
#    ./run_all.sh fidelity      paper-literal unified track (GAP-7 fix):
#                               trains _fidelity models if missing, writes
#                               artifacts/legacy_5g/results/paper_figures_results_fidelity.pkl
#                               and figures_fidelity/ (never overwrites the
#                               calibration-track products)
#
#  Full configuration matching paper reproduction requirements:
#    - 1000 subframes, 10 eval runs, 10 TSN trials
#    - 12 injection counts (5000-60000, step 5000)
#    - 300 training episodes for Fig.11/12 (project_memory hard constraint)
#    - paper_public assumption profile
# ============================================================================

set -euo pipefail
cd "$(dirname "$0")/../.."

TRACK="${1:-calibration}"
case "$TRACK" in
    calibration)
        MODEL_SUFFIX=""
        RESULT_NAME="paper_figures_results.pkl"
        OUT_DIR="reproduction/outputs/figures"
        TRAIN_FLAG=""
        ;;
    fidelity)
        MODEL_SUFFIX="_fidelity"
        RESULT_NAME="paper_figures_results_fidelity.pkl"
        OUT_DIR="reproduction/outputs/figures_fidelity"
        TRAIN_FLAG="--fidelity-rl"
        ;;
    *)
        echo "ERROR: unknown track '$TRACK'. Use: ./run_all.sh [calibration|fidelity]"
        exit 2
        ;;
esac

echo "========================================================================"
echo " Uplink_5G_TSN: Full Paper Figure Generation"
echo " Figures: 5, 6, 7, 8, 9, 10, 11, 12"
echo " Mode: all (simulate + save + plot)"
echo " Config track: $TRACK"
echo " Results file: artifacts/legacy_5g/results/$RESULT_NAME"
echo " Output dir:   $OUT_DIR"
echo "========================================================================"
echo

# Check Python availability
if ! command -v python3 &>/dev/null && ! command -v python &>/dev/null; then
    echo "ERROR: Python not found. Please install Python 3.10+."
    exit 1
fi

PYTHON=python3
command -v python3 &>/dev/null || PYTHON=python

# Check required Python packages
$PYTHON -c "import numpy, matplotlib, torch" 2>/dev/null || {
    echo "ERROR: Missing Python packages. Install with: pip install numpy matplotlib torch"
    exit 1
}

# Record start time
START_EPOCH=$(date +%s)

# Create output directories
mkdir -p "$OUT_DIR" artifacts/legacy_5g/results artifacts/legacy_5g/models

# Check if trained CMA-PPO models exist for THIS track.
# Fig.6/7 production protocol = --fig67-track static (R68e/R102/R116).
# Fig.8 uses the agent track (requires pre-trained models):
#   calibration -> artifacts/legacy_5g/models/cmappo_*.pt            (-m reproduction.entrypoints.train_cmappo_aligned)
#   fidelity    -> artifacts/legacy_5g/models/cmappo_*_fidelity.pt   (add --fidelity-rl)
MODELS_MISSING=0
for model in light_beta light_poisson heavy_beta heavy_poisson; do
    if [ ! -f "artifacts/legacy_5g/models/cmappo_${model}${MODEL_SUFFIX}.pt" ]; then
        echo "  Missing: artifacts/legacy_5g/models/cmappo_${model}${MODEL_SUFFIX}.pt"
        MODELS_MISSING=1
    fi
done
if [ $MODELS_MISSING -eq 1 ]; then
    echo
    echo "========================================================================"
    echo " Trained CMA-PPO models missing for track '$TRACK'. Training first..."
    echo "========================================================================"
    # shellcheck disable=SC2086
    $PYTHON -u -m reproduction.entrypoints.train_cmappo_aligned $TRAIN_FLAG --episodes 300 --subframes 1000 --profile paper_public --seed 42
else
    echo "All trained CMA-PPO models found for track '$TRACK'."
fi
echo

echo "Start time: $(date)"
echo

# Run with full configuration (--config-track: GAP-1 explicit track selection)
$PYTHON -u -m reproduction.entrypoints.generate_paper_figures_v2 \
    --mode all \
    --figures 5-12 \
    --num-subframes 1000 \
    --eval-runs 10 \
    --tsn-trials 10 \
    --injection-counts 5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000 \
    --fig910-assumption-profile fig910_aos_tail \
    --fig67-assumption-profile paper_public \
    --fig67-track static \
    --config-track "$TRACK" \
    --results-file "$RESULT_NAME" \
    --output-dir "$OUT_DIR" \
    --train-episodes 300 \
    --train-eval-runs 10 \
    --seed 42

echo
echo "========================================================================"
echo " All figures generated successfully (track: $TRACK)."
echo " PNG files: $OUT_DIR/fig5_flow_distributions.png ... fig12_convergence_heavy.png"
echo " Raw data:  artifacts/legacy_5g/results/$RESULT_NAME"
echo "========================================================================"
echo

# Run verification (track-aware since GAP-4)
echo "Running result verification..."
echo
$PYTHON -m reproduction.entrypoints.verify_results --results-file "artifacts/legacy_5g/results/$RESULT_NAME" --figures-dir "$OUT_DIR"

echo
END_EPOCH=$(date +%s)
ELAPSED=$((END_EPOCH - START_EPOCH))
ELAPSED_MIN=$((ELAPSED / 60))
ELAPSED_SEC=$((ELAPSED % 60))
echo "End time: $(date)"
echo "Elapsed: ${ELAPSED_MIN}m ${ELAPSED_SEC}s"
echo "Done."
