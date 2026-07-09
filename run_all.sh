#!/usr/bin/env bash
# ============================================================================
#  Uplink_5G_TSN - Full Paper Figure Generation (Fig.5-12)
#
#  Full configuration matching paper reproduction requirements:
#    - 1000 subframes, 10 eval runs, 10 TSN trials
#    - 12 injection counts (5000-60000, step 5000)
#    - 100 training episodes for Fig.11/12
#    - paper_public assumption profile
# ============================================================================

set -euo pipefail

echo "========================================================================"
echo " Uplink_5G_TSN: Full Paper Figure Generation"
echo " Figures: 5, 6, 7, 8, 9, 10, 11, 12"
echo " Mode: all (simulate + save + plot)"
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
mkdir -p figures results models

# Record start time
echo "Start time: $(date)"
echo

# Run with full configuration
$PYTHON -u generate_paper_figures_v2.py \
    --mode all \
    --figures 5-12 \
    --num-subframes 1000 \
    --eval-runs 10 \
    --tsn-trials 10 \
    --injection-counts 5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000 \
    --utilization-mode queue_occupied \
    --gateway-aos-model stratified_frame \
    --fig910-assumption-profile fig910_public \
    --fig67-assumption-profile paper_public \
    --train-episodes 100 \
    --train-eval-runs 10 \
    --seed 42

echo
echo "========================================================================"
echo " All figures generated successfully."
echo " PNG files: figures/fig5_flow_distributions.png ... fig12_convergence_heavy.png"
echo " Raw data:  results/paper_figures_results.pkl"
echo "========================================================================"
echo

# Run verification
echo "Running result verification..."
echo
$PYTHON verify_results.py

echo
END_EPOCH=$(date +%s)
ELAPSED=$((END_EPOCH - START_EPOCH))
ELAPSED_MIN=$((ELAPSED / 60))
ELAPSED_SEC=$((ELAPSED % 60))
echo "End time: $(date)"
echo "Elapsed: ${ELAPSED_MIN}m ${ELAPSED_SEC}s"
echo "Done."
