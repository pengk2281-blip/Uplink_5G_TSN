# Split Simulation/Plot Workflow

`generate_paper_figures_v2.py` now supports three modes:

```powershell
# Run the main simulation once and save reusable figure inputs.
python generate_paper_figures_v2.py --mode simulate --results-file paper_figures_results.pkl

# Redraw figures from the saved simulation output only.
python generate_paper_figures_v2.py --mode plot --results-file paper_figures_results.pkl --output-dir figures

# Backward-compatible default: simulate, save results, and draw figures.
python generate_paper_figures_v2.py --mode all --results-file paper_figures_results.pkl --output-dir figures
```

Use `--figures` to restrict the run to a subset:

```powershell
# Only rerun the TSN-side data used by Fig. 9/10.
python generate_paper_figures_v2.py --mode simulate --figures 9-10 --results-file fig9_10_results.pkl

# Only redraw Fig. 9 from that saved result package.
python generate_paper_figures_v2.py --mode plot --figures 9 --results-file fig9_10_results.pkl --output-dir figures
```

Saved result packages are written under `results/` by default. The `.pkl` file
contains the plotting inputs for Fig. 5-12, and the companion `.json` file records
the run configuration. Use `--skip-training` when the package should omit Fig.
11/12 training curves.

For quick verification:

```powershell
python generate_paper_figures_v2.py --smoke --skip-training --mode simulate --figures 9-10 --results-file smoke_fig9_10_results.pkl
python generate_paper_figures_v2.py --smoke --skip-training --mode plot --figures 9 --results-file smoke_fig9_10_results.pkl --output-dir figures_smoke_split_plot
```
