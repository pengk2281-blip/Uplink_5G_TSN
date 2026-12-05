# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the complete, camera-ready 6-page IEEE ICC / GLOBECOM conference manuscript grounded exclusively in the frozen `v7.5` virgin blind evaluation (`r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/summary_v7_5_cert17.json`, `310/310` SHA-256 locks verified).

## Files

- [`main.tex`](main.tex): 6-page `\documentclass[conference]{IEEEtran}` LaTeX source (zero internal slice/version/hash jargon, dual bootstrap + exact sign-test statistics, symmetric operating-point trade-offs, and explicit applicability boundaries).
- [`references.bib`](references.bib): 19 verified 3GPP/IEEE standards and peer-reviewed references.
- [`figures/`](figures/): 3 pure-vector PDF 1.4 figures generated programmatically by [`../../tools/generate_icc_paper_figures_pdf.py`](../../tools/generate_icc_paper_figures_pdf.py):
  - `fig1_tdd_tsn_timing_and_arch.pdf`
  - `fig2_tau_sensitivity_and_learning.pdf`
  - `fig3_pareto_and_c99_latency.pdf`
- [`main.pdf`](main.pdf): Compiled 6.00-page PDF verified for exact page count (`6` pages), zero text clipping, and 100% numerical provenance against `summary_v7_5_cert17.json`.

## Rebuilding Figures & Auditing Numerical / Page-Limit Compliance

```powershell
# 1) Regenerate vector PDF figures from locked summary_v7_5_cert17.json (zero third-party Python dependencies)
python tools/generate_icc_paper_figures_pdf.py

# 2) Compile with Tectonic or pdflatex + bibtex
tectonic -X compile paper/icc_globecom_maintrack/main.tex

# 3) Verify 310/310 SHA-256 locks, 36 JSON-matched numbers, 0 forbidden tokens, and exact 6-page PDF length
python tools/verify_paper_numbers.py
```
