# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the 6-page IEEE ICC / GLOBECOM conference manuscript grounded in the frozen `v7.5` virgin blind confirmation (`r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/summary_v7_5_cert17.json`) and the `v7.6` development/diagnostic fortification suite (`r20_6g_tsn/artifacts/v7_6_reviewer_fortification_20261206/summary_v7_6_fortification.json`, `313/313` SHA-256 locks verified, `0` new `CERT` slices opened).

## Files

- [`main.tex`](main.tex): 6-page `\documentclass[conference]{IEEEtran}` LaTeX source featuring complete CMDP/PPO/PID-Lagrangian equations, explicit `3-Stress` and Backstop definitions, cluster-valid Clopper-Pearson bounds, cross-timing (`kappa_U1 = 2` vs `3`) and intra-class deadline credit validation, prior blind-slice disclosure, and explicit applicability boundaries.
- [`references.bib`](references.bib): 23 verified 3GPP/IEEE standards and peer-reviewed references (including Schulman PPO/GAE, Achiam CPO, Stooke PID-Lagrangian, and Bi LyDROO).
- [`figures/`](figures/): 3 pure-vector PDF 1.4 figures rendered in IEEE Times-Roman + Adobe `/Symbol` math fonts by [`../../tools/generate_icc_paper_figures_pdf.py`](../../tools/generate_icc_paper_figures_pdf.py):
  - `fig1_tdd_tsn_timing_and_arch.pdf`
  - `fig2_tau_sensitivity_and_learning.pdf`
  - `fig3_pareto_and_c99_latency.pdf`
- [`main.pdf`](main.pdf): Compiled 6.00-page PDF verified for exact page count (`6` pages), balanced columns, zero `Overfull \hbox`, zero figure label collisions, and exhaustive context-aware numerical provenance.

## Rebuilding Figures & Auditing Numerical / Page-Limit Compliance

```powershell
# 1) Regenerate vector PDF figures from locked v7.5 + v7.6 JSON summaries (Times-Roman + Symbol math fonts)
python tools/generate_icc_paper_figures_pdf.py

# 2) Compile with Tectonic or pdflatex + bibtex
tectonic -X compile paper/icc_globecom_maintrack/main.tex

# 3) Run 5-gate context-aware provenance, anti-jargon, citation, and 6-page audit (313/313 SHA-256 locks)
python tools/verify_paper_numbers.py
```
