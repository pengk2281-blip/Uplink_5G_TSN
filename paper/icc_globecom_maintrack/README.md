# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the 6.00-page IEEE ICC / GLOBECOM conference manuscript for **`PredVQ-RL`** grounded in the frozen `v8` virgin blind confirmation (`r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/summary_v8_cert18.json`, `N = 104` untouched episodes across 10 seeds, `326/326` SHA-256 locks verified: `313` prior `v4..v7.6` + `13` `v8` locks).

## Files

- [`main.tex`](main.tex): 6.00-page `\documentclass[conference]{IEEEtran}` LaTeX source presenting the 100% class-name-free, 246-parameter, `0.00%`-override `PredVQ-RL` scheduler (multi-TB causal HARQ-TAS survival model, Huang-Neely Perturbed Predictive VQ, causal Page's CUSUM risk modulator $s(b)$, unified $U_1$/skip survival credit, scale-invariant 20-D features, and 2,048-byte zero-malloc ISO C99 kernel), honest `5/6` Holm-Bonferroni reporting (`H1` `p = 0.0602`, sign `p = 3.14e-9`), complete multi-timing & continuous-contract co-reporting, 11-regime zero-retrain Python generalization, 7-regime standalone C++17 stack with synchronized-realization variance decomposition (`-17.50 pp` mechanics / `+6.83 pp` PRNG), and explicit applicability boundaries.
- [`references.bib`](references.bib): 26 verified 3GPP/IEEE standards and peer-reviewed references (including Huang & Neely 2011, Page 1954 CUSUM, 3GPP TS 23.501, Schulman PPO/GAE, Achiam CPO, Stooke PID-Lagrangian, Bi LyDROO, Becker NOMS 2026, and Rashid QMIX).
- [`figures/`](figures/): 3 pure-vector PDF 1.4 figures rendered in IEEE Times-Roman + Adobe `/Symbol` math fonts with zero label/marker collisions by [`../../tools/generate_icc_paper_figures_pdf.py`](../../tools/generate_icc_paper_figures_pdf.py):
  - `fig1_tdd_tsn_timing_and_arch.pdf`
  - `fig2_timing_contract_and_learning.pdf`
  - `fig3_pareto_and_c99_latency.pdf`
- [`main.pdf`](main.pdf): Compiled 6.00-page PDF verified for exact page count (`6` pages), balanced columns, zero `Overfull \hbox`, zero figure collisions, and 100% programmatic numerical provenance.

## Rebuilding Figures & Auditing Numerical / Page-Limit Compliance

```powershell
# 1) Regenerate vector PDF figures from locked v8 + v7.5 JSON summaries (Times-Roman + Symbol math fonts)
python tools/generate_icc_paper_figures_pdf.py

# 2) Compile with Tectonic or pdflatex + bibtex
tectonic -X compile paper/icc_globecom_maintrack/main.tex

# 3) Run 5-gate context-aware provenance, anti-jargon, citation, and 6-page audit (326/326 SHA-256 locks)
python tools/verify_paper_numbers.py
```
