# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the 6.00-page IEEE ICC / GLOBECOM conference manuscript for **`PredVQ-RL`** grounded in the frozen `v9.1` untouched blind confirmation (`r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`, `N = 104` untouched episodes across 10 seeds, `363/363` SHA-256 locks verified: `351` prior `v4..v9.1-dev` + `12` `CERT19` locks).

## Files

- [`main.tex`](main.tex): 6.00-page `\documentclass[conference]{IEEEtran}` LaTeX source presenting the 100% class-name-free, 256-parameter, `0.00%`-override risk-conditioned `PredVQ-RL` scheduler trained purely on 16 UEs with zero-retrain scaling to 20--32 UEs (multi-TB causal HARQ-TAS survival model, train-deploy consistent contract-weighted Perturbed Predictive VQ, orthogonal per-UE causal risk observer combining anti-saturation $H_1=0.16$ Page's SPRT, cell-average LA effort, and dual remaining-budget pressure, unified $U_1$/skip survival credit, 21-D features, and 2,160-byte zero-malloc ISO C99 kernel), `6/6` Global Holm-Bonferroni clean sweep (all $p_{\mathrm{Holm}} < 6.00 \times 10^{-4}$), `100.00%` nominal SLA (`0/3,120` violations), pre-registered 5-arm blind component ablations, complete multi-timing & continuous-contract co-reporting, 11-regime zero-retrain Python generalization, 7-regime standalone C++17 stack with synchronized-realization variance decomposition (`-7.98 pp` mechanics / `+5.19 pp` PRNG, `0/240` parity mismatches), and explicit applicability boundaries.
- [`references.bib`](references.bib): 26 verified 3GPP/IEEE standards and peer-reviewed references (including Huang & Neely 2011, Page 1954 CUSUM, 3GPP TS 23.501, Schulman PPO/GAE, Achiam CPO, Stooke PID-Lagrangian, Bi LyDROO, Becker NOMS 2026, and Rashid QMIX).
- [`figures/`](figures/): 3 pure-vector PDF 1.4 figures rendered in IEEE Times-Roman + Adobe `/Symbol` math fonts with zero label/marker collisions by [`../../tools/generate_icc_paper_figures_v9_1_pdf.py`](../../tools/generate_icc_paper_figures_v9_1_pdf.py):
  - `fig1_tdd_tsn_timing_and_arch.pdf`
  - `fig2_timing_contract_and_learning.pdf`
  - `fig3_pareto_and_c99_latency.pdf`
- [`main.pdf`](main.pdf): Compiled 6.00-page PDF verified for exact page count (`6` pages), balanced columns, zero `Overfull \hbox`, zero figure collisions, and 100% programmatic numerical provenance.

## Rebuilding Figures & Auditing Numerical / Page-Limit Compliance

```powershell
# 1) Regenerate vector PDF figures from locked v9.1 CERT19 + DEV64 + v7.5 JSON summaries
python tools/generate_icc_paper_figures_v9_1_pdf.py

# 2) Compile with Tectonic or pdflatex + bibtex
tectonic -X compile paper/icc_globecom_maintrack/main.tex

# 3) Run 5-gate context-aware provenance, anti-jargon, citation, and 6-page audit (363/363 SHA-256 locks)
python tools/verify_paper_numbers_v9_1.py
```
