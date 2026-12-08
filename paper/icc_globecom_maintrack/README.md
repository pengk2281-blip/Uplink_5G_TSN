# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the 6.00-page IEEE ICC / GLOBECOM conference manuscript for **`PredVQ-RL`** grounded in the frozen `v9.1` blind confirmation (`r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`, `N = 104` episodes across 10 seeds) and held-out `DEV64` sensitivity / `2x2` VQ attribution (`r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json`), backed by **`365/365` SHA-256 locks** (`351` prior `v4..v9.1-dev` + `12` `CERT19` + `2` `DEV64` fortification locks).

## Files

- [`main.tex`](main.tex): 6.00-page `\documentclass[conference]{IEEEtran}` LaTeX source structured as **1 Core Algorithmic Contribution + 1 Supporting Systems Contribution** + an explicit Evaluation Protocol note (`THESIS_GOALS.md` §1). Presents the application-label-free (contract-only), `0.00%`-override risk-conditioned `PredVQ-RL` scheduler (`255` active learned weights + `1` reserved alignment slot in a `256`-float C99 vector) trained purely on 16 UEs with zero-retrain scaling to 20--32 UEs, `6/6` within-slice Global Holm-Bonferroni confirmation (plus `8/8` post-hoc secondary checks marked non-confirmatory), `100.00%` nominal SLA (`0/3,120` violations), `54%` stress rollout failure reduction over equal-pool `Linear-46` (`23%`/`38%` 3-Stress/Tight failure cuts over unconditioned-risk `Prior-Gen`), same-slice `DEV64` `±20%` 16-constant joint perturbation comparator margins and non-blind `2x2` VQ-scoring/VQ-LA attribution, 5-arm blind component ablations, 10-seed retrained settled-VQ $U_1$-shaping comparisons, 11-regime Python generalization (`54/55` under `>=95%` SLA; `0/55` losses under non-degraded SLA), 7-regime standalone C++17 reconciliation (`-7.98 pp` mechanics / `+5.19 pp` PRNG, `0/240` parity mismatches), and explicit applicability boundaries.
- [`references.bib`](references.bib): 26 verified 3GPP/IEEE standards and peer-reviewed references (including Huang & Neely 2011, Page 1954 CUSUM, 3GPP TS 23.501, Schulman PPO/GAE, Achiam CPO, Stooke PID-Lagrangian, Bi LyDROO, Becker NOMS 2026, and Rashid QMIX).
- [`figures/`](figures/): 3 pure-vector PDF 1.4 figures rendered in IEEE Times-Roman + Adobe `/Symbol` math fonts with zero label/marker collisions by [`../../tools/generate_icc_paper_figures_v9_1_pdf.py`](../../tools/generate_icc_paper_figures_v9_1_pdf.py):
  - `fig1_tdd_tsn_timing_and_arch.pdf`
  - `fig2_timing_contract_and_learning.pdf`
  - `fig3_pareto_and_c99_latency.pdf`
- [`main.pdf`](main.pdf): Compiled 6.00-page PDF verified for exact page count (`6` pages), 100% embedded & subsetted IEEE Times (`TeXGyreTermesX`) + figure fonts (`0` unembedded fonts in `pdffonts`, `0` LaTeX font warnings), balanced columns, zero `Overfull \hbox`, zero figure collisions, and 100% programmatic numerical provenance.

## Rebuilding Figures & Auditing Numerical / Page-Limit Compliance

```powershell
# 1) Regenerate vector PDF figures from locked v9.1 CERT19 + DEV64 + v7.5 JSON summaries
python tools/generate_icc_paper_figures_v9_1_pdf.py

# 2) Compile with Tectonic or pdflatex + bibtex
tectonic -X compile paper/icc_globecom_maintrack/main.tex

# 3) Run 7-gate context-aware provenance, bolding-integrity, Times-font embedding, anti-jargon, citation, and 6-page audit (365/365 SHA-256 locks)
python tools/verify_paper_numbers.py
python tools/verify_paper_numbers_v9_1.py

# 4) Build, deep-scan (incl. decompressed PDF streams), and empty-dir execution-verify the double-blind review archive
python tools/build_anonymous_artifact.py
```
