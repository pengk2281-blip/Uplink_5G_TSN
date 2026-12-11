# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the 6.00-page IEEE ICC / GLOBECOM conference manuscript for **`PredVQ-RL`** grounded in:
- Primary pre-registered blind confirmation (`r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`, `N = 104` episodes across 10 seeds, `6/6` Holm-Bonferroni $m = 6$);
- Post-primary zero-edit disjoint-episode blind replication (`r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json`, `N = 104` fresh episodes across 10 seeds, `5/5` Holm-Bonferroni $m = 5$);
- Supplementary adapted centralized constrained-RL baseline **`Lyap-CPPO-PID`** (`r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json`, adapted from Bi et al. 2021 + Stooke et al. 2020 in our unified control plane; `293` active weights, `0.00%` runtime override, equal `VQ-LA`/TSCAI shell and `355.2k` 10-seed budget, read-only across both blind slices with `0/288` 6-arm C++17 snapshot parity, reporting both stress-stronger `FinalIter` and matched-val `BestVal`);
- Read-only blind 10-disjoint-seed (`101..1010`) from-scratch retraining evaluation across BOTH frozen blind sets (`r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json`, anchored on validation-free `IndepRetrain_FinalIter`: `99.94%` SLA, `95.84%` CP LB [`205/208`], `93.11%/91.38%` 3-Stress, `0/96` parity, disclosing the `[900..911]` validation overlap in the shuffled `TRAIN[0..911]` run);
- Read-only blind RL-attribution supplementary controls (`r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json`, covering 1-Batch Non-Causal Reference `90.54%/90.70%` [myopic 2-slot, not physical bound], 2-scalar `PredVQ+1B B&B`, negative-control `PredVQ+2B`, `3-Batch RHC-LP`, and optimizer-matched `CPPO Linear-46`);
- Byte-conserving C++17 HARQ-fix & 20,000-draw two-pool independent-seed bootstrap audit (`r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json`, `0 B` lost, `0` byte imbalance, `0/384` 8-arm snapshot parity, `93.2%` Exog. BLER20, `90.5%` EESM-BLER20, `-2.31 pp` synchronized Python-to-C++17 delta on both blind sets);
- Budget-matched 16-parameter risk-sensitive zero-RL comparator (`PredVQ_1Batch_BnB_Tuned16`, `355.2k` batches/seed × 10 CEM seeds on zero-val-overlap `TRAIN[0..887]`) and five zero-retrain read-only mechanism diagnostics (`r20_6g_tsn/artifacts/v9_2_mechanism_and_zerorl_audit_20261211/summary_v9_2_zerorl_tuned16.json`, `summary_v9_2_mechanism_diag.json`, covering Prop. 1 `[14.60, 14.92] ms` window count `0 / 10.56M`, NW-TT delay/jitter/drop stress curves, online $s_u(b)$ & pre-actor shell attribution, `11.49M`-grant $P_{\mathrm{surv}}$ 10-bin ECE calibration, and worst-UE / consecutive-miss run lengths); and
- Non-blind `DEV64` diagnostics (`r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json`, `r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json`, `r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json`, `r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json`),
backed by **`405/405` SHA-256 locks** (`400` untouched prior locks + `5` `v9.2` budget-matched zero-RL & mechanism-diagnostic locks).

## Files

- [`main.tex`](main.tex): 6.00-page `\documentclass[conference]{IEEEtran}` LaTeX source structured as **1 Core Algorithmic Contribution + 1 Supporting Systems Contribution** + an explicit Evaluation Protocol note, with an atomic `\newif\ifdoubleblind` toggle at the top (default `\doubleblindtrue` for zero-PII archive hygiene; set `\doubleblindfalse` and enter EDAS-registered authors before single-blind IEEE ICC/GLOBECOM EDAS upload to update both `\author{...}` and Section V's code-availability clause simultaneously while remaining exact 6.00 pages). Features a streamlined `143`-word Abstract (`<= 165`-word readability gate), compact Table I/II footnotes, a `Tuned16` equal-budget 16-parameter zero-RL Table I comparator (`+15.93/+15.67 pp` 3-Stress gap vs. `IndepRetrain_FinalIter`, $p_{\mathrm{2p}}=0.0001$), dedicated Section IV-C mechanism diagnostics (NW-TT delay/jitter/drop curves, online $s_u(b)$ & shell layer attribution, `11.49M`-grant $P_{\mathrm{surv}}$ ECE `0.0077 / 0.0609`, PLC `0.0%` `>=3` consecutive misses, and `0 / 10.56M` Prop. 1 window checks), byte-conserving `v9_2_harqfix` C++17 results (`0 B` lost, `0/384` parity, `93.2%` Exog. BLER20, `90.5%` EESM-BLER20, `-2.31 pp` synchronized cross-stack gap), and explicit methodological disclosures (within-set Holm scope, exploratory/unadjusted supplementary multiplicity, cluster-joint vs. Eq. (3) feasibility event, fixed-profile contract proxy, and applicability boundaries).
- [`references.bib`](references.bib): 26 verified 3GPP/IEEE standards (incl. IEEE 802.1Qbv-2015 incorporated into IEEE Std 802.1Q-2022) and full-author peer-reviewed references (zero `"and others"`, verified DOIs/arXiv IDs).
- [`figures/`](figures/): 3 pure-vector PDF 1.4 figures rendered in IEEE Times-Roman + Adobe `/Symbol` math fonts (`>=5.5 pt` rendered text, zero label/marker/polyline/leader collisions, with Type-1C fonts embedded & subsetted via Ghostscript when `gs` is on `PATH`) by [`../../tools/generate_icc_paper_figures_v9_1_pdf.py`](../../tools/generate_icc_paper_figures_v9_1_pdf.py):
  - `fig1_tdd_tsn_timing_and_arch.pdf`
  - `fig2_timing_contract_and_learning.pdf`
  - `fig3_pareto_and_c99_latency.pdf`
- [`main.pdf`](main.pdf): Compiled 6.00-page PDF verified for exact page count (`6` pages), 100% embedded & subsetted IEEE Times (`TeXGyreTermesX`) + figure fonts (`0` unembedded fonts in `pdffonts`, `0` LaTeX font warnings), balanced columns, zero `Overfull \hbox`, zero figure collisions, and 100% programmatic numerical provenance.

## Rebuilding Figures & Auditing Numerical / Page-Limit Compliance

```powershell
# 1) Regenerate vector PDF figures from locked v9.1 CERT19 + DEV64 + Lyap-CPPO-PID + v7.5 JSON summaries
python tools/generate_icc_paper_figures_v9_1_pdf.py

# 2) Compile with Tectonic (or pdflatex + bibtex) and post-process via Ghostscript PDF 1.4 /prepress (100% embedded & subsetted fonts)
tectonic -X compile paper/icc_globecom_maintrack/main.tex
gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=pdfwrite -dCompatibilityLevel=1.4 -dPDFSETTINGS=/prepress -dColorConversionStrategy=/LeaveColorUnchanged -dAutoRotatePages=/None -dEmbedAllFonts=true -dSubsetFonts=true -sOutputFile=paper/icc_globecom_maintrack/main.emb.pdf paper/icc_globecom_maintrack/main.pdf
Move-Item -Force paper/icc_globecom_maintrack/main.emb.pdf paper/icc_globecom_maintrack/main.pdf

# 3) Run full lock audits (405/405 SHA-256 locks)
python tools/audit_v9_1_cert19.py
python tools/audit_v9_1_rep20.py
python tools/audit_v9_1_ext_lyap_cppo.py
python tools/audit_v9_1_dev64_diag.py
python tools/audit_v9_1_dev64_rl_attrib.py
python tools/audit_v9_1_dev64_indep_retrain.py
python tools/audit_v9_1_blind_indep_retrain.py
python tools/audit_v9_1_blind_supp_controls.py
python tools/audit_v9_1_harqfix_stats.py
python tools/audit_v9_2_mechanism_zerorl.py

# 4) Run 7-gate context-aware provenance, bolding-integrity, Abstract readability, Times-font embedding, anti-jargon, citation, and 6-page audit
python tools/verify_paper_numbers.py
python tools/verify_paper_numbers_v9_1.py

# 5) Build, deep-scan (incl. decompressed PDF streams), and empty-dir 23-command execution/native-compile-verify the double-blind review archive
python tools/build_anonymous_artifact.py
```
