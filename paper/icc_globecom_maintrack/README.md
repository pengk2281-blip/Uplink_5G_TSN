# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the 6.00-page IEEE ICC / GLOBECOM conference manuscript for **`PredVQ-RL`** grounded in:
- Primary pre-registered blind confirmation (`r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`, `N = 104` episodes across 10 seeds, `6/6` Holm-Bonferroni $m = 6$);
- Post-primary zero-edit disjoint-episode blind replication (`r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json`, `N = 104` fresh episodes across 10 seeds, `5/5` Holm-Bonferroni $m = 5$);
- Supplementary adapted centralized constrained-RL baseline **`Lyap-CPPO-PID`** (`r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json`, adapted from Bi et al. 2021 + Stooke et al. 2020 in our unified control plane; `293` active weights, `0.00%` runtime override, equal `VQ-LA`/TSCAI shell and `355.2k` 10-seed budget, read-only across both blind slices with `0/288` 6-arm C++17 snapshot parity, reporting both stress-stronger `FinalIter` and matched-val `BestVal`);
- Read-only blind 10-disjoint-seed (`101..1010`) from-scratch retraining evaluation across BOTH frozen blind sets (`r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json`, `99.94%` SLA, `95.84%` CP LB, `92.98%/91.15%` 3-Stress, `0/96` parity);
- Read-only blind RL-attribution supplementary controls across BOTH frozen blind sets (`r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json`, covering 1-Batch Non-Causal Reference `90.54%/90.70%` [myopic 2-slot, not physical bound], zero-RL `PredVQ+1B B&B` `73.48%/83.01%` & `73.25%/82.05%`, zero-RL `PredVQ+2B (4-slot) B&B` `74.09%/78.53%`, independent `3-Batch RHC-LP` `53.92%/85.26%`, and optimizer-matched `CPPO Linear-46` `74.52%/92.24%` & `74.10%/90.13%`);
- Byte-conserving C++17 HARQ-fix & 20,000-draw two-pool independent-seed bootstrap audit (`r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json`, fixing the pre-fix partial-retx NACK overwrite bug in `indep_nr_tsn_stack_sim_v9_2_harqfix.cpp` to achieve `0 B` lost, `0` byte imbalance across 100% of episodes, `0/384` 8-arm snapshot parity, `93.2%` Exog. BLER20, `90.5%` EESM-BLER20, and `-2.31 pp` synchronized Python-to-C++17 delta on both blind sets); and
- Non-blind `DEV64` diagnostics (`r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json`, `r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json`, `r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json`, `r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json`),
backed by **`400/400` SHA-256 locks** (`397` untouched prior locks + `3` byte-conserving C++17 & two-pool bootstrap locks).

## Files

- [`main.tex`](main.tex): 6.00-page `\documentclass[conference]{IEEEtran}` LaTeX source structured as **1 Core Algorithmic Contribution + 1 Supporting Systems Contribution** + an explicit Evaluation Protocol note, with an atomic `\newif\ifdoubleblind` toggle at the top (default `\doubleblindtrue` for zero-PII archive hygiene; set `\doubleblindfalse` and enter EDAS-registered authors before single-blind IEEE ICC/GLOBECOM EDAS upload to update both `\author{...}` and Section V's code-availability clause simultaneously while remaining exact 6.00 pages). Presents the application-label-free (contract-only), `0.00%`-override risk-conditioned `PredVQ-RL` scheduler (`255` active learned weights + `1` reserved alignment slot in a `256`-float C99 vector, `2,160`-B static context) trained purely on 16 UEs with zero-retrain scaling across all 7 UE-scaled 20--32-UE regimes (`5 Python [20, 24x2, 32x2 UE] + 2 C++17 [32 UE Tight-6, Abund.-8]`), formal **Propositions 1 and 2** (`IEEEproof`, cleanly separating the unconditional 10-seed ratio mean `4.82` from the conditional $\Delta\ell_{u,U_0}\ge 0$ mean `2.42` [`[2.06, 2.88] < 2.97` across all 10 seeds, `99.21%` valid, `99.99%` preemption across `315,020` competing checks] under `softplus` $w_{\mathrm{prb}}, w_{\mathrm{vq}} > 0$), `6/6` primary + `5/5` disjoint-episode mechanism replication (`retaining H1 + 4 core Linear-46/Predecessor checks, omitting H2--H6`), Table I `$^\S$` one-shot blind-lock disclosure, balanced dual-checkpoint comparison against read-only supplementary post-hoc adapted centralized `Lyap-CPPO-PID` (`47%--48%` stress failure reduction and `+7.00--+7.15 pp` Async vs. `FinalIter`, with `100.00%` nominal SLA tie on the primary set and `-0.03 pp` [`1/3,120 vs. 0/3,120`] on replication; `67%--68%` and `+4.02--+4.53 pp` under matched validation selection) and equal-pool CEM-trained `Linear-46` (`70 -> 1/6,240` combined nominal violations, `51%--54%` stress failure cuts), `DEV64` optimizer-matched `Linear-46 (CPPO-PID)` (`+1.65/+1.93 pp` Async/`EESM-Nom`, uniform dual-$p$ on `+4.53/+1.35 pp`) and single-factor cross-batch credit (`-1.24 pp` Async, `-1.98 pp` 3-Stress, `EESM-BLER20` `79.69% vs. 77.97%` non-sig trade-off) ablations, `DEV64` 10-disjoint-seed (`101..1010`), permuted-order from-scratch independent retraining across Python and C++17 (`[-0.57, +0.62] pp` vs. frozen, $p_{\mathrm{boot}}\ge 0.2038$; C++17 `74.69%/75.94%` vs. `76.41%` frozen), `DEV64` 32-arm OAT, Wilks-95% 64-draw (`96.25%` coverage) simultaneous 16-constant random `±20%`, and 4-arm groupwise `±20%` 16-constant sensitivity, `2x2` VQ attribution, 5-arm blind component ablations, 11-regime Python generalization across 6 non-predecessor/non-B&B comparators (`64/66` non-losses at pre-registered `>=95%` SLA with `+1 pp` SLA / `+0.25 pp` Async tolerance; `0/66` losses on the post-dev non-degraded SLA [`>= ref - 0.10 pp`, `+1 pp` SLA / `+0.25 pp` Async tolerance] diagnostic ledger, with `Predecessor` and `1-Batch B&B` trade-offs disclosed separately), 7-regime standalone C++17 reconciliation with pinpointed 2-factor telescopic mechanics isolation (`-22.50 + 14.69 = -7.81 pp` vs. multi-factor `Predecessor` `-32.35 + 18.60 = -13.75 pp`, `+9.85 pp` stack-backoff loss reduction [single-factor `NoLAObs` `+4.33 pp`], `0/288` 6-arm parity mismatches), and explicit applicability boundaries (including single `>2`-UL TDD frame recalibration and MARL scope).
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

# 3) Run full lock audits (400/400 SHA-256 locks)
python tools/audit_v9_1_cert19.py
python tools/audit_v9_1_rep20.py
python tools/audit_v9_1_ext_lyap_cppo.py
python tools/audit_v9_1_dev64_diag.py
python tools/audit_v9_1_dev64_rl_attrib.py
python tools/audit_v9_1_dev64_indep_retrain.py
python tools/audit_v9_1_blind_indep_retrain.py
python tools/audit_v9_1_blind_supp_controls.py
python tools/audit_v9_1_harqfix_stats.py

# 4) Run 7-gate context-aware provenance, bolding-integrity, Times-font embedding, anti-jargon, citation, and 6-page audit
python tools/verify_paper_numbers.py
python tools/verify_paper_numbers_v9_1.py

# 5) Build, deep-scan (incl. decompressed PDF streams), and empty-dir 21-command execution/native-compile-verify the double-blind review archive
python tools/build_anonymous_artifact.py
```
