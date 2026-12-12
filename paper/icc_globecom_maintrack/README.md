# 6-Page IEEE ICC / GLOBECOM Main-Track Manuscript (`IEEEtran`)

This directory contains the 6.00-page IEEE ICC / GLOBECOM conference manuscript for **`PredVQ-RL`** grounded in:
- Primary pre-registered blind confirmation (`r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`, `N = 104` episodes across 10 seeds, `6/6` Holm-Bonferroni $m = 6$);
- Post-primary zero-edit disjoint-episode blind replication (`r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json`, `N = 104` fresh episodes across 10 seeds, `5/5` Holm-Bonferroni $m = 5$);
- Supplementary adapted centralized constrained-RL baseline **`Lyap-CPPO-PID`** (`r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json`, adapted from Bi et al. 2021 + Stooke et al. 2020 in our unified control plane; `293` active weights, `0.00%` runtime override, equal `VQ-LA`/TSCAI shell and `355.2k` 10-seed budget, read-only across both blind slices with `0/288` 6-arm C++17 snapshot parity, reporting both stress-stronger `FinalIter` and matched-val `BestVal`);
- Read-only blind 10-disjoint-seed (`101..1010`) from-scratch retraining evaluation across BOTH frozen blind sets (`r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json`, anchored on validation-free `IndepRetrain_FinalIter`: `99.94%` SLA, `95.84%` CP LB [`205/208`], `93.11%/91.38%` 3-Stress, `0/96` parity, disclosing the `[900..911]` validation overlap in the shuffled `TRAIN[0..911]` run);
- Read-only blind RL-attribution supplementary controls (`r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/summary_v9_1_blind_supp_controls.json`, covering 1-Batch Non-Causal Reference `90.54%/90.70%` [myopic 2-slot, not physical bound], 2-scalar `PredVQ+1B B&B`, negative-control `PredVQ+2B`, `3-Batch RHC-LP`, and optimizer-matched `CPPO Linear-46`);
- Byte-conserving C++17 HARQ-fix & 20,000-draw two-pool independent-seed bootstrap audit (`r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json`, `0 B` lost, `0` byte imbalance, `0/384` 8-arm snapshot parity, `93.2%` Exog. BLER20, `90.5%` EESM-BLER20, `-2.31 pp` synchronized Python-to-C++17 delta on both blind sets);
- Budget-matched 16-parameter risk-sensitive zero-RL comparator (`PredVQ_1Batch_BnB_Tuned16`, `355.2k` batches/seed × 10 CEM seeds on zero-val-overlap `TRAIN[0..887]`) and five zero-retrain read-only mechanism diagnostics (`r20_6g_tsn/artifacts/v9_2_mechanism_and_zerorl_audit_20261211/summary_v9_2_zerorl_tuned16.json`, `summary_v9_2_mechanism_diag.json`);
- Hou–Borkar–Kumar LDF (`Standard_LDF`, `HARQ_LDF_Strict`, `HARQ_LDF_Tuned`) and 10×-candidate (`2,160` cands/seed, `5.184M` batches/seed = `14.6×` `PredVQ-RL` across 10 seeds on zero-val-overlap `TRAIN[0..887]`) feasibility-first zero-RL B&B (`PredVQ_1Batch_BnB_FF16`) read-only blind study (`r20_6g_tsn/artifacts/v9_3_ldf_and_highbudget_zerorl_20261212/summary_v9_3_ldf_and_highbudget_zerorl.json`); and
- Non-blind `DEV64` diagnostics (`r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json`, `r20_6g_tsn/artifacts/v9_1_dev64_oat_cpp_diag_20261209/summary_v9_1_dev64_oat_cpp_diag.json`, `r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/summary_v9_1_dev64_rl_attrib_joint_sens.json`, `r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json`),
backed by **`409/409` SHA-256 locks** (`405` untouched prior locks + `4` `v9.3` LDF & 10× feasibility-first zero-RL locks).

## Files

- [`main.tex`](main.tex): Self-contained 6.00-page `\documentclass[conference]{IEEEtran}` LaTeX source (zero dangling external-archive promises; primary `96.52%` cluster-joint CP bound, retired-slice summary, and equal-budget `355.2k` 16-param zero-RL anchor included directly in the 6-page PDF) structured as **1 Core Algorithmic Contribution + 1 Supporting Systems Contribution**, with an atomic `\newif\ifdoubleblind` toggle at the top (default `\doubleblindtrue` for zero-PII archive hygiene; set `\doubleblindfalse` and enter EDAS-registered authors before single-blind IEEE ICC/GLOBECOM EDAS upload while remaining exact 6.00 pages). Features a readability-overhauled narrative (`146`-word Abstract, relaxed display/table spacing, streamlined 7-column Table I with transparent `Bal. = 0.5*(Async + 3-Stress)` column and winning weight range $w\in[0.00,0.97]/[0.01,0.97]$), Hou–Borkar–Kumar LDF & HARQ-Aware LDF baselines (`0 Search` survival + $s_u(b)$ risk perturbation), 10×-candidate feasibility-first zero-RL `PredVQ_1Batch_BnB_FF16` comparator (with $w_{\mathrm{vq}}$ compression attribution vs. CPPO-PID per-batch drift cost), synced Fig. 3(a) plotting `10× FF-CEM B&B` and `HARQ-LDF Strict/Tuned`, Section IV-C mechanism diagnostics (including explicit `-1.34 pp` EESM20 trade-off of online $s_u(b)$, 8/9-regime PLC consecutive-miss run lengths, and cumulative egress sequence-counter mitigation for NW-TT drops), and byte-conserving C++17 results (`0 B` lost, `0/384` parity, `-2.31 pp` synchronized delta).
- [`COMPANION_FORENSICS.md`](COMPANION_FORENSICS.md): Companion technical appendix & forensic audit trail retaining retired-slice provenance, cluster-joint vs. Eq. (3) Clopper-Pearson bounds, `[0,911]` retrain overlap forensics, full 20k two-pool bootstrap tables, pre-fix vs. post-fix C++17 HARQ bug forensics (`83,018` triggers / `32.5 MB` -> `0 B`), 16-constant OAT & Wilks-64 sensitivity tables, and complete `v9.3` LDF & 10× FF16 tables.
- [`references.bib`](references.bib): 29 verified 3GPP/IEEE standards (incl. IEEE 802.1Qbv-2015 incorporated into IEEE Std 802.1Q-2022) and full-author peer-reviewed references (incl. Crossref-verified Hou–Borkar–Kumar INFOCOM 2009, Hou–Kumar INFOCOM 2010, and Hou IEEE/ACM ToN 2014; zero `"and others"`).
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

# 3) Run full lock audits (409/409 SHA-256 locks)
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
python tools/audit_v9_3_ldf_highbudget.py

# 4) Run 7-gate context-aware provenance, bolding-integrity, Abstract readability, Times-font embedding, anti-jargon, citation, companion-forensics, and 6-page audit
python tools/verify_paper_numbers.py
python tools/verify_paper_numbers_v9_1.py

# 5) Build, deep-scan (incl. decompressed PDF streams), and empty-dir 25-command execution/native-compile-verify the double-blind review archive
python tools/build_anonymous_artifact.py
```
