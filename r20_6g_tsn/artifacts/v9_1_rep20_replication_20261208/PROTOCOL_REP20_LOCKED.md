# Pre-Registered Fresh Independent One-Shot Replication Protocol (`v9.1` — `REP20 = cert[4000..4103]`, `N = 104`)

- **UTC Timestamp Locked**: `2026-12-08T12:53:45Z`
- **Target Fresh Independent Slice**: `REP20 = cert[4000..4103]` (`split='cert'`, `N = 104` completely virgin orthogonal episodes; `SeedSplitConfig(cert_episodes=(2000, 4104))`; ZERO overlap with `train[0..999]`, `dev[1000..1999]`, retired `cert[2000..2999]`, or `CERT19 = cert[3000..3103]`).
- **Zero-Modification & Zero-Retraining Guarantee**:
  - Reuses the exact frozen `PredVQ-RL v9.1` 10-seed weights (`v9_1_stage2_10seeds.json`), frozen `Prior-Gen v8` 10-seed weights (`v8_stage2_multiscale_pareto_10seeds.json`), frozen `LinearIdxV91_46p` & `NoVQ_v9_1_lam6.0` checkpoints, frozen ISO C99 kernel (`predvq_native_kernel_v9.c`), and frozen C++17 stack (`indep_nr_tsn_stack_sim_v9_1.cpp`) with **0 code/weight/hyperparameter modifications**.
  - Explicitly authorized by project owner (Option B) solely to provide an independent, zero-adaptation fresh-slice confirmatory replication controlling true fresh-slice FWER <= 0.05 without iterative selection.
  - **Binding Honest-Reporting Rule**: Once executed, ALL primary (`R1..R5`) and secondary (`S1..S8`, C++17) outcomes MUST be reported transparently and permanently locked regardless of direction or significance.
- **One-Shot Execution Guarantee**: Guarded by empty-receipt lock (`EXECUTION_RECEIPT_REP20.json`); ZERO re-runs or parameter changes allowed on `cert[4000..4103]`.
- **Prior Locks Verified Untouched**: `{"frozen": 96, "v52": 17, "v53_dev": 22, "v53_cert15": 18, "v6_dev": 18, "total": 326, "v61_dev": 18, "v7_dev": 19, "v7_cert16": 19, "v71_maintrack": 14, "v72_maintrack": 19, "v7_3": 19, "v7_3_1": 12, "v7_4": 10, "v7_5": 9, "v7_6": 3, "v8_cert18": 13, "v9_dev104": 12, "v9_1_dev104": 13, "total_all_prior": 365, "v9_1_cert19": 12, "v9_1_fort_dev64": 2}`
- **Frozen Architecture (`V91_FROZEN_ARCH`)**: `{"train_risk_grid": [0.0, 0.0, 0.0, 0.0, 0.75, 1.5], "cost_risk_gain": 1.15, "enable_multiscale_24ue": false, "enable_bw30_24ue": false, "use_contract_weight": true, "split_backlog_pert_weight": true, "train_drift_use_om_p": false, "contract_weight_exp": 0.5, "pert_coef": 1.4, "eta_pred": 0.15, "cusum_h": 3.35, "cusum_max": 5.15, "cusum_slope": 2.1, "avg_la_thresh_db": 1.6, "avg_la_gain": 1.65, "vt_la_thresh_db": 1.55, "vt_la_gain": 3.2, "include_drift_in_cell_risk": false, "debt_risk_coef": 0.65, "debt_risk_deadband": 1.45, "budget_r_safe": 2.6, "budget_lin_gain": 2.25, "budget_frac_start": 0.58, "budget_frac_span": 0.35, "beta_u1_margin": 0.23, "beta_skip_margin": 0.14, "mask_class_identity": true}`

## Pre-Registered Primary Replication Family (`Global Holm-Bonferroni m = 5, FWER <= 0.05`, 10,000 Clustered Bootstrap Draws)

1. `R1_VQ_Stress3_vs_NoVQ6`: `PredVQ_v9_1_Adapt` > equal-pool `NoVQ_v9_1_lam6.0` on `3-Stress SLA`;
2. `R2_Nonlinear_Async_vs_Linear46`: `PredVQ_v9_1_Adapt` > equal-pool `PredVQ-equipped LinearIdxV91_46p` on `Nominal Async`;
3. `R3_Nonlinear_Stress3_vs_Linear46`: `PredVQ_v9_1_Adapt` > equal-pool `PredVQ-equipped LinearIdxV91_46p` on `3-Stress SLA`;
4. `R4_Tight9995_vs_PriorGen`: `PredVQ_v9_1_Adapt` > frozen `PredVQ_v8_Adapt` (`Prior-Gen`) on `Tight 99/95 SLA`;
5. `R5_EESM_Nom_vs_PriorGen`: `PredVQ_v9_1_Adapt` > frozen `PredVQ_v8_Adapt` (`Prior-Gen`) on Python `6-Subband EESM-Nom Async`.

## Pre-Registered Secondary Replication Diagnostics (Reported Unconditionally)

- `S1_Adapt_vs_s0_Stress3`: `PredVQ_v9_1_Adapt` vs `PredVQ_v9_1_s0.00` on `3-Stress SLA`;
- `S2_v91_vs_PriorGen_Stress3`: `PredVQ_v9_1_Adapt` vs `PredVQ_v8_Adapt` on `3-Stress SLA` (honest check of 3/4-robust incremental gain);
- `S3_v91_vs_PriorGen_NomAsync`: `PredVQ_v9_1_Adapt` vs `PredVQ_v8_Adapt` on `Nominal Async` (parity check);
- `S4_v91_vs_PriorGen_EESM_BLER20`: `PredVQ_v9_1_Adapt` vs `PredVQ_v8_Adapt` on Python `6-Subband EESM-BLER20` SLA & Async;
- `S5_v91_vs_BnB`: `PredVQ_v9_1_Adapt` vs `CausalExact1Batch_BnB_v2` on Nominal Async, 3-Stress SLA, Tight SLA, and Python `EESM-Nom`;
- `S6_v91_vs_NoVQ6_NomAsync` & `S7_v91_vs_Linear46_Tight` & `S8_v91_vs_PureVQDPP_NomAsync`;
- `PredVQ_v9_1_FinalIter` (no early stopping) + 10-seed cross-seed SD/min/max on `PredVQ_v9_1_Adapt`;
- Standalone C++17 `7`-regime stack (`ep_start=4000, ep_count=104`) + synchronized `EESM-BLER20` stack/PRNG split + `0/240` parity.

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v9_1_predvq_core.py`: `aa109b537516ef50e6ba4477a31f96a5c72f048664639ab01a29b0d231ef68d7`
- `r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py`: `f5bb5745d8e052bbbbb82f54f5a62ecb298f2600894e6ad07fefc0d82f680dc1`
- `r20_6g_tsn/std_rl/v9_1_rep20_replication_study.py`: `a2ea97473e5a0d4d0eb98475593c367e25f6730ff3deec704e14c05c38924f93`
- `r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.h`: `2da74b8aed08cbd94d1bb7f56a5b4a2e169a68676f0e38dd28650d4deb2d7db6`
- `r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c`: `82ed8fe9f4cf48dee3b3b1ea076c365e1ea87590ad2cf531e834de6483c1008e`
- `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1.cpp`: `36856044c53b8a656150001edaba347754fce2da2be73986024b9609069a5c4a`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json`: `767dad981109ab2c59e2ac09d12c9b6c830e0b5193a2d459d0ab8ee06f5febab`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage2_multiscale_pareto_10seeds.json`: `fdd8edf318520ea739a0bb07c33461ab5d416eecf71152b1ac248cc4c4dd7109`
- `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json`: `f1b37cfc7477834bad09d9c63c2cfa713f63c82ee713cfadee3c737454b4a5f5`
