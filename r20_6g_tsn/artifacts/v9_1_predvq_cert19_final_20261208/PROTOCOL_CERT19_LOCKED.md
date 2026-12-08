# Pre-Registered One-Shot Blind Confirmation Protocol (`v9.1` — `CERT19 = cert[3000..3103]`, `N = 104`)

- **UTC Timestamp Locked**: `2026-12-08T04:36:59Z`
- **Target Blind Slice**: `CERT19 = cert[3000..3103]` (`split='cert'`, `N = 104` virgin orthogonal extension episodes; `SeedSplitConfig(cert_episodes=(2000, 3104))`; ZERO overlap with `train[0..999]`, `dev[1000..1999]`, or retired `cert[2000..2999]`).
- **Provenance & User Authorization Disclosure (Route A)**:
  - Prior generations (`v4..v8`) exhausted `cert[2000..2999]` (`CERT1..CERT18`, locked untouched under `326/326` SHA-256 hashes).
  - On virgin development slice `dev[1604..1707]` (`N = 104`, 10 seeds), frozen `v9.1` passed `4/5` pre-registered dev gates (`G1..G4`) and `4/5` mechanical hard gates (`M2..M5`), beating frozen `v8` across `3-Stress (+2.44 pp, p=0.0025)`, `99%/95% Tighten (+8.85 pp, p<1e-4)`, `eesm_nom (+9.09 pp)`, `eesm_olla (+6.97 pp)`, C++17 `7/7` regimes (`+5.0..+18.1 pp`), equal-pool `NoVQ_lam6 (+12.50 pp, p<1e-4)`, and equal-pool `LinearIdxV91 (+3.71 pp Async, +8.62 pp 3-Stress)`, with `0/55` strict Pareto losses (`G5` flagged only `scale_24ue` vs `99.62%`-SLA `LinearIdxV91` at `-0.44 pp, p=0.237` while `v9.1` maintained `100.00%` SLA).
  - Zero-retrain `DEV64` 10-seed structural diagnostic further verified `< 0.65 pp` reliance on deployment-only `V_t` / `unmask_vt` (`3-Stress -0.10 pp`, Python `eesm_bler20 -0.63 pp`, C++17 `eesm_bler20 +0.62 pp`).
  - Based on this evidence, the project owner explicitly authorized **Route A**: launching ONE-SHOT `CERT19 = cert[3000..3103]` on the exact already-frozen `v9.1` weights (`0` algorithm/weight edits) despite the `G5` literal flag, while explicitly noting `CERT19` does not preclude future follow-up revisions if needed.
- **One-Shot Execution Guarantee**: `CERT19` is guarded by empty-receipt lock (`EXECUTION_RECEIPT_CERT19.json`); ZERO re-runs or post-CERT19 parameter tuning allowed on `cert[3000..3103]`.
- **Prior Locks Verified Untouched**: `{"frozen": 96, "v52": 17, "v53_dev": 22, "v53_cert15": 18, "v6_dev": 18, "total": 326, "v61_dev": 18, "v7_dev": 19, "v7_cert16": 19, "v71_maintrack": 14, "v72_maintrack": 19, "v7_3": 19, "v7_3_1": 12, "v7_4": 10, "v7_5": 9, "v7_6": 3, "v8_cert18": 13, "v9_dev104": 12, "v9_1_dev104": 13, "total_all_prior": 351}`
- **Frozen Architecture (`V91_FROZEN_ARCH`)**: `{"train_risk_grid": [0.0, 0.0, 0.0, 0.0, 0.75, 1.5], "cost_risk_gain": 1.15, "enable_multiscale_24ue": false, "enable_bw30_24ue": false, "use_contract_weight": true, "split_backlog_pert_weight": true, "train_drift_use_om_p": false, "contract_weight_exp": 0.5, "pert_coef": 1.4, "eta_pred": 0.15, "cusum_h": 3.35, "cusum_max": 5.15, "cusum_slope": 2.1, "avg_la_thresh_db": 1.6, "avg_la_gain": 1.65, "vt_la_thresh_db": 1.55, "vt_la_gain": 3.2, "include_drift_in_cell_risk": false, "debt_risk_coef": 0.65, "debt_risk_deadband": 1.45, "budget_r_safe": 2.6, "budget_lin_gain": 2.25, "budget_frac_start": 0.58, "budget_frac_span": 0.35, "beta_u1_margin": 0.23, "beta_skip_margin": 0.14, "mask_class_identity": true}`

## Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 6, FWER <= 0.05`, 10,000 Clustered Bootstrap Draws)

1. `H1_VQ_Stress_Gain_vs_NoVQ6`: `PredVQ_v9_1_Adapt` > equal-pool `NoVQ_v9_1_lam6.0` on `3-Stress SLA`;
2. `H2_Contract_vs_StaticClass_Cfg4`: `PredVQ_v9_1` > `StaticClass_CPT_Only` on `cfg4_continuous_nonaligned` Nominal Async;
3. `H3_PureRule_Gain_vs_FixedPLCPure`: `PredVQ_v9_1_Adapt` > `FixedPLCPrio_PureVQDPP` on Nominal Async;
4. `H4_MARL_Gain_vs_QMIX5s`: `PredVQ_v9_1_Adapt` > `QMIX_2Tier_5s_FullShell` on Nominal Async;
5. `H5_ExactBnB_Gain`: `PredVQ_v9_1_Adapt` > `CausalExact1Batch_BnB_v2` on Nominal Async;
6. `H6_Autonomous_vs_HardPLCHybrid_PLCHeavy`: `PredVQ_v9_1_Adapt` > `HardPLC_PredVQ_v9_1` on `mix_plc_heavy` Async.

## Pre-Registered Secondary Confirmatory Checks & Component Ablations (Route A)

- `S1`: `PredVQ_v9_1_Adapt` vs `PredVQ_v9_1_s0.00` on `3-Stress SLA` (adaptive causal risk modulation gain);
- `S2`: `PredVQ_v9_1_Adapt` vs frozen `PredVQ_v8_Adapt` on `3-Stress SLA`, `99%/95% Tighten SLA`, `eesm_nom`, `eesm_olla`, `eesm_bler20`, and C++17 `7` regimes;
- `S3`: `PredVQ_v9_1_Adapt` vs equal-pool `LinearIdxV91_46p` on Nominal Async & `3-Stress SLA`;
- `S4`: `PredVQ_v9_1` vs class-name-free `StaticContract_Alpha98` across `cfg1..cfg4`;
- `S5` (Route-A Pre-Registered Secondary Component Ablations, 10 seeds each): `Abl1_NoUnmaskVt`, `Abl2_FixedVmax` (`V_t=4.0` train-deploy identical), `Abl3_CusumMax10`, `Abl4_NoLAObs`, `Abl5_NoBudget`;
- Dual 11-regime boundary ledger reporting BOTH original `v8` threshold (`b_sla >= 95%`) AND strict Pareto (`b_sla >= ref_sla - 0.10 pp`).

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v9_1_predvq_core.py`: `aa109b537516ef50e6ba4477a31f96a5c72f048664639ab01a29b0d231ef68d7`
- `r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py`: `f5bb5745d8e052bbbbb82f54f5a62ecb298f2600894e6ad07fefc0d82f680dc1`
- `r20_6g_tsn/std_rl/v9_1_cert19_study.py`: `30e2faec80859bd26ce3c1ad44507438977109d1453dea7d3ddc5fd562fd643f`
- `r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.h`: `2da74b8aed08cbd94d1bb7f56a5b4a2e169a68676f0e38dd28650d4deb2d7db6`
- `r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c`: `82ed8fe9f4cf48dee3b3b1ea076c365e1ea87590ad2cf531e834de6483c1008e`
- `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1.cpp`: `36856044c53b8a656150001edaba347754fce2da2be73986024b9609069a5c4a`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage1_4timing_10seeds_dev64.json`: `0f97699f7be48143b9ac71b04b6d575b04ae923ca34c6d0e3f7f1835df82994e`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json`: `767dad981109ab2c59e2ac09d12c9b6c830e0b5193a2d459d0ab8ee06f5febab`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage1_4timing_10seeds_dev64.json`: `e82937c7037c7c91f0dc7bdfc91c32b131db2240e24e3865b9c82434aacf3e84`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage2_multiscale_pareto_10seeds.json`: `fdd8edf318520ea739a0bb07c33461ab5d416eecf71152b1ac248cc4c4dd7109`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json`: `6af6d099587e96086c1f28ae67c746a6fe3aac8bb7ce71431f8d606c4bbd886c`
- `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json`: `f1b37cfc7477834bad09d9c63c2cfa713f63c82ee713cfadee3c737454b4a5f5`
- `r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_becker2025_hybrid_cg_10seeds.json`: `3718316f9a1bd1ea3e6efc1b85b8484120190edfa1c290b1e76b88d3fbb60dd9`
