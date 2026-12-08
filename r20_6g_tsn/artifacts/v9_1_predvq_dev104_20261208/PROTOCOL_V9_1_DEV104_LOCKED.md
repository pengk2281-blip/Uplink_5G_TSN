# Pre-Registered One-Shot Held-Out Development Protocol (`v9.1` — `dev[1604..1707]`, `N = 104`)

- **UTC Timestamp Locked**: `2026-12-08T00:49:47Z`
- **Target Held-Out Slice**: `dev[1604..1707]` (`split='dev'`, `N = 104` virgin held-out episodes; `allow_cert=False`; ZERO `cert` access; `dev[1500..1603]` strictly retired!).
- **One-Shot Guarantee**: Executed **EXACTLY ONCE** via empty-receipt guard (`EXECUTION_RECEIPT_V9_1_DEV104.json`); ZERO post-evaluation tuning or re-runs allowed.
- **Frozen Architecture (`V91_FROZEN_ARCH`)**: `{"train_risk_grid": [0.0, 0.0, 0.0, 0.0, 0.75, 1.5], "cost_risk_gain": 1.15, "enable_multiscale_24ue": false, "enable_bw30_24ue": false, "use_contract_weight": true, "split_backlog_pert_weight": true, "train_drift_use_om_p": false, "contract_weight_exp": 0.5, "pert_coef": 1.4, "eta_pred": 0.15, "cusum_h": 3.35, "cusum_max": 5.15, "cusum_slope": 2.1, "avg_la_thresh_db": 1.6, "avg_la_gain": 1.65, "vt_la_thresh_db": 1.55, "vt_la_gain": 3.2, "include_drift_in_cell_risk": false, "debt_risk_coef": 0.65, "debt_risk_deadband": 1.45, "budget_r_safe": 2.6, "budget_lin_gain": 2.25, "budget_frac_start": 0.58, "budget_frac_span": 0.35, "beta_u1_margin": 0.23, "beta_skip_margin": 0.14, "mask_class_identity": true}`
- **Pre-Registered 5 Mechanical Hard Gates for Option C (`CERT19 = cert[3000..3103]`) — 100% ALL REQUIRED**:
  1. `M1`: All 5 pre-registered held-out gates `G1..G5` PASS;
  2. `M2`: Comprehensive clear lead over frozen `v8` on same slice without robbing Peter to pay Paul (`3-Stress >= v8 + 1.5 pp` AND paired `p < 0.05`, `Tight >= 90.0%`, `eesm_nom Asy >= v8 + 4.0 pp`, `NomSLA >= 99.9%`, `NomAsy/W-UE >= v8 - 0.30 pp`, AND Python 11 regimes + 4 timing ablations wins clearly > losses with ZERO single-regime regression `> 2.0 pp`);
  3. `M3`: `PredVQ_v9_1_Adapt` beats equal-pool `NoVQ_v9_1_lam6.0` on `3-Stress SLA` with paired `p < 0.05`;
  4. `M4`: `PredVQ_v9_1_Adapt` beats equal-pool `LinearIdxV91_46p` on BOTH Nominal Async & `3-Stress`, AND `Adapt vs s=0.00` on `3-Stress` has paired `p < 0.05`;
  5. `M5`: C++17 `7`-regime standalone stack clearly beats `v8` overall (esp. `cpp_16ue_nom` clearly up, zero major regression), `0` cross-language snapshot mismatches, and `326/326` prior SHA-256 locks intact.

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v9_1_predvq_core.py`: `aa109b537516ef50e6ba4477a31f96a5c72f048664639ab01a29b0d231ef68d7`
- `r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py`: `f5bb5745d8e052bbbbb82f54f5a62ecb298f2600894e6ad07fefc0d82f680dc1`
- `r20_6g_tsn/std_rl/v9_1_dev104_study.py`: `5cf7c817d341723cde4471a52fc0217de7e895be70b03a181ca0460fe20bf51a`
- `/home/lab401/app3/pkp/projects/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.h`: `2da74b8aed08cbd94d1bb7f56a5b4a2e169a68676f0e38dd28650d4deb2d7db6`
- `/home/lab401/app3/pkp/projects/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c`: `82ed8fe9f4cf48dee3b3b1ea076c365e1ea87590ad2cf531e834de6483c1008e`
- `/home/lab401/app3/pkp/projects/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1.cpp`: `36856044c53b8a656150001edaba347754fce2da2be73986024b9609069a5c4a`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage1_4timing_10seeds_dev64.json`: `0f97699f7be48143b9ac71b04b6d575b04ae923ca34c6d0e3f7f1835df82994e`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json`: `767dad981109ab2c59e2ac09d12c9b6c830e0b5193a2d459d0ab8ee06f5febab`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage1_4timing_10seeds_dev64.json`: `e82937c7037c7c91f0dc7bdfc91c32b131db2240e24e3865b9c82434aacf3e84`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage2_multiscale_pareto_10seeds.json`: `fdd8edf318520ea739a0bb07c33461ab5d416eecf71152b1ac248cc4c4dd7109`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json`: `6af6d099587e96086c1f28ae67c746a6fe3aac8bb7ce71431f8d606c4bbd886c`
