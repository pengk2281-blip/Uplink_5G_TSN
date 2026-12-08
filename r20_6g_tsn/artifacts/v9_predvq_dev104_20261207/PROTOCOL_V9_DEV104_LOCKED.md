# Pre-Registered One-Shot Held-Out Development Protocol (`v9` — `dev[1500..1603]`, `N = 104`)

- **UTC Timestamp Locked**: `2026-12-07T16:04:12Z`
- **Target Held-Out Slice**: `dev[1500..1603]` (`split='dev'`, `N = 104` virgin held-out episodes; `allow_cert=False`; ZERO `cert` access!).
- **One-Shot Guarantee**: Executed **EXACTLY ONCE** via empty-receipt guard (`EXECUTION_RECEIPT_V9_DEV104.json`); ZERO post-evaluation tuning or re-runs allowed.
- **Frozen Architecture (`V9_CandA_h30_linbud`)**: `{"use_consistent_predvq_train": true, "use_unified_calibrator_vq": true, "use_risk_input_feat": true, "train_risk_grid": [0.0, 0.0, 0.3, 0.65, 1.0, 1.5], "cost_risk_gain": 0.8, "use_contract_weight": true, "split_backlog_pert_weight": true, "train_drift_use_om_p": true, "contract_weight_exp": 0.5, "pert_coef": 0.9, "eta_pred": 0.15, "cusum_h": 3.0, "cusum_slope": 1.35, "debt_risk_coef": 0.65, "debt_risk_deadband": 0.5, "linear_budget_risk": true, "budget_r_safe": 3.0, "budget_lin_gain": 2.25, "budget_risk_coef": 1.5, "budget_risk_ref_inv": 0.25, "la_sat_thresh_db": 99.0, "use_log_f1": false, "enable_contract_rand": false, "contract_rand_prob": 0.5, "contract_tight_range": [0.97, 0.995], "contract_loose_range": [0.86, 0.96], "contract_swap_prob": 0.0, "beta_u1_margin": 0.23, "beta_skip_margin": 0.14, "mask_class_identity": true}`
- **Pre-Registered Acceptance Gates (`v9` vs frozen `v8` on same `dev[1500..1603]`, 10 seeds)**:
  1. Nominal SLA `>= 99.9%`, Nominal Async `>= v8 - 0.30 pp`, W-UE non-degraded;
  2. `3-Stress` SLA `>= v8 + 1.5 pp` AND `PredVQ_v9_Adapt vs s=0.00` paired `p < 0.05`;
  3. `ood_sla_tighten_pure` (`99%/95%`) SLA `>= 90.0%`;
  4. Python `eesm_nom` Async `>= v8 + 4.0 pp` AND `eesm_bler20` SLA `>= v8 - 2.0 pp` (target `>= v8`);
  5. 11-regime Python boundary ledger remains `0` losses (`universal_dominance = True`);
  6. C++17 `0` snapshot mismatches, `32 UE` beats `Linear`, and C++17 `cpp_16ue_nom / olla_shk / bler20_imp` materially improved.

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v9_predvq_core.py`: `d67ccf0ca49f9bcc7588d4b7ade1b718960fc039841737850ddd3db96102f55f`
- `r20_6g_tsn/std_rl/v9_baselines_and_c99.py`: `f1be7fd7e4362a1dc5ceee93ef120e84de935f7f7d53d1c548f9a835d467a267`
- `r20_6g_tsn/std_rl/v9_dev104_study.py`: `ee115b5cac3762ce9daa03958607743f4a3ce5d3ef5966cba140678be79c1b70`
- `/home/lab401/app3/pkp/projects/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c`: `82ed8fe9f4cf48dee3b3b1ea076c365e1ea87590ad2cf531e834de6483c1008e`
- `/home/lab401/app3/pkp/projects/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9.cpp`: `237cc4d6e614f816eb6c1f1595b9f53cb283714723add577c9c8d53025c4aabf`
- `r20_6g_tsn/artifacts/v9_predvq_dev104_20261207/v9_stage1_4timing_10seeds_dev64.json`: `f42639c1af198079ac21641255a8acb9f89f38bb788f3d144b27850d533cda65`
- `r20_6g_tsn/artifacts/v9_predvq_dev104_20261207/v9_stage2_10seeds.json`: `64a1f54c153f8d28246d3e33bede4c7ae3e8063751b8951e97f4bbea0fc1ced6`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage2_multiscale_pareto_10seeds.json`: `fdd8edf318520ea739a0bb07c33461ab5d416eecf71152b1ac248cc4c4dd7109`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json`: `6af6d099587e96086c1f28ae67c746a6fe3aac8bb7ce71431f8d606c4bbd886c`
