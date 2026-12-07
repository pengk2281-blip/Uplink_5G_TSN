# Pre-Registered Virgin Blind Confirmation Protocol (`v8` — `CERT18 = cert[2896..2999]`, `N = 104`)

- **UTC Timestamp Locked**: `2026-12-07T08:32:39Z`
- **Target Blind Slice**: `cert[2896..2999]` (`split='cert'`, `N = 104` untouched episodes; final virgin slice in `cert[2000..2999]`).
- **Zero Retraining**: All neural & linear weights (`v8_stage1_4timing_10seeds_dev64.json`, `v8_stage2_multiscale_pareto_10seeds.json`, `v74_qmix_5s_stabilized_10seeds_curves.json`) were trained strictly on `TRAIN [0..911]` and validated on `DEV64 [1016..1079]` (`allow_cert=False`) BEFORE locking this file.
- **Primary Autonomous Deployment Operating Point**: `PredVQ_RL_Adapt` (`246` params, `0.00%` rule override, HARQ-Survival Predictive VQ + causal risk-conditioned `s(b)`).
- **Single Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 6, FWER <= 0.05`)**:
  1. `H1_VQ_Stress_Gain`: `PredVQ_RL_Adapt` vs. `NoVQ_v8_lam6.0` on `3-Stress` All-Met SLA (`0.00%` override);
  2. `H2_Contract_vs_StaticClass`: `PredVQ_RL` vs. `StaticClass_CPT_Only` on `cfg4_continuous_nonaligned` (`Nominal Async Timely Rate`, fixed pre-registered endpoint);
  3. `H3_PureRule_Gain`: `PredVQ_RL_Adapt` vs. `FixedPLCPrio_PureVQDPP` (`Nominal Async Timely Rate`);
  4. `H4_MARL_QMIX_Gain`: `PredVQ_RL_Adapt` vs. `QMIX_2Tier_5s_FullShell` (`Nominal Async Timely Rate`);
  5. `H5_ExactBnB_Gain`: `PredVQ_RL_Adapt` vs. `CausalExact1Batch_BnB_v2` (`Nominal Async Timely Rate`);
  6. `H6_Autonomous_vs_HardPLCHybrid_PLCHeavy`: `PredVQ_RL_Adapt` vs. `HardPLC_PredVQ_Hybrid` on `mix_plc_heavy` (`Async Timely Rate`).
- **Mandatory Complete-Metric Reporting Rule**: Every table and experiment MUST co-report ALL primary metrics (`SLA`, `Async Timely`, and `Stress / BLER20`); selective omission of unfavorable metrics is strictly prohibited.

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v8_predvq_core.py`: `0c2f7d7d90288c1b764a53379c241d687573a305bcb73c747e0fd64ff9edb4a5`
- `r20_6g_tsn/std_rl/v8_baselines_and_c99.py`: `721b9a10605730e0256aa8e541547c81df9c7debca5169ad827f6d7894093318`
- `r20_6g_tsn/std_rl/v8_cert18_core_and_study.py`: `6673b741c86b865c607cacd72c22e8d4b6b4ed8ff73f89e376bd34f76bbc7873`
- `/home/lab401/app3/pkp/projects/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v8.c`: `cca3d47b6d82309a5eacf2569dd9b3009014b455db5797aa8110f6c4b5821161`
- `/home/lab401/app3/pkp/projects/Uplink_5G_TSN/r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v8.cpp`: `da603803af9d8535dabb7a8f9dfc3726e01b0972907affb3a66d44fdd5730158`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage1_4timing_10seeds_dev64.json`: `e82937c7037c7c91f0dc7bdfc91c32b131db2240e24e3865b9c82434aacf3e84`
- `r20_6g_tsn/artifacts/v8_predvq_cert18_final_20261206/v8_stage2_multiscale_pareto_10seeds.json`: `fdd8edf318520ea739a0bb07c33461ab5d416eecf71152b1ac248cc4c4dd7109`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json`: `6af6d099587e96086c1f28ae67c746a6fe3aac8bb7ce71431f8d606c4bbd886c`
