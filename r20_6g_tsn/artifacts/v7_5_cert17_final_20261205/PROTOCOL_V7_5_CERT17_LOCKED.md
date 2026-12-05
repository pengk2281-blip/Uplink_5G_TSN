# Locked Pre-Registered Blind Confirmation Protocol: `v7.5 CERT17 [2832..2895]` (`N = 64`)

- **Frozen UTC**: `2026-12-05T10:25:47Z`
- **Prior SHA-256 Locks Verified Untouched**: `301 / 301`
- **Explicit User Authorization**: `Option A` — Single-pass final blind confirmation on untouched
  `cert[2832..2895]` (`N = 64`) with **zero retraining** of `HARQSlack_225p_VQ` or `QMIX_2Tier_5s_Stabilized`.
- **Strict Provenance Attribution (`Closes S0-1 & S2 #12`)**:
  - `CERT16 [2768..2831]` (`Global Holm m=12: 10/12`) is the blind test of the prior `v7` policy (`SlotAligned_v7`);
  - `CONF_CLEAN64 [1400..1463]` (`dev`) is the `v7.4` post-`CERT16` development / out-of-training-sample validation slice;
  - `CERT17 [2832..2895]` (`cert`) is the **sole untouched blind confirmation slice** for `HARQSlack_225p_VQ`.
- **Recommended Deployment Operating Point (`Closes S1-1`)**: `HARQSlack_225p_VQ_Backstop` (`r_min=3 -> r_stress=5`),
  paired with `HARQSlack_225p_VQ_Raw` (`0.00%` override) as the pure unshielded RL benchmark.
- **Operational Sanity Gates (`Op1..Op3`)**:
  - `Op1`: `HARQSlack_225p_VQ_Backstop` Nominal All-Met SLA `>= 99.5%` and Batch Override `<= 1.0%`;
  - `Op2`: `HARQSlack_225p_VQ_Raw` (`0.00%` override) Nominal All-Met SLA `>= 99.5%`;
  - `Op3`: Native C99 `225p` scheduling inference-kernel `> 500 us` count `== 0 / 12,240` at `16/32 UE`.
- **Single Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 5, FWER <= 0.05`)**:
  Tested via 10,000-draw two-sided episode-clustered paired bootstrap mean-difference `p_holm <= 0.05`
  (with exact two-sided episode sign-test `p_sign` reported side-by-side):
  - `C1_VQ_Gain`: `HARQSlack_225p_VQ_Backstop` vs. `HARQSlack_225p_NoVQ_lam6.0_Backstop` (Nominal `Async Timely Rate`);
  - `C2_PureRule_Gain`: `HARQSlack_225p_VQ_Backstop` vs. `FixedPLCPrio_PureVQDPP` (Nominal `Async Timely Rate`);
  - `C3_LinearRL_Gain`: `HARQSlack_225p_VQ_Backstop` vs. `LinearIdx_CEM_40p_Backstop` (Nominal `Async Timely Rate`);
  - `C4_MARL_QMIX_Gain`: `HARQSlack_225p_VQ_Backstop` vs. `QMIX_2Tier_5s_Stab_FullOARCShell` (Nominal `Async Timely Rate`);
  - `C5_MyopicBnB_Gain`: `HARQSlack_225p_VQ_Backstop` vs. `CausalExact1Batch_BnB_v2` (Nominal `Async Timely Rate`).
- **Pre-Specified Exploratory / Boundary Analyses**: `Raw` counterparts, `FinalIter` vs `BestVal`,
  internal hybrid ablation `FixedPLCPrio_LearnedRes` (`12/16` UEs running our 225p RL actor), 11-regime
  generalization (`Table II`, including `EESM-BLER20` `Backstop` vs `Raw` & `scale_24/32` / `MultiCell-ICI` boundaries),
  and independent C++17 directional / snapshot parity validation.

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v7_4_core_and_baselines.py`: `410bc5896a5f70da7a71f02c089c1d1dd1b4130507d2dd3e8109830219b4f593`
- `r20_6g_tsn/std_rl/v7_4_trainers_and_study.py`: `78f88e7e63123d2812941b5a5b5ca6fee41b5e0efed721d85d502aa330afd736`
- `r20_6g_tsn/std_rl/v7_5_cert17_core_and_study.py`: `54fb3593c62bb65a9ab72f90711c590b55054e7135dce3b8e07fefb16bae6098`
- `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v74.cpp`: `0a85b82a88beee3bd00e03f9ea15dbe6da6335aaae7ad91974d03a90f1afad62`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_harq_slack_vq_and_novq_pareto_10seeds.json`: `460fc0f766ac91b2a73c9e6f51c1478101cf47daa2b92d2e31e6a479938632ec`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json`: `6af6d099587e96086c1f28ae67c746a6fe3aac8bb7ce71431f8d606c4bbd886c`
- `r20_6g_tsn/artifacts/v7_5_cert17_final_20261205/v75_tau_u0_5point_sensitivity_dev64.json`: `232caf321a11775e68497d03c824a043aac5da4eba097c2ecd0ebcb9f71ad377`
