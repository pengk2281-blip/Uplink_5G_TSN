# Pre-Registered Single-Pass Protocol: `v7.4` Unified RL, Non-Divergent 5s QMIX, & Pareto Closure

- **Frozen UTC**: `2026-12-05T05:46:44Z`
- **Prior SHA-256 Locks Verified Untouched**: `291 / 291` (`allow_cert = False`)
- **Zero New Evaluation Slice & Zero Confirmatory Family Inflation**:
  - `CERT16 [2768..2831]` (`Op1..Op4 = 4/4`, `Global Holm m=12: 10/12`, `C02 p=0.0630`, `C08 p=0.3605`)
    remains anchored as the sole blind confirmatory benchmark.
  - `v7.4` evaluates once on the fixed out-of-sample slice `CONF_CLEAN64 [1400..1463]` (`split='dev'`),
    which was never accessed during `v7.4` `TRAIN [0..911]` training or `DEV64 [1016..1079]` diagnostics.
- **Primary Autonomous RL Operating Point**: `HARQSlack_225p_VQ_Raw` (`0.00%` runtime override — zero runtime barrier!),
  alongside optional stress-escalated safety backstop (`HARQSlack_225p_VQ_Backstop`) and full 6-point barrier curve.

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v7_4_core_and_baselines.py`: `410bc5896a5f70da7a71f02c089c1d1dd1b4130507d2dd3e8109830219b4f593`
- `r20_6g_tsn/std_rl/v7_4_trainers_and_study.py`: `78f88e7e63123d2812941b5a5b5ca6fee41b5e0efed721d85d502aa330afd736`
- `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v74.cpp`: `0a85b82a88beee3bd00e03f9ea15dbe6da6335aaae7ad91974d03a90f1afad62`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_harq_slack_vq_and_novq_pareto_10seeds.json`: `460fc0f766ac91b2a73c9e6f51c1478101cf47daa2b92d2e31e6a479938632ec`
- `r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/v74_qmix_5s_stabilized_10seeds_curves.json`: `6af6d099587e96086c1f28ae67c746a6fe3aac8bb7ce71431f8d606c4bbd886c`
