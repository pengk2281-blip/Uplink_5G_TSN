# Pre-Registered Read-Only Blind Disjoint-Seed Retraining Replication Protocol (`CERT19` + `REP20`)

- **UTC Timestamp Locked**: `2026-12-10T10:59:52Z`
- **Scientific Objective**:
  - Closes peer-review concern `S1-2` (training-seed reproducibility on blind sets) without opening a new blind slice (`NO CERT21`) and without retraining or seed cherry-picking.
  - Reuses the ALREADY-LOCKED, from-scratch 10-disjoint-seed (`101, 202, ..., 1010`, disjoint from `{11..110}`), permuted-order `PredVQ-RL` checkpoints (`v9_1_dev64_indep_retrain_10seeds.json`, trained strictly on `TRAIN [0..911]` with `allow_cert=False`, `10/10` 100% 5s validation SLA, `0.00%` runtime override).
  - Evaluates BOTH `IndepRetrain_Adapt` (`Val-Sel.`) and `IndepRetrain_FinalIter` (`Last-Iter.`) in a single read-only pass across BOTH frozen 104-episode blind sets (`CERT19 = cert[3000..3103]` and `REP20 = cert[4000..4103]`) over Python/C99 Panel A (`Nominal`, `3-Stress`, `Tight 99/95`), Python 6-subband EESM (`EESM-Nom`, `EESM-BLER20`), and standalone C++17 (`7` regimes + synchronized `EESM-BLER20` split).
- **Strict Non-Modification, Epistemic Tiering, & Honest-Reporting Discipline**:
  - **Epistemic Status**: Read-only supplementary disjoint-seed retraining replication (`non-confirmatory`, distinct from the frozen `CERT19 m = 6` and `REP20 m = 5` primary Holm families and NOT claimed as third-party independent implementation).
  - **ZERO edits to `387/387` locked files** and **ZERO changes** to Table I/II main-arm locked numbers or primary Holm families.
  - **Binding One-Shot Honest-Reporting Rule**: Guarded by irreversible receipt (`EXECUTION_RECEIPT_BLIND_INDEP_RETRAIN.json`). Once executed, ALL empirical metrics, exact episode-cluster Clopper-Pearson bounds, cross-seed dispersion, and paired dual-p comparisons (whether higher or lower than the original frozen 10-seed checkpoints) MUST be reported transparently and permanently SHA-256 locked (`387 + 5 = 392`).
- **Prior Locks Verified Untouched**: `{"frozen": 96, "v52": 17, "v53_dev": 22, "v53_cert15": 18, "v6_dev": 18, "total": 326, "v61_dev": 18, "v7_dev": 19, "v7_cert16": 19, "v71_maintrack": 14, "v72_maintrack": 19, "v7_3": 19, "v7_3_1": 12, "v7_4": 10, "v7_5": 9, "v7_6": 3, "v8_cert18": 13, "v9_dev104": 12, "v9_1_dev104": 13, "total_all_prior": 387, "v9_1_cert19": 12, "v9_1_fort_dev64": 2, "v9_1_rep20": 5, "v9_1_ext_lyap_cppo": 9, "v9_1_dev64_oat_cpp_diag": 2, "v9_1_dev64_rl_attrib_joint_sens": 3, "v9_1_dev64_indep_retrain_joint64": 3}`

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v9_1_blind_indep_retrain_study.py`: `80ea1d4bf0aa648d8a10a85be1147a0628d761533cc2cded5f0077e47884e318`
- `r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/v9_1_dev64_indep_retrain_10seeds.json`: `5a3f3e91804afb5ef75eb020b6c93b16e242aac0d42d07e01aa3933ce8f96cb6`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json`: `767dad981109ab2c59e2ac09d12c9b6c830e0b5193a2d459d0ab8ee06f5febab`
- `r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`: `aeb65d0d62fe612c23c6931d3a47946eb8b9874558a14e88975be2ab72a547c7`
- `r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json`: `4e877122b1f2ae57db456e8163963a471b03b89ec6d3aa86761880f60da84a33`
- `r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_blind.json`: `5ad3f2ccd5f915392010fc7ac63cb0c5c78837f335d6769cf66cdd21599046f6`
- `r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.h`: `2da74b8aed08cbd94d1bb7f56a5b4a2e169a68676f0e38dd28650d4deb2d7db6`
- `r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c`: `82ed8fe9f4cf48dee3b3b1ea076c365e1ea87590ad2cf531e834de6483c1008e`
- `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1.cpp`: `36856044c53b8a656150001edaba347754fce2da2be73986024b9609069a5c4a`
