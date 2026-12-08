# Pre-Registered Read-Only Supplementary Blind Evaluation Protocol (`Lyap-CPPO-PID`, `CERT19` + `REP20`)

- **UTC Timestamp Locked**: `2026-12-08T17:28:59Z`
- **Scientific Purpose & External Literature Grounding**:
  - Evaluates a peer-reviewed centralized constrained-RL external baseline (`Lyap-CPPO-PID`, `293` active parameters, `0.00%` runtime override) anchored in Bi et al., *IEEE Trans. Wireless Commun.*, 2021 (`bi2020lydroo`, centralized Lyapunov VQ-guided DRL) and Stooke et al., *Proc. ICML*, 2020 (`stooke2020pid`, PID-Lagrangian PPO).
  - Shares the exact centralized Plackett-Luce dual-slot grant menu, strict causal cutoff, causal TSCAI phase-drift gating, VQ-coupled SINR backoff (`CrossLayerCausalFrontendV45`), settled Freedman-buffered virtual queue `Q_u(b)` + `V_t` (`ExactFreedmanCausalCalibrator`), and `355.2k`-batch 10-seed training budget strictly on `TRAIN [0..911]` (`allow_cert=False`), while omitting `PredVQ-RL`'s multi-TB HARQ-802.1Qbv survival model, 1-step survival-weighted `PredVQ`, 4-observer risk perturbation `s_u(b)`, and cross-batch parent-grant credit.
- **Strict Non-Modification & Statistical Discipline**:
  - **ZERO new blind slices opened**: evaluates read-only on the exact same frozen `CERT19 = cert[3000..3103]` (`N = 104`) and `REP20 = cert[4000..4103]` (`N = 104`) episodes.
  - **ZERO edits to `370/370` locked files** and **ZERO retroactive changes** to the frozen primary Holm-Bonferroni confirmatory families (`CERT19` `m = 6`, `REP20` `m = 5`).
  - **Binding Honest-Reporting Rule**: Guarded by irreversible one-shot receipt (`EXECUTION_RECEIPT_EXT_LYAP_CPPO.json`). Once executed, ALL empirical metrics and paired head-to-head outcomes across Panel A, Panel B (`cfg1..cfg4`), Panel C (`11` Python generalization regimes), standalone C++17 (`7` regimes), and `REP20` (including any regime where `Lyap-CPPO-PID` ties or outperforms `PredVQ-RL`) MUST be reported transparently and permanently SHA-256 locked.
- **Prior Locks Verified Untouched**: `{"frozen": 96, "v52": 17, "v53_dev": 22, "v53_cert15": 18, "v6_dev": 18, "total": 326, "v61_dev": 18, "v7_dev": 19, "v7_cert16": 19, "v71_maintrack": 14, "v72_maintrack": 19, "v7_3": 19, "v7_3_1": 12, "v7_4": 10, "v7_5": 9, "v7_6": 3, "v8_cert18": 13, "v9_dev104": 12, "v9_1_dev104": 13, "total_all_prior": 370, "v9_1_cert19": 12, "v9_1_fort_dev64": 2, "v9_1_rep20": 5}`

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v9_1_ext_lyap_cppo.py`: `88e24ff654a7db2b6cbe28231cf300f9f1027c7f62f2115ca1d7139a8da7535f`
- `r20_6g_tsn/std_rl/v9_1_ext_lyap_cppo_study.py`: `6ad98bfee241786d270bb21f6801117f95deae331b04c36d5157149a6af11ff1`
- `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1.cpp`: `36856044c53b8a656150001edaba347754fce2da2be73986024b9609069a5c4a`
- `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1_ext.cpp`: `345b66ef9e351c19c9d50fb362680e7f61cddcaa554ebc4b94f8e69d9a4b0dfe`
- `r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/v9_1_ext_lyap_cppo_10seeds.json`: `5700ca656cfd7656281d7bf2ef5a27e318f1d705cefdec670294ae260a535e77`
- `r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/summary_v9_1_ext_lyap_cppo_dev64.json`: `a7c3fef6200fd9e6a513d3d6ad8e5b23f84fe0ccfa811f4b8d6f1f83bf396acc`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json`: `767dad981109ab2c59e2ac09d12c9b6c830e0b5193a2d459d0ab8ee06f5febab`
- `r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`: `aeb65d0d62fe612c23c6931d3a47946eb8b9874558a14e88975be2ab72a547c7`
- `r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json`: `4e877122b1f2ae57db456e8163963a471b03b89ec6d3aa86761880f60da84a33`
