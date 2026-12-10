# Pre-Registered Read-Only Supplementary Blind RL-Necessity, Lookahead, & Oracle Controls Protocol (`CERT19` + `REP20`)

- **UTC Timestamp Locked**: `2026-12-10T12:50:32Z`
- **Scientific Objective**:
  - Closes four peer-review / red-team evidentiary gaps in ONE read-only supplementary pass on BOTH frozen 104-episode blind slices (`CERT19 = cert[3000..3103]` and `REP20 = cert[4000..4103]`) with ZERO RL retraining and ZERO new blind slices (`NO CERT21`):
    1. **Optimizer-Matched Linear RL (`Linear46_CPPO_BestVal` & `Linear46_CPPO_FinalIter`, 10 seeds)**: Reuses ALREADY-LOCKED `v9_1_dev64_rl_attrib_10seeds.json` (`allow_cert=False`, `TRAIN [0..911]`, exact same CPPO-PID + cross-batch survival credit + `355.2k` budget) on Panel A, `EESM-Nom`, `EESM-BLER20`, and `CERT19` `mix_plc_heavy`/`congested_32ue`/`unaligned_2hop_tsn`.
    2. **Zero-RL Contract-Only `PredVQ + 1-Batch B&B` (`PredVQ_1Batch_BnB`, `0` learned params, `0.00%` override)**: Exact `PredVQ` + 4-observer risk `s_u(b)` + shared `CausalTSCAI v2`/`VQ-LA` inside exact 1-batch combinatorial B&B (`w_vq=24.0, base_prot=4.0`, calibrated strictly on `TRAIN [0..15]`).
    3. **Zero-RL Multi-Batch Lookahead (`PredVQ_2Batch_BnB` [4-slot, `future_disc=0.65, g_max_b1=2`] & `Causal_3Batch_RHC_LP` [6-slot, locked `v7_1` `TRAIN`-tuned params], `0` RL weights, `0.00%` override)**.
    4. **Non-Deployable Non-Causal SLA-Feasible Upper Bound (`NonCausal_SLAFeasible_Oracle_BnB`)**: Evaluated on stateless `IN_DIST_REGIMES` (`nominal_inf`, `harsh_clutter_inf`, `drift_surge_inf`) across BOTH blind sets to bound irreducible causal CQI/BLER + TDD resource loss on nominal Async & W-UE.
- **Strict Non-Modification, Epistemic Tiering, & Honest-Reporting Discipline**:
  - **Epistemic Status**: `read_only_supplementary_controls_non_confirmatory` (strictly distinct from frozen primary Holm families `CERT19 m = 6` and `REP20 m = 5`).
  - **ZERO edits to `392/392` prior locked files** and **ZERO changes** to Table I/II locked main-arm entries.
  - **Binding One-Shot Honest-Reporting Rule**: Guarded by irreversible receipt (`EXECUTION_RECEIPT_BLIND_SUPP_CONTROLS.json`). Once executed, ALL empirical metrics, paired dual-p tests (whether positive, null, or negative), failure reductions, and latency/node-count profiles MUST be reported transparently and permanently SHA-256 locked (`392 + 5 = 397`).
- **Prior Locks Verified Untouched**: `{"frozen": 96, "v52": 17, "v53_dev": 22, "v53_cert15": 18, "v6_dev": 18, "total": 326, "v61_dev": 18, "v7_dev": 19, "v7_cert16": 19, "v71_maintrack": 14, "v72_maintrack": 19, "v7_3": 19, "v7_3_1": 12, "v7_4": 10, "v7_5": 9, "v7_6": 3, "v8_cert18": 13, "v9_dev104": 12, "v9_1_dev104": 13, "total_all_prior": 392, "v9_1_cert19": 12, "v9_1_fort_dev64": 2, "v9_1_rep20": 5, "v9_1_ext_lyap_cppo": 9, "v9_1_dev64_oat_cpp_diag": 2, "v9_1_dev64_rl_attrib_joint_sens": 3, "v9_1_dev64_indep_retrain_joint64": 3, "v9_1_blind_indep_retrain": 5}`

## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)

- `r20_6g_tsn/std_rl/v9_1_blind_supp_controls_study.py`: `5c3d22740a43745f2a377beb7bca8e7f46e3dbd68518d62a30ff49826a30605b`
- `r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/v9_1_dev64_rl_attrib_10seeds.json`: `3c9eef182f845feb89544559259096a5a7a0c2ad6957977a86019ab1bbe43f4c`
- `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_ext_rhc_lp_train160_tuned.json`: `66b98ea5c87730b95e5523585eccc21060394165edd12ea1793488c5a264235e`
- `r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_stage2_10seeds.json`: `767dad981109ab2c59e2ac09d12c9b6c830e0b5193a2d459d0ab8ee06f5febab`
- `r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json`: `aeb65d0d62fe612c23c6931d3a47946eb8b9874558a14e88975be2ab72a547c7`
- `r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json`: `4e877122b1f2ae57db456e8163963a471b03b89ec6d3aa86761880f60da84a33`
- `r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/summary_v9_1_blind_indep_retrain.json`: `1625631a8ff8fd5c818382f6e7ee9718091a5114d562550e26a3ab0077eaf916`
