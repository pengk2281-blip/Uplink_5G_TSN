# Registered Post-Closure Verification Patch: `v7.3.1` (Zero New Evaluation Slice)

- **Status**: **LOCKED PRE-EXECUTION — ZERO POST-LOCK CODE EDITS PERMITTED** (`2026-12-04T21:21:22.593848+00:00`)
- **Prior Frozen Locks Verified Intact**: `279/279` (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 + `14` v7.1 + `19` v7.2 + `19` v7.3)
- **Anti-Inflation Policy (`S1-4`)**: **NO new evaluation slice is opened and NO new confirmatory family is created.** `CERT16 [2768..2831]` (`Op1..Op4 = 4/4`, `Global Holm m=12: 10/12`, `C02/C08` openly disclosed) stands as the **sole primary blind benchmark**, while `CONF_CLEAN64 [1400..1463]` and `HELD_CONF64 [1300..1363]` serve strictly as fixed external-baseline and cross-stack verification slices.
- **Proposed Method Retraining**: **NONE** — reuses exact locked `SlotAligned_v72_ZeroFallback_VQ` (`960` `TRAIN` eps/seed, `0 / 8,880` fallbacks).

## 1. Surgical Scope of `v7.3.1` (`Suite J`)
1. **`S0-1` (`LGQP_QMIX_2Tier_FullOARCShell` Non-Noop Equal-Shell Isolation)**: Wraps `LGQP_QMIX_2Tier` inside the exact `OARC-v5` deployment shell (`r_min=3 -> r_stress=5` barrier + `CausalTSCAI v2` + `OARC-LA-VQ` + counterfactual `Batch Ovr%`) across Python `CONF_CLEAN64`, Python `IndepEESM`, and parity-verified C++17 `v7.3.1` (`0` grant mismatches across all `11` configs).
2. **`S1-5` (`QMIX` Learning Curve & `2x` Budget `1,920`-ep Convergence Proof)**: Evaluates 10-seed `LGQP_QMIX_2Tier_2xBudget_1920ep` (`1,776` train + `144` full-5s val = `1,920` `TRAIN` eps/seed, `2.0x` our flagship's `960`-ep budget) both unshielded (`Adapt`) and with `FullOARCShell` against `960`-ep `SlotAligned_v72_ZeroFallback_VQ` on `CONF_CLEAN64 [1400..1463]`.
3. **`S0-2` (C++17 `cpp_16ue_bler20_imp` Windup Bug Repair & Dynamic Prose Guard)**: Eliminates `v7.3`'s `target_bler=0.10` OLLA + LA backoff windup + $\mathbb{E}[\max(X,0.20)]=26.7\%$ inflation on exogenous broadband `20%` impulse loss, programmatically asserting agreement with Python `imp_high_bler_20pct` and generating all reconciliation descriptions dynamically from measured values.

## 2. Pre-Execution SHA-256 Lock Table

| File | Pre-Execution SHA-256 |
| --- | --- |
| `r20_6g_tsn/std_rl/v7_3_1_patch_core.py` | `0adbef481ad419a98baa289ff11f00b6696bcffe566da38d1aa48706dee29c54` |
| `r20_6g_tsn/std_rl/v7_3_1_qmix_convergence_and_study.py` | `6fd19352109e7143bb4b2c8a5b8201eb7cdd071697c16ed38a830b825d05b68d` |
| `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v73_1.cpp` | `a41c656e21fed03f153f538ee453792ce2f37a82c2b99c80678b30219c05d1e9` |
| `r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205/v73_1_qmix_2xbudget_10seeds_curves.json` | `fd7c3e477e05f39b1c3e9bf62f8855f746267ed489b9366e5fc30b986a714e40` |
| `r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_lgqp_qmix_2tier_10seeds.json` | `fb6945ebb5d0b7e142087a555f652492221d346a7614bfe8296a40e83d32f23a` |
| `r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_becker2025_hybrid_cg_10seeds.json` | `3718316f9a1bd1ea3e6efc1b85b8484120190edfa1c290b1e76b88d3fbb60dd9` |
| `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_zero_fallback_vq_and_shield_strict10.json` | `75cf456ff955b190f798e3f28af59e03010045975f720a25ecc32839f19108df` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_same_collector_novq_lam6_lam8_10seeds.json` | `727da78fbd2b66cd991661f71bea52fb5504e0b94c30a640aa952e1f760feddf` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_deepmlp_10seeds_complete_bundle.json` | `c0d3141797d4ff42512d64fd5b06df075fec8d724f4a24ff471be24ab08b9753` |
| `r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/summary_v7_3.json` | `8c3bad1c63ecc08801c4c41601f976575ca6381cc31716320906e3a20615d770` |
