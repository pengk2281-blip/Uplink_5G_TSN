# Pre-Registered Protocol: `v7.2` Virgin Held-Out Confirmation (`HELD_CONF64 [1300..1363]`), Published Literature Baselines & Standalone C++17 Protocol-Stack Cross-Validation

- **Status**: **LOCKED PRE-EXECUTION** (`2026-12-04T09:30:54.667341+00:00`)
- **Prior Frozen Locks Verified Intact**: `241/241` (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 + `14` v7.1)
- **Frozen `CERT16 [2768..2831]` Policy**: **STRICTLY ZERO ACCESS (`allow_cert=False` enforced; `CERT16` remains permanently frozen at `10/12`)**
- **Algorithm Stability Rule (`Red-Team S0-3`)**: **ZERO algorithm or hyperparameter modifications** to `OARC-v5` (`ZeroFallbackExactMsgCollector`, `beta_u1 = 0.25`, `OARCv5DualAdaptiveCalibrator`) and **ZERO endpoint switches**.
- **Virgin Evaluation Slice**: `HELD_CONF64 = [1300..1363]` (`N = 64` episodes, `split="dev"`, `allow_cert=False` — verified zero prior references across the entire repository).
- **Seeds**: Full `10` seeds `(11, 22, 33, 44, 55, 66, 77, 88, 99, 110)` for ALL learning arms (`8,880 / 8,880` training episodes verified `n_fallback_ptr_used == 0` for both `VQ` and `NoVQ`).
- **Bootstrap**: Episode-clustered paired bootstrap (`B = 10,000`, `seed = 20261205 + offset`).
- **Engineering Audit Log**: All trained checkpoint SHA-256s, `v7_2_core_and_literature.py`, `v7_2_trainers.py`, `oarc_v5_native_kernel.{c,h}`, the `HELD_CONF64 [1300..1363]` slice, and all `m = 4` hypotheses/margins are 100% unchanged from initial lock (`936fa2be399d...`). Two pure engineering bugs were fixed prior to any `Suite D` output: (1) in `indep_nr_tsn_stack_sim.cpp`, 1-bit PUCCH Format-0 SR `pub_ns` was corrected from `slot_end + DECODE_FWD_NS` (`+5.5 ms == cut_ns`, which caused `async_aet == 0.000000` identically across all 10 arms; archived at `v7_2_suiteE_bug_archive_zero_async.json`) to `slot_end` (`+5.0 ms < cut_ns`, matching 3GPP TS 38.213 & `env.py:483`); (2) in `v7_2_study.py`, stress dict lookups were aligned to `C5_STRESS_3 = ('imp_high_bler_20pct', 'phy_olla_inspired_shock', 'ns_bler_recover_28pct_10s')` after `KeyError: 'high_bler_20pct'`.

## 1. Narrowed Core Thesis & Pre-Registered Confirmatory Family (`m = 4`, Holm-Bonferroni `FWER <= 0.05`)
Per Red-Team `S0-1..S0-4`, the paper's core confirmatory thesis is strictly focused on **Causal Hetero-VQ + Slot-Aligned Zero-Fallback Credit shifting the efficiency–autonomy–intervention frontier** (with training-time Shielding demoted to secondary intervention/stress boundary analysis, NOT a Raw-SLA confirmatory claim, and every stress axis reported individually rather than averaged):

1. **`C1_HeldConf_ZeroFallbackVQ_vs_SameCollNoVQ6`**: On `HELD_CONF64 [1300..1363]`, `SlotAligned_v72_ZeroFallback_VQ` (`10` seeds, `0` training fallbacks) significantly outperforms same-collector `NoVQ_v71_lam6.0_FullNoVQ` (`10` seeds, `0` training fallbacks) on In-Distribution `AET` (`mean_diff > 0`, Holm `p <= 0.05`) while maintaining unshielded `Raw All-Met` non-inferiority within `-1.0 pp` (`ci95_low >= -0.010`) and mean `Batch Override <= 1.0%`.
2. **`C2_HeldConf_vs_Published_Zhang2024_LyapPPO`**: On `HELD_CONF64 [1300..1363]`, `SlotAligned_v72_ZeroFallback_VQ` significantly outperforms published literature baseline `Lit_Zhang2024_LyapPPO` (Zhang et al. 2024, `arXiv:2411.01766`, `10` seeds) on In-Distribution `AET` (`mean_diff > 0`, Holm `p <= 0.05`) while maintaining non-inferior `In-Dist All-Met` (`ci95_low >= -0.010`).
3. **`C3_HeldConf_vs_Published_JointFlow2025_GateEDF`**: On `HELD_CONF64 [1300..1363]`, `SlotAligned_v72_ZeroFallback_VQ` significantly outperforms published literature baseline `Lit_JointFlow2025_GateEDF` (JointFlow IEEE 2025 / Becker et al. `arXiv:2511.23373`) on In-Distribution `AET` (`mean_diff > 0`, Holm `p <= 0.05`) while maintaining non-inferior `In-Dist All-Met` (`ci95_low >= -0.010`).
4. **`C4_IndepCpp17Stack_ZeroFallbackVQ_vs_SameCollNoVQ6`**: Inside the standalone compiled C++17 3GPP NR MAC/8-HARQ/Short-BSR + IEEE 802.1Qbv protocol stack (`indep_nr_tsn_stack_sim.exe` on `[1300..1363]`), `SlotAligned_v72_ZeroFallback_VQ` significantly outperforms `NoVQ_v71_lam6.0` on `cpp_16ue_nom` `AET` (`mean_diff > 0`, Holm `p <= 0.05`) AND achieves strictly higher unshielded `cpp_16ue_nom_raw` `All-Met` (`mean_diff > 0`).

## 2. Pre-Specified Secondary & Diagnostic Evaluations (Explicitly Labeled Exploratory / Diagnostic)
- **Tier-Matched `10-vs-10 Strict_100pct` Shield Audit (`S1-8`)**: Evaluates `SlotAligned_v72_ZeroFallback_VQ` (`10/10 Strict_100pct`) vs `Shield_v72_Strict10` (`10/10 Strict_100pct`) on `Raw All-Met`, `Batch Override`, and individual stress axes (`BLER20`, `OLLA-Shock`, `Recov28%`).
- **Individual Per-Axis Stress Reporting (`Important #6`)**: `imp_high_bler_20pct`, `phy_olla_inspired_shock`, `ns_bler_recover_28pct_10s`, `cpp_16ue_bler20`, `cpp_16ue_olla_shk`, and `cpp_32ue_congested` are each reported individually with 95% CIs.
- **Native C99 Hard Real-Time `< 500 us` WCET/Tail Benchmark (`Important #8`, `S1-11`)**: `12,240` batches on `16 UE` and `32 UE` measuring `Mean`, `P50`, `P99`, `P99.9`, `Max`, and `> 500 us` count for compiled `oarc_v5_native_kernel.dll` vs CPython user-space.
- **Full `10`-Seed Long-Horizon (`10s` & `20s`) Rolling Evaluation (`Important #12`)**: All `10` seeds across `16` episodes (`[1300..1315]`, `160` rollouts/arm/horizon).

## 3. Cryptographic SHA-256 Lock Table (Verified Pre-Execution)
| File | SHA-256 |
| --- | --- |
| `r20_6g_tsn/std_rl/v7_2_core_and_literature.py` | `aecb7ddc14997961a70f2d3ba64e8178a37b42dd73e81e02f0547b8fedd60dc1` |
| `r20_6g_tsn/std_rl/v7_2_trainers.py` | `ebf2cfe9ed665dcc2d518948b4a8c5b0158191e02062ff69ce274c2692c53c8e` |
| `r20_6g_tsn/std_rl/v7_2_study.py` | `df2dd08802c3bae3db4fc177d50887ce02d4ec529c6c795b23427c4a56ec9c42` |
| `r20_6g_tsn/std_rl/c_kernel/oarc_v5_native_kernel.h` | `69fb766423eec7f78a029e5e58d040cd5b1da8e124b499013ea5e1a099e61ccb` |
| `r20_6g_tsn/std_rl/c_kernel/oarc_v5_native_kernel.c` | `595c4f7757d5461339a8c5f4c213e98c2ca120d5a58eb2248bf6ab3fbaef4f83` |
| `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim.cpp` | `2da168282069c19d0a23aec3157d793c459752d6646b32ea7beaf3682c05af54` |
| `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_zero_fallback_vq_and_shield_strict10.json` | `75cf456ff955b190f798e3f28af59e03010045975f720a25ecc32839f19108df` |
| `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_lit_zhang2024_lyapppo_10seeds.json` | `b8e9bbe7d34085a6c5fa9bb1a54c12f31008b7746f80e5c146841ffb5ab8357e` |
| `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_lit_jointflow2025_train160_tuned.json` | `a11f0fe48d9ae864699dbe1cb1b251b30b5ec558c3bcc4328373db719db689ae` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_flagship_and_2x2_shield_select_bundle.json` | `b6f7ab478de46f9afe1b092b1d6f2264ba72bb0f1ddddaa9669be1e0c35c9e63` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_same_collector_novq_lam6_lam8_10seeds.json` | `727da78fbd2b66cd991661f71bea52fb5504e0b94c30a640aa952e1f760feddf` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_deepmlp_10seeds_complete_bundle.json` | `c0d3141797d4ff42512d64fd5b06df075fec8d724f4a24ff471be24ab08b9753` |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | `d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json` | `f1b37cfc7477834bad09d9c63c2cfa713f63c82ee713cfadee3c737454b4a5f5` |
