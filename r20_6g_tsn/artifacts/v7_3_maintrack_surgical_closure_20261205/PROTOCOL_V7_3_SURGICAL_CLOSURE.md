# Pre-Registered Protocol: `v7.3` Surgical Main-Track Closure (`CONF_CLEAN64 [1400..1463]`)

- **Status**: **LOCKED PRE-EXECUTION — ZERO POST-LOCK CODE EDITS PERMITTED** (`2026-12-04T14:04:06.087903+00:00`)
- **Prior Frozen Locks Verified Intact**: `260/260` (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 + `14` v7.1 + `19` v7.2)
- **Frozen `CERT16 [2768..2831]`, `v7.1 [1200..1263]`, & `v7.2 [1300..1363]` Policy**: **100% READ-ONLY (`allow_cert=False` enforced)**
- **Proposed Method Retraining**: **NONE** — reuses exact locked `v7.2` `SlotAligned_v72_ZeroFallback_VQ` (`0 / 8,880` fallbacks, `888` train + `72` val = `960` `TRAIN` eps/seed) and `v7.1` `External_DeepMLP_10s_VQ` checkpoints bit-for-bit.
- **Virgin Evaluation Slice**: `CONF_CLEAN64 = [1400..1463]` (`N = 64` untouched episodes, `split="dev"`, `allow_cert=False`), executed ONLY after passing `--dry-run-smoke` on `TRAIN [0..3]`.
- **Bootstrap & Sign Test**: Episode-clustered paired bootstrap (`B = 10,000`, `seed = 20261205 + offset`) + exact two-sided binomial episode-cluster sign test (`exact_episode_sign_p`), with `n_seeds_a = 10` and `n_seeds_b = 10` across all `4` primary tests.

## 1. Surgical Engineering Fixes Pre-Verified by Unit Tests (`test_v7_3_surgical_closure.py`)
1. **Operating-Point Selector (`S0-1`)**: Evaluates ALL `7` Profile A (`Embedded_C99_Budget256`: `params<=256`, `c99_p99_32ue<=25us`, `c99_max_32ue<=500us`, `indist_met>=99.5%`, `raw_met>=99.0%`, `override<=1.0%`, `plc_heavy>=95.0%`) and ALL `7` Profile B (`Server_vRAN_MultiCB1024`: `params<=1024`, `c99_max_32ue<=500us`, `py_p99_32ue<=1500us`, `indist_met>=99.5%`, `raw_met>=99.0%`, `override<=1.0%`, `eesm_bler20>=72.0%`) constraints using 100% genuinely measured `225p` AND `909p` C99/Python/slice fields (zero hardcoded constants).
2. **Cross-Language C++17 Baseline Parity (`S0-2`)**: Fixes `DeepMLP` interleaved `(19, 25, 17)` weight stride + `OarcKey7` and `CG_Type1_PF` `(prio, is_retx, rem_ms, u)` sorting in `indep_nr_tsn_stack_sim_v73.cpp`, verified at `0` grant mismatches across all `10` policy configurations via `--verify-parity`.
3. **Faithful External Baselines & Honest Naming (`S0-3`, `S1-4`)**:
   - `LGQP_QMIX_2Tier_Adapt` (`10` seeds `11..110`, `326` agent params + `567` monotonic `|W_mix|>=0` QMIX CTDE hypernetwork, 2-tier `{skip, U0_full_fit, U1_full_fit, U0_split_frag, U1_split_frag}` actions, `888+72=960` `TRAIN` eps/seed), alongside `LGQP_QMIX_2Tier_OARCShell` (equal `OARC-LA` shell) and renamed `LyapPPO_SingleAgent_Adapt`;
   - `Becker2025_HybridCG_DynResidual` (`10` independent `TRAIN` subsample calibrations so `n_seeds_b = 10`, Stage-1 static periodic CG pre-allocation + unused-PRB reclamation + Stage-2 dynamic TDD/TAS residual), cleanly separated from `GateEDF_DynHeuristic` (nominal gate-alignment reference only).

## 2. Pre-Registered Confirmatory Family on Virgin `CONF_CLEAN64 [1400..1463]` (`m = 4`, Holm `FWER <= 0.05`)
1. **`F1_ConfClean_ZeroFallbackVQ_vs_SameCollNoVQ6`**: `SlotAligned_v72_ZeroFallback_VQ` beats `NoVQ_v71_lam6.0_FullNoVQ` on `In-Dist AET` (`mean_diff > 0`, Holm `p <= 0.05`) with `Raw All-Met` non-inferiority (`ci95_low >= -0.010`) and `Override <= 1.0%`.
2. **`F2_ConfClean_vs_LGQP_QMIX_2Tier_Adapt`**: `SlotAligned_v72_ZeroFallback_VQ` beats `10`-seed `LGQP_QMIX_2Tier_Adapt` (`n_seeds_b = 10`) on `In-Dist AET` (`mean_diff > 0`, Holm `p <= 0.05`) with `In-Dist All-Met` non-inferiority (`ci95_low >= -0.010`).
3. **`F3_ConfClean_vs_Becker2025_HybridCG_Nominal`**: `SlotAligned_v72_ZeroFallback_VQ` beats `10`-seed-calibrated `Becker2025_HybridCG_DynResidual` (`n_seeds_b = 10`) on `In-Dist AET` (`mean_diff > 0`, Holm `p <= 0.05`) with `In-Dist All-Met` non-inferiority (`ci95_low >= -0.010`).
4. **`F4_ParityVerified_Cpp17Stack_VQ_vs_SameCollNoVQ6`**: Inside parity-verified `indep_nr_tsn_stack_sim_v73` on `CONF_CLEAN64 [1400..1463]`, `SlotAligned_v72_ZeroFallback_VQ` beats `NoVQ_v71_lam6.0` on `cpp_16ue_nom` `AET` (`mean_diff > 0`, Holm `p <= 0.05`) AND `cpp_16ue_nom_raw` `All-Met` (`mean_diff > 0`).

## 3. Mandatory Transparent Side-by-Side Reporting
Historical frozen `CERT16` (`Global Holm 10/12`, `ALL_V7_CONFIRMATORY_PASS = False`), `v7.1 DEV_HELD64` (`IndepEESM 2/3`, `H3 = False`), and `v7.2 HELD_CONF64` (`4/4` + C++17 external-baseline erratum) MUST be reported side-by-side alongside `v7.3 CONF_CLEAN64`.

## 4. Pre-Execution Code & Checkpoint SHA-256 Lock Table

| File | Pre-Execution SHA-256 |
| --- | --- |
| `r20_6g_tsn/std_rl/v7_3_surgical_core.py` | `ed78d3491aea61868679bc003c0462569e26b3913ed9148b3b93940a4861cbad` |
| `r20_6g_tsn/std_rl/v7_3_trainers.py` | `5fbdf573b19c7f38cc79b34211f05e5baba361b64eee449c84d672b6cb57714b` |
| `r20_6g_tsn/std_rl/v7_3_study.py` | `4997b1c1a93f810883524d6171ce412b667a01b30f3c63ac6b7c33183139cc07` |
| `r20_6g_tsn/std_rl/c_kernel/oarc_v5_native_kernel_v73.h` | `68f9ae18d7ac29687eb9fda1cbf7e1182d25941ac286866ba836c40e41777138` |
| `r20_6g_tsn/std_rl/c_kernel/oarc_v5_native_kernel_v73.c` | `66552734f5aedb67159251b989c2099dc5d410dac8843abd21e62323ce41642a` |
| `r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v73.cpp` | `d2e6cf8cd066723a30f64a849549d4ae1ffb64e2dc6ae705e4d7120d5e76c8b9` |
| `r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_lgqp_qmix_2tier_10seeds.json` | `fb6945ebb5d0b7e142087a555f652492221d346a7614bfe8296a40e83d32f23a` |
| `r20_6g_tsn/artifacts/v7_3_maintrack_surgical_closure_20261205/v73_becker2025_hybrid_cg_10seeds.json` | `3718316f9a1bd1ea3e6efc1b85b8484120190edfa1c290b1e76b88d3fbb60dd9` |
| `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_zero_fallback_vq_and_shield_strict10.json` | `75cf456ff955b190f798e3f28af59e03010045975f720a25ecc32839f19108df` |
| `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_lit_zhang2024_lyapppo_10seeds.json` | `b8e9bbe7d34085a6c5fa9bb1a54c12f31008b7746f80e5c146841ffb5ab8357e` |
| `r20_6g_tsn/artifacts/v7_2_maintrack_final_20261204/v72_lit_jointflow2025_train160_tuned.json` | `a11f0fe48d9ae864699dbe1cb1b251b30b5ec558c3bcc4328373db719db689ae` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_flagship_and_2x2_shield_select_bundle.json` | `b6f7ab478de46f9afe1b092b1d6f2264ba72bb0f1ddddaa9669be1e0c35c9e63` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_same_collector_novq_lam6_lam8_10seeds.json` | `727da78fbd2b66cd991661f71bea52fb5504e0b94c30a640aa952e1f760feddf` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_deepmlp_10seeds_complete_bundle.json` | `c0d3141797d4ff42512d64fd5b06df075fec8d724f4a24ff471be24ab08b9753` |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | `d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a` |

## 5. Post-`Suite H` Script Assertion Addendum (Zero Simulation, Threshold, or Checkpoint Changes)

- **Original Pre-Execution Protocol Preserved Verbatim**: `PROTOCOL_V7_3_PRE_EXEC_ORIGINAL.md` (`sha256=91359b70cf0a43cf43c4fc1eff89892f83b235663fb3746925facfc25396fcf8`).
- **All Simulation, C99/C++17, Selector Constraint, & Checkpoint Files**: **0 bytes changed** (`14/14` hashes identical to Section 4; `Suite G` and `Suite H` JSON outputs untouched).
- **Exact Scope of `v7_3_study.py` Update (`21a2223abcc747ad...` -> `4997b1c1a93f8108...`)**: Removed ONLY the hardcoded post-`Suite H` script expectation checking `sel_b == 'External_DeepMLP_10s_VQ'` (which had assumed `DeepMLP` override `< 1%` from `v7.2`'s unmeasured `0.80%` placeholder). Under the **unmodified** pre-registered Profile B constraints (`override_frac <= 0.010`, `eesm_bler20 >= 0.720`), genuinely measured `External_DeepMLP_10s_VQ` exhibited `override_frac = 4.00% > 1.0%` (while attaining `78.75%` EESM-BLER20), whereas `SlotAligned_OARCv5_225p_VQ` (`0.255%` override, `76.56%` EESM-BLER20) satisfied all 7 constraints of both Profile A and Profile B.
