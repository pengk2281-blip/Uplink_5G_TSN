# Pre-Registered Protocol: `v7.1` Independent Frequency-Selective EESM + LDPC CB-Segmented External Validation

- **Status**: **LOCKED PRE-EXECUTION** (`2026-12-04T00:43:46.984281+00:00`)
- **Prior Frozen Locks Verified Intact**: `227/227` (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16)
- **Frozen `CERT16 [2768..2831]` Policy**: **STRICTLY ZERO ACCESS (`allow_cert=False` enforced)**
- **Evaluation Slice**: Virgin held-out `DEV_HELD64 = [1200..1263]` (`N = 64` episodes, `split="dev"`, verified zero prior references across the entire repository)
- **Seeds**: Full `10` seeds `(11, 22, 33, 44, 55, 66, 77, 88, 99, 110)` for ALL learning arms (`SlotAligned_v7`, same-collector `NoVQ_v71_lam6/8`, legacy `NoVQ_lam6`, `Shield_RawSel_v7`, `FixedPLCPrio_LearnedRes`, `LinearIdx_v7`, `External_DeepMLP_LagPPO_VQ/NoVQ60`, and independent `Ext_RawState_LagPPO`)
- **Bootstrap**: Episode-clustered paired bootstrap (`B = 10,000`, `seed = 20261204 + offset`)
- **Engineering Note**: `v7_1_core_and_eesm.py`, `v7_1_trainers.py`, all frozen checkpoint/rule SHA-256s, the `DEV_HELD64` slice, and all `m = 3` hypotheses/margins are 100% unchanged from initial lock; `v7_1_study.py` was updated prior to any `v7_1_suiteB_indep_eesm_devheld64.json` write solely to use `_apply_holm_inplace` output key `sig_holm_005` and bit-exact `OARCv5FastInferencePolicy` dispatch.

## 1. Independent Physical-Layer Realism Model (`IndepEESMFreqSelNRChannel`)
Constructed independently from the training simulator's flat-10%-BLER channel and `v7` Panel-2's single-SINR logistic model:
1. `N_sb = 6` correlated multipath subbands across `51` PRBs (`sigma_mp = 3.0 dB`, 3-tap frequency correlation + `rho_sh = 0.92` shadowing);
2. Modulation-specific EESM effective SINR compression (`beta_QPSK = 1.52`, `beta_16QAM = 4.35`, `beta_64QAM = 11.80`) over exact allocated PRB-subband overlaps;
3. 3GPP TS 38.212 LDPC Base Graph 2 code-block segmentation `C = ceil((8*TBS + 24)/3840)` with Gaussian `0.5 * erfc(...)` CB-BLER, short-packet finite-blocklength dispersion penalty, and `TB-BLER = 1 - (1 - CB-BLER)^C`;
4. 4-bit quantized noisy CQI (`sigma_cqi = 1.0 dB`, `1.5 dB` steps), `0.82`-efficiency IR-HARQ, and strict `fb_pub_ns < cut_ns` OLLA (`DEFAULT_EESM_CAL_OFFSET_DB = 0.25` calibrated solely on `TRAIN [0..7]`).

## 2. Pre-Registered Regimes (`7` Protected/Deployable Regimes + `1` Unshielded Autonomy Regime)
- `eesm_nom` (Nominal 16 UE, `min_mcs=0`), `eesm_nom_raw` (Unshielded Raw execution), `eesm_olla_shock` (`-1.0 dB` + `+2.5 dB` initial OLLA bias, slow `0.18 dB` step), `eesm_bler20` (`-3.0 dB` severe industrial blockage, ~20% initial BLER), `eesm_m5_nom` (legacy `min_mcs=5` stress), `eesm_pdcch_3dci` (tightened `3 DCI/batch` CCE contention), `eesm_congested_32ue` (fixed `51 PRB / 4 DCI` with `32 UEs`), and `eesm_multicell_ici` (2-neighbor-cell bursty subband ICI).

## 3. Compact Pre-Registered Confirmatory Family (`m = 3`, Holm-Bonferroni `FWER <= 0.05`)
Margins (`-1.0 pp` Raw SLA tolerance = `< 1` episode per `100`; `-2.0 pp` AET industrial non-inferiority margin) are fixed from engineering tolerances BEFORE any `DEV_HELD64` execution:
1. **`H1_IndepPHY_VQ_AET_and_RawNonInf`**: On `eesm_nom`, `SlotAligned_v7_Adapt` beats **true same-collector** `NoVQ_v71_lam6.0_FullNoVQ` on `AET` (`mean_diff > 0`, Holm `p <= 0.05`) AND maintains unshielded `eesm_nom_raw` `All-Met` non-inferiority vs `NoVQ_v71_lam6.0_Raw` within `-1.0 pp` (`ci95_low >= -0.010`).
2. **`H2_IndepPHY_vs_Linear_StressGain_and_AETNonInf`**: Across `IndepEESM` severe channel stress (paired mean of `eesm_olla_shock` and `eesm_bler20` `All-Met`), `SlotAligned_v7_Adapt` significantly outperforms `LinearIdx_v7_Adapt` (`mean_diff > 0`, Holm `p <= 0.05`) while maintaining `eesm_nom` `AET` within `-2.0 pp` (`mean_diff >= -0.020`).
3. **`H3_IndepPHY_NoShield_vs_Shield_RawAutonomy`**: Under unshielded `eesm_nom_raw`, `SlotAligned_v7_Raw` (`NoShield x RawSel`) significantly outperforms `Shield_RawSel_v7_Raw` (`Shield x RawSel`) on `All-Met` (`mean_diff > 0`, Holm `p <= 0.05`).

## 4. Cryptographic SHA-256 Lock Table (Verified Pre-Execution)
| File | SHA-256 |
| --- | --- |
| `r20_6g_tsn/std_rl/v7_1_core_and_eesm.py` | `39d43f257bed8b60dc291f2f3ed6e0a7ba9107de83586bf05996e5d6e3bfae1f` |
| `r20_6g_tsn/std_rl/v7_1_trainers.py` | `ab576b235a97c6300c1644f8ff7ae0c3f181878efd12fb8c5046c2a479504396` |
| `r20_6g_tsn/std_rl/v7_1_study.py` | `de2ee0dfad75bbe5dbe3b26538c3e2abdf7121ebb2425ed2f4d4451fe3b2b4f5` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_flagship_and_2x2_shield_select_bundle.json` | `b6f7ab478de46f9afe1b092b1d6f2264ba72bb0f1ddddaa9669be1e0c35c9e63` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json` | `f1b37cfc7477834bad09d9c63c2cfa713f63c82ee713cfadee3c737454b4a5f5` |
| `r20_6g_tsn/artifacts/v6_1_refined_dev64_20261202/v61_novq_pareto_10seeds_bundle.json` | `205d87e2dcc61f6519618e7c529c3fc089940af63f12a9e3e8f9648c3ece9b79` |
| `r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_asym_novq_tunedpid_bundle.json` | `b6a4bdfa93c652270e17d28a39912bb5136d57fcfe1d404b0549ffc0ee05d41c` |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | `d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_same_collector_novq_lam6_lam8_10seeds.json` | `727da78fbd2b66cd991661f71bea52fb5504e0b94c30a640aa952e1f760feddf` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_deepmlp_10seeds_complete_bundle.json` | `c0d3141797d4ff42512d64fd5b06df075fec8d724f4a24ff471be24ab08b9753` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_ext_rawstate8_lagppo_10seeds.json` | `7318f1e011186f102213f6bab56b82b65b29c633550c10a900bdd274ef0b37d6` |
| `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/v71_ext_rhc_lp_train160_tuned.json` | `66b98ea5c87730b95e5523585eccc21060394165edd12ea1793488c5a264235e` |
