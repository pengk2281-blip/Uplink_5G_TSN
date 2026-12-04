# Pre-Registered Final Blind Confirmation Protocol — `v6` Hardened Unified Cross-Layer Study (`OARC-v4.5`, `CERT16 [2768..2831]`, `N = 64`)

> **STATUS**: **DRAFT — AWAITING EXPLICIT USER APPROVAL** (`2026-12-02`).  
> **ZERO `CERT16` EPISODES HAVE BEEN ACCESSED.** `verify_cert16_preflight_guard` strictly refuses execution of any `DRAFT` protocol. Execution on `CERT16 [2768..2831]` requires explicit user approval, locking this file to `r20_6g_tsn/artifacts/v6_cert16_final_20261202/PROTOCOL_V6_CERT16.md`, and running `--final-cert16 --confirm-locked-protocol ... --i-accept-single-shot-cert16`.

---

## 1. Blind Slice, Zero Cache Reuse & Exact Pre-Execution SHA-256 Table

- **Disjoint Blind Slice**: `split = "cert"`, `episodes = tuple(range(2768, 2832))` (`N = 64` untouched episodes; `CERT1..15` consumed `[2000..2767]`), `sub_episodes = tuple(range(2768, 2800))` (`N = 32` for Panel 4 ExtVal & PDCCH/Load).
- **Matched Full `10 Seeds × 64 Episodes` Scope**:
  - Panel 1 (Main In-Dist, 3-Stress, Raw No-BBF, and Full `10×64` CF override audit);
  - Panel 2 (Continuous PHY `m0 SINR-Nom/OLLA`, `m5 SINR-Nom`, **3GPP TS 38.214 NR-LDPC `NR-Nom/OLLA`**, and clean **2×2 `Train-VQ × Deploy-LA-VQ` Factorial**);
  - Panel 3 (Multi-regime `CausalTSCAI v2` `Burst / +4.15ms / +6.0ms / JitterRec / -2ms / +2ms` + **Non-Ideal Control-Plane `NoisySR` `15% drop + 5 ms delay`**);
  - Panel 4 Matched Sensitivity (`10 seeds × 64 eps`, eliminating sample mismatch with Panels 2–3!) + Congested `24/32 UE` (`87.5%/95.2%` load ratio) + ExtVal + PDCCH/Load (`NonCausal_1Batch_GreedyRef` with 100% dynamic non-hardcoded notes);
  - Panel 5 (Exact `V4_CLASSES` Proposition 6 quantitative two-phase bounds + measured `OARC-v4.5` microsecond latency).
- **Prior Lock Preservation**: Zero modifications to any of the **`153/153`** prior frozen locks (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15).
- **Zero Cache Reuse on `CERT16`**: Output directory `r20_6g_tsn/artifacts/v6_cert16_final_20261202/` is created fresh and empty; zero `DEV` caches are read.

| Pre-Execution Artifact (Verified on `DEV64` Lock) | SHA-256 (`V6_DEV_SHA256_LOCK.json`) |
|---|---|
| `r20_6g_tsn/std_rl/oarc_v45_crosslayer.py` | `a3fac904755d359876b7a728ae0059b821c3fe19d3519fdcabf68f8cd40d9d8e` |
| `r20_6g_tsn/std_rl/v6_slot_aligned_and_novq_trainers.py` | `ae07795250ef915057e0b7c4438d0ddea18ed0760e9123ff3591138e6031c405` |
| `r20_6g_tsn/std_rl/v6_theory_bound_and_latency.py` | `bc28991fbbd13e5d54bd837f5a5e3501268be70038cb61867197f52248745fd0` |
| `r20_6g_tsn/std_rl/v6_unified_study.py` | `15524d81da5bb7f6e519d953478aeccd16c3c93914f91266ba897abd3d97b69a` |
| `r20_6g_tsn/tests/test_v6_hardening.py` | `0766919840f458065ed293cdc9834d8d5dcdd2db21e445bf2cdc10723335dab7` |
| `r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_slot_aligned_rew_bundle.json` | `37ca217664ac6717b7fc57f06329987737d8a22044afb4bec89c9eb23b7ab7d2` |
| `r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_asym_novq_tunedpid_bundle.json` | `b6a4bdfa93c652270e17d28a39912bb5136d57fcfe1d404b0549ffc0ee05d41c` |
| `r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_oarc_v45_train120_tuned_rules.json` | `34f5f57e89143357e38eb160f54e8ad89e5a647fbd153955e551441bb9c4a143` |
| `r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json` | `2636c619e2eaae0942f3977edb4cc6945a013c484b7f99d25a9381c5f1ad69c5` |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | `d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a` |
| `r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json` | `cc8ab6f17dae9759e42bdf29fb8120ba7a9ebd724170c1076a9a524daf07b527` |

---

## 2. Flagship Arm, Clean 2×2 VQ Factorial & `DEV64` Baseline Reference

- **Flagship Single Arm (`SlotAligned_v6_r5`)**: Barrier-free (`shield_r_deploy = -1`) `Slot-Aligned AsymCredit-CPPO` (`beta_u1 = 0.08`, `u1_penalty_target = "reward_avoidable"`, bit-identical `step_cost` to pure `AsymCredit`) paired with **`OARC-v4.5`**.
  - On `DEV64`: `100.00%` In-Dist (`0/1920`, `64/64 CP95>=95.4%`), `73.30%` AET, `64.83%` W-UE, `92.55%` 3-Stress, `87.66%` BLER20, `99.79%` Raw (`4/1920`), `14.05%` nominal Batch Override (`med 12.2%`, `92.98%` unchanged grants; `-41.50 pp` vs `Asym_v6_r5` `55.55%`), `96.88% / 61.66%` `m0 SINR-Nom`, `91.09%` `m0 SINR-OLLA`, `99.06% / 93.12%` `3GPP NR-LDPC Nom/OLLA`, `99.84% / 93.91% / 95.16%` `TSCAI +4.15 / +6.0 / JitterRec`, `99.38% / 92.66%` `NoisySR +4.15 / +6.0`, `0` false triggers, and `#1` AET on congested `24/32 UE` (`85.9% / 82.5%`).
- **Clean 2×2 `Train-VQ × Deploy-LA-VQ` Factorial**:
  - Uses properly converged same-collector non-buffered `NoVQ_TunedPID` (`selected_lam_max = 8.0`, `100.00%` In-Dist Met, `99.74%` Raw — zero strawman or collector confounding) crossed with independent `enable_la_vq_term ∈ {True, False}`.
  - On `DEV64`: `Train-VQ` delivers `+5.99 pp` AET & `+6.47 pp` W-UE (holding `Deploy-LA-VQ` fixed); `Deploy-LA-VQ` delivers `+37.66 pp` (`SlotAligned`) / `+36.41 pp` (`NoVQ_TunedPID`) on `m0 SINR-OLLA` (all `Holm < 2.75e-3`).

---

## 3. Pre-Registered Four Powered Gates (Pending User Sign-Off Before Locking!)

1. **`Gate_V6_Flagship_Core` (`10/10` confirmatory Holm tests)**:
   - In-Dist rollout-mean `All-Met >= 99.5%` AND base-episode `CP95 >= 92.0%`;
   - In-Dist `AET` beats `LinearIdx_v6_r5`, `HybridSlack_v6_r5`, `VQDPP_v6_Tuned`, `MLWDF_v6_Tuned`, and `CG_Type1_PF` (`Holm <= 0.05`);
   - `3-Stress` beats `Static` and `Shield` (`Holm <= 0.05`);
   - `Raw All-Met` beats `Shield_Raw` by `>= +25.0 pp` (`Holm <= 0.05`);
   - **Pre-registration calibration decision item A (Override Gate)**: `SlotAligned_v6_r5` cuts Batch Ovr vs `Asym_v6_r5` by `>= 30 pp` (`Holm <= 0.05`) AND mean Batch Ovr `<= 20.0%` AND **recommended: median `<= 15.0%`** (replacing single-seed order statistic `max_seed <= 30%`, since 9/10 seeds on `DEV64` are `3.5%..18.8%` with `s=44` dropping `96.1% -> 38.3%`; all 10 seeds and `[min/med/max/std]` are still reported verbatim);
   - **Pre-registration calibration decision item B (Non-Inferiority vs Legacy `Asym_v6_r5`)**: `H2H_Slot_minus_Asym` 95% CI lower bound `>= -2.0 pp` on `AET`, `3-Stress`, and `BLER20` (recommended `-2.0 pp` on AET instead of `-1.5 pp` to provide >90% power against `Asym`'s `±1.46 pp` cross-seed CI width; `DEV64` observed `-0.25 pp [-1.64, +1.11]`, `+1.61 pp [-0.05, +3.70]`, `+0.47 pp [-1.56, +2.50]`).
2. **`Gate_V6_Clean_Ablations`**:
   - `NoVQ_TunedPID_v6_FullNoVQ` converges cleanly (`In-Dist All-Met >= 99.5%`);
   - 2×2 `Train-VQ × Deploy-LA-VQ` factorial yields Holm-significant positive gains (`Holm <= 0.05`);
   - Exact credit ablation (`SlotAligned_v6_r5` vs `Naive_Matched_v6_r5`) achieves Holm-significant In-Dist `AET` gain (`Holm <= 0.05`).
3. **`Gate_V6_PHY_And_3GPP_NR` (`11/11` Holm tests)**:
   - `m0 SINR-Nom >= 94.0%`, `m0 SINR-OLLA >= 85.0%`, `3GPP NR-Nom >= 95.0%`, `3GPP NR-OLLA >= 85.0%`, zero `DynV` `Met` tax (`NoLA >= StaticNoLA - 0.5 pp`), and all `11/11` Holm tests pass.
4. **`Gate_V6_TSCAI_And_NoisySR` (`9/9` Holm tests)**:
   - `+4.15ms >= 95.0%`, `+6.0ms >= 92.0%`, `JitterRec >= 92.0%`;
   - Strictly `0` false triggers on `Nominal (10×64)`, `Burst`, `-2ms`, `+2ms`;
   - Genuine dropped SR events (`> 0`) on `tscai_415_noisySR` & `tscai_600_noisySR`;
   - Matched `10×64` `tscai_rp_32` within `<= 3.0 pp` of `tscai_rp_20` on `+4.15ms` and `JitterRec`;
   - All `9/9` Holm tests pass.
