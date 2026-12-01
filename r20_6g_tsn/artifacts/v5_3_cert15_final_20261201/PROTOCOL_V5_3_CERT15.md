# Pre-Registered Final Blind Confirmation Protocol — `v5.3` Hardened Unified Cross-Layer Study (`CERT15 [2704..2767]`, `N = 64`)

> **STATUS**: **LOCKED & APPROVED FOR SINGLE-SHOT EXECUTION** (Explicit User Authorization: `2026-12-01T15:12:11+08:00`).  
> **ZERO `CERT15` EPISODES HAVE BEEN ACCESSED PRIOR TO LOCKING.** This locked protocol governs the **single-shot, zero-cache-reuse** blind confirmation run (`reuse_v52_dir = None`, `allow_cert = True`) on fresh untouched slice **`CERT15 [2704..2767]` (`N = 64`)**. All outputs will be reported verbatim without post-hoc arm switching, threshold relaxation, or gate modification.

---

## 1. Blind Slice, Guarded CLI & Exact Pre-Execution SHA-256 Lock

- **Blind Slice**: `split = "cert"`, `episodes = tuple(range(2704, 2768))` (`N = 64` untouched episodes; `CERT1..14` consumed `[2000..2703]`), `sub_episodes = tuple(range(2704, 2736))` (`N = 32` for Panel 3 multi-regime TSCAI sweep and Panel 4 config-transfer / PDCCH / load / sensitivity).
- **Full `10 Seeds × 64 Episodes` CF Audit**: Panel 1 nominal counterfactual override audit runs on **ALL `10` seeds × ALL `64` `CERT15` episodes** (`640` episodes/arm) with 2-level clustered 95% CIs and full per-seed `min / median / max / std`.
- **Seeds**: All `10` frozen RL training seeds `(11, 22, 33, 44, 55, 66, 77, 88, 99, 110)` for Panels 1–3 (`5` seeds `(11..55)` for Panel 3 sweep & Panel 4); **1** deterministic run for deterministic rules (`VQDPP_v52_Tuned`, `MLWDF_v52_Tuned`, `VQDPP_v5_r5`, `MLWDF_v5_r5`, `CG_*`, `AsyncOnly_EDF_Ceiling`, `NonCausal_1Batch_GreedyRef`), explicitly tagged `[det]` (`s / 192`).
- **Zero Retraining & Zero Cache Reuse**:
  - `reuse_v52_dir = None` is hard-enforced in `--final-cert15` mode (`reused_v52_dev_cache_sha256 = {}`).
  - Zero edits to any of the **`113/113`** prior locks (`96` prior frozen `v4..v4.6` + `P2 CERT14` locks, plus `17` `v5.2` DEV archive locks).
- **Exact Guarded Execution Command**:
  ```bash
  python -m r20_6g_tsn.std_rl.v5_3_unified_study \
    --final-cert15 \
    --confirm-locked-protocol r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/PROTOCOL_V5_3_CERT15.md \
    --i-accept-single-shot-cert15 \
    --workers 14
  ```
- **Pre-Execution Cryptographic Locks (Verified Bit-Exact by `verify_cert15_preflight_guard`)**:

| Locked Pre-Execution Artifact | Verified SHA-256 |
|---|---|
| `r20_6g_tsn/std_rl/oarc_v4_crosslayer.py` | `fcfddee7f8b2dade251acd71c6aaabc64aa99822da7bc5d1942faea206c3c374` |
| `r20_6g_tsn/std_rl/v5_1_unified_dev64_study.py` | `d7f7dd6f6f06b8c443057a95a44ca1b2ed653450aa238272989db84a926d0c02` |
| `r20_6g_tsn/std_rl/v5_3_train_asym_novq.py` | `fde6bbbf909605272fc9a278e984651bf6c6be187d13f6b3fb31fabf204686bc` |
| `r20_6g_tsn/std_rl/v5_3_unified_study.py` | `0f3181d653f68ee159eef86b42e436711eb86fd71fbb7704427af54b5501daec` |
| `r20_6g_tsn/tests/test_v5_oarc_v4_crosslayer.py` | `4126a882ca6e45f568124cb98ef23c1cc81776056653388d8090906a6cad539c` |
| `r20_6g_tsn/tests/test_v5_3_hardening.py` | `98c09b2e4647b8c497dd6fa916a2de0894a88de5d9bb84856a3857fe1caa3265` |
| `r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json` | `2636c619e2eaae0942f3977edb4cc6945a013c484b7f99d25a9381c5f1ad69c5` |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | `d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a` |
| `r20_6g_tsn/artifacts/v46_exact_credit_cppo_20261128/v46_ec_cppo_trained_bundle.json` | `c38bbf105c9881068f167e42ee30a79e217a4b1f2c2ee8bc33c644fc59afb436` |
| `r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json` | `cc8ab6f17dae9759e42bdf29fb8120ba7a9ebd724170c1076a9a524daf07b527` |
| `r20_6g_tsn/artifacts/hetero_vq_v4_stage_c8_final_freeze_20261127/c8_train120_tuned_rules.json` | `b308a85dedf2fc7026ed261b2346e8713f172d5a0e2c42209387869289c8ed08` |
| `r20_6g_tsn/artifacts/v5_1_unified_dev64_20261130/v52_oarc_v4_train120_tuned_rules.json` | `4be523689c239c7d1fa15a4c701b7df4ecdfdecea1f4228a89513f40e2e383cb` |

---

## 2. Primary Arm Selection & Two-Sided Zero-Confound VQ Ablation Design

- **Primary Arm (`Asym_v5_r5`) + Pareto Partner (`RD_v5_r5`)**:
  - `Asym_v5_r5` (`AsymCredit-CPPO` + `OARC-v4`) is locked as the primary balanced arm (clean zero-staleness attribution, matched `Shield-in-the-Loop` decoupling pair in `p1_b1`).
  - `RD_v5_r5` is reported alongside as the conservative / low-override Pareto operating point (`13.57%` batch override, `93.54%` 3-Stress, `71.01%` AET on `DEV64`); NO single-arm dominance is claimed.
  - Archival `V46_VQ_v5_r5` is NOT promoted to primary arm (documented cross-cycle `_prot_skip_hist` staleness bug in `cppo_exact_credit_v46r2.py`; on full `10×64` `DEV64` CF audit, its batch override is `53.73%` vs `Asym` `55.55%`, diff `-1.83 pp [-31.48, +27.34]`, `p = 0.9220`).
- **Two-Sided Zero-Confound VQ Ablation (Closes `P0-2` Cleanly)**:
  1. **Primary Same-PID Single-Switch Ablation (`Asym_v5_r5` vs `Asym_NoVQ_SamePID_v5_r5`)**: Identical `AsymCredit` collector, identical `V46_EC_CPPO_VQ_CFG` PID (`lam_max=2.2`), identical non-buffered targets, identical 10 seeds & 960 eps; differs ONLY in `use_vq=False` (`_buf_q == 0` in actor, critic, cost, and deployment `OARC-LA`). On `DEV64`, removing VQ under identical mild PID collapses autonomous `Raw All-Met` (`-27.81 pp`), discrete `3-Stress` (`-7.19 pp`), and continuous-PHY `m0 SINR-OLLA` (`-39.69 pp`, all Holm `<= 0.0225`), while also trailing slightly on AET (`-1.95 pp`).
  2. **Secondary Aggressive-PID NoVQ Anchor (`Asym_v5_r5` vs `V46_NoVQ_AggPID_v5_r5`)**: Explicitly labeled `AggPID` (`lam_max=18.0` + buffered targets). Shows that forcing `NoVQ` to recover nominal safety via an `8×` harsher Lagrangian ceiling destroys `AET` (`-9.15 pp`) and STILL fails `m0 SINR-OLLA` (`-26.09 pp`, both `Holm < 2.5e-3`).

---

## 3. Explicit 4-Unit Statistical Protocol & Gate Migration Ledger

- **4-Unit Reporting (`P1-5`)**: Every protection table reports (1) Episode-clustered rollout mean `All-Met%` (`0 slips; boot deg.` when zero slips occur — never a degenerate `[100, 100]` CI), (2) Strict base-episode all-pass `k/64` + exact one-sided 95% Clopper–Pearson lower bound (`CP95 >= 95.4%` at `64/64` — explicitly NOT a `99.5%` population guarantee), (3) Rollout slips `s/M` (`[det]` for 1-seed rules), and (4) Message-level timely rates (`CPT%`, `PVI%`, `AET%`, `W-UE%`).
- **Honest Reference Naming**: `NonCausal_1Batch_GreedyRef` replaces `NonCausal_Oracle_ProtSLA` (explicitly a non-causal 1-batch `r=2` greedy reference, NOT an SLA-feasible upper bound / Oracle).
- **Gate Migration (`v5 -> v5.3`)**: Cross-arm Frankenstein gates remain abolished; `<= 15%` nominal batch override and `3-Stress vs Linear/Hybrid` remain explicitly downgraded to reported Pareto/parity diagnostics.

### Four Pre-Registered Single-Arm Coherent Gates (`CERT15`, Within-Family Holm `FWER <= 0.05`, `4,000` 2-Level Clustered Resamples)
1. **`Gate_V53_SingleArm_Core` (Strictly `Asym_v5_r5`)**:
   - In-Dist rollout-mean `All-Met >= 99.5%` (point screening; 4 units reported verbatim);
   - In-Dist `AET` beats ALL FIVE equal-frontend / standard baselines (`LinearIdx_v5_r5`, `HybridSlack_v5_r5`, `VQDPP_v52_Tuned`, `MLWDF_v52_Tuned`, `CG_Type1_PF`, `Holm <= 0.05`);
   - `3-Stress` beats `Asym_v5_Static_r5` (`DynV`) AND `Shield_v5_r5` (decoupling) (`Holm <= 0.05`);
   - `Worst-Stress` `>= 85.0%`;
   - Raw No-BBF `Asym_v5_Raw` beats `Shield_v5_Raw` by `>= +25.0 pp` (`Holm <= 0.05`).
2. **`Gate_V53_Component_Ablations` (`Same-PID VQ` + `AggPID Ref` + `Credit` + `Relaxation`)**:
   - Primary Same-PID VQ ablation (`Asym_v5_r5` vs `Asym_NoVQ_SamePID_v5_r5`) confirms Holm-significant gain (`Holm <= 0.05`; pre-registered primary expectation on `DEV64`: `RawMet`, `m0 SINR-OLLA`, and `3-Stress`);
   - Secondary AggPID NoVQ reference (`Asym_v5_r5` vs `V46_NoVQ_AggPID_v5_r5`) confirms Holm-significant gains on In-Dist `AET` AND `m0 SINR-OLLA` (`Holm <= 0.05`);
   - Exact credit ablation (`Asym_v5_r5` vs `Naive_Matched_v5_r5`) confirms Holm-significant In-Dist `AET` gain (`Holm <= 0.05`);
   - Intervention relaxation trade-off (`Asym_v5_r5` vs `Asym_v5_SlackRetry`) confirms Holm-significant `BLER20` cushion (`Holm <= 0.05`).
3. **`Gate_V53_PHY_CrossLayer` (Strictly `Asym_v5_r5`)**:
   - `m0 SINR-Nom All-Met >= 95.0%`, zero `DynV` `Met` tax (`NoLA >= Static_NoLA - 0.5 pp`), `m0 SINR-OLLA All-Met >= 80.0%` (framed as mechanism efficacy, NOT 99.5% deployment safety);
   - All `8/8` within-family Holm tests pass.
4. **`Gate_V53_TSCAI_MultiRegime` (Strictly `Asym_v5_r5`)**:
   - `+4.15 ms` (`N=64`) `>= 90.0%`, `+6.0 ms` (`N=32`) `>= 90.0%`, `+4.15±0.5 ms Recover` (`N=32`) `>= 90.0%`;
   - Strictly `0` false triggers on `nominal_inf` (`10×64`), `Burst`, `-2.0 ms`, and `+2.0 ms`;
   - All `6/6` within-family Holm tests pass.

---

## 4. Outputs & Post-Run Freeze Artifact List (`CERT15`)
All outputs are written strictly to `r20_6g_tsn/artifacts/v5_3_cert15_final_20261201/`:
1. `PROTOCOL_V5_3_CERT15.md` (this locked final protocol)
2. `v53_panel1_main_ablations_cert.json` (incl. full `10×64` CF audit)
3. `v53_panel2_phy_cert.json`
4. `v53_panel3_nonbler_tscai_cert.json`
5. `v53_panel4_extval_pdcch_sens_cert.json`
6. `summary_v53_cert.json`
7. `REPORT_V53_CERT.md`
8. `V53_CERT_SHA256_LOCK.json` (`reused_v52_dev_cache_sha256 = {}`)
