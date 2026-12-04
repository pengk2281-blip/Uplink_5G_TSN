# Pre-Registered Final Blind Confirmation Protocol — `v7` Audit-Closed Unified Cross-Layer Study (`OARC-v5`, `CERT16 [2768..2831]`, `N = 64`)

> **STATUS**: **DRAFT — AWAITING EXPLICIT USER APPROVAL** (`2026-12-03`).  
> **ZERO `CERT16` EPISODES HAVE BEEN ACCESSED.** `verify_v7_cert16_preflight_guard` strictly refuses execution of any `DRAFT` protocol, any non-empty output directory, or any SHA-256 mismatch. Execution on `CERT16 [2768..2831]` requires explicit user approval, locking this file verbatim (removing ONLY the `DRAFT` header/filename) to `r20_6g_tsn/artifacts/v7_cert16_final_20261203/PROTOCOL_V7_CERT16.md`, and running `--final-cert16 --confirm-locked-protocol ... --i-accept-single-shot-cert16`.

---

## 1. Zero Post-Hoc Gate Relaxation — Single Study-Wide Confirmatory Standard

Unlike `v6.1`, **`v7 (OARC-v5)` achieved `ALL_V7_CONFIRMATORY_PASS = True` on `DEV64` with ZERO post-hoc threshold relaxations or endpoint swaps.** The exact criteria below are locked verbatim into `v7_unified_study.py` and will be evaluated unmodified on blind `CERT16 [2768..2831]`:

### A. Single Study-Wide Global Holm-Bonferroni Confirmatory Family (`m = 12`, Global `FWER <= 0.05`)
Every one of the `12` directional contrasts must satisfy **`mean_diff > 0` AND `p_holm <= 0.05`** (two-level `seed × episode` clustered paired percentile bootstrap, `4,000` resamples, single Holm step-down across all `12` tests):

| ID | Confirmatory Contrast | `DEV64` Result (95% CI, Global Holm `p`) |
|---|---|---|
| `C01` | `SlotAligned_v7_Adapt` vs `CausalExact1Batch_BnB_v2` In-Dist AET | `+2.68 pp [+1.88, +3.41]`, `p_holm < 3.00e-3` |
| `C02` | `SlotAligned_v7_Adapt` vs `LinearIdx_v7_Adapt` In-Dist AET | `+1.44 pp [+0.51, +2.50]`, `p_holm = 0.0045` |
| `C03` | `SlotAligned_v7_Adapt` vs `HybridSlack_v7_Adapt` In-Dist AET | `+1.71 pp [+0.51, +2.80]`, `p_holm = 0.0100` |
| `C04` | `SlotAligned_v7_Adapt` vs `VQDPP_v7_Tuned` In-Dist AET | `+9.26 pp [+8.25, +10.28]`, `p_holm < 3.00e-3` |
| `C05` | `SlotAligned_v7_Adapt` vs `MLWDF_v7_Tuned` In-Dist AET | `+9.09 pp [+8.22, +9.92]`, `p_holm < 3.00e-3` |
| `C06` | `SlotAligned_v7_Adapt` vs `CG_Type1_PF` In-Dist AET | `+21.39 pp [+20.51, +22.24]`, `p_holm < 3.00e-3` |
| `C07` | `SlotAligned_v7_FixedR5 - SlotAligned_v7_Adapt` Nominal Batch Override Cut | `+7.89 pp [+6.01, +10.11]`, `p_holm < 3.00e-3` |
| `C08` | `SlotAligned_v7_Adapt` vs `SlotAligned_v7_FixedR3` 3-Stress All-Met | `+3.12 pp [+0.89, +5.68]`, `p_holm = 0.0100` |
| `C09` | `NoShield` vs `Shield` (`Same RawSel`, Item 07) Raw All-Met | `+4.01 pp [+1.09, +7.76]`, `p_holm = 0.0030` |
| `C10` | `SlotAligned_v7_Adapt` vs `NoVQ_lam6.0_FullNoVQ` In-Dist AET | `+4.63 pp [+4.02, +5.23]`, `p_holm < 3.00e-3` |
| `C11` | Clean Item-01/09 `m0 SINR-OLLA` Met: `Adapt` vs `NoLAVQ` | `+35.94 pp [+26.09, +46.25]`, `p_holm < 3.00e-3` |
| `C12` | Clean Item-01/09 `Abstract LDPC OLLA` Met: `Adapt` vs `CG_URLLC_OLLA3%` | `+70.31 pp [+59.38, +80.94]`, `p_holm < 3.00e-3` |

### B. Four Pre-Specified Operational Floors (`Op1..Op4`)
- **`Op1` (In-Dist Reliability)**: `In-Dist All-Met >= 99.5%` AND `base-episode CP95 lower >= 92.0%` (`DEV64`: `99.84%`, `63/64 CP95>=92.8%`).
- **`Op2` (True RL Autonomy)**: `Batch Override <= 5.0%`, `Worst-Seed Override <= 10.0%`, AND `Unchanged RL Grants >= 98.0%` (`DEV64`: `0.28%`, max `0.5%`, `99.85%`).
- **`Op3` (Clean Item-01/09 PHY & Abstract LDPC Floors)**: `m0 SINR-Nom >= 94%`, `m0 SINR-OLLA >= 85%`, `Abstract LDPC Nom >= 95%`, `Abstract LDPC OLLA >= 85%` (`DEV64`: `97.03% / 90.94% / 99.22% / 93.75%`).
- **`Op4` (CausalTSCAI v2 + Strict Zero False Triggers)**: `+4.15ms >= 95.0%` AND strictly **`0`** false triggers across `Nominal (10×64)`, `Async Burst`, `-2ms`, and `+2ms` (`DEV64`: `99.53%`, `0 / 0 / 0 / 0`).

### C. Verbatim Exploratory & Diagnostic Reporting (Zero Spin)
All 22 exploratory contrasts (`E01..E22`, including `Adapt vs FixedR5`, `Adapt vs RD`, `Adapt vs Asym`, `Adapt vs FixedPLCPrio_LearnedRes`, `Adapt vs External_DeepMLP_LagPPO_VQ (909p)`, `DeepMLP VQ vs NoVQ6.0`, `Adapt vs NoDeployScoreVQ`, `Adapt vs Naive/UnifBack3`), the complete `2×2 Train-Shield × Val-Select` matrix, the `BLER20` single-UE physical feasibility partition, decoupled `fixed_res_20ue` vs `congested_24/32ue` vs `scale_24/32ue`, `10s/20s` rolling-5s-window & consecutive-miss industrial metrics, honest Proposition 6, CPU-tagged `>500 µs` deadline-miss latency, and separated Training/Eval/Inference wall-clock ledger will be reported verbatim on `CERT16` regardless of direction.

---

## 2. Disjoint Blind Slice, Strict Zero-Cache Empty-Dir Guarantee & Pre-Execution SHA-256 Lock Table

- **Disjoint Blind Slice**: `split = "cert"`, `episodes = tuple(range(2768, 2832))` (`N = 64` untouched episodes; `CERT1..15` consumed `[2000..2767]`), `sub_episodes = tuple(range(2768, 2800))` (`N = 32` for Panel 4 ExtVal & PDCCH/Load; `16` eps for `10s/20s` rolling-window continuous runs).
- **Prior Lock Preservation**: All **`189/189`** prior frozen locks (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15 + `18` v6 DEV + `18` v6.1 DEV) verified bit-for-bit untouched.
- **Zero Cache Reuse & Timestamped Execution Receipt (Item 13)**: Output directory `r20_6g_tsn/artifacts/v7_cert16_final_20261203/` MUST be empty prior to launch (`can_resume = False`, `reused_cache_sha256 = {}`), and writes `V7_CERT16_SHA256_LOCK.json` + `EXECUTION_RECEIPT_CERT16.json` upon completion.

| Pre-Execution Artifact (`V7_DEV_SHA256_LOCK.json`) | SHA-256 |
|---|---|
| `r20_6g_tsn/std_rl/v7_oarc_v5_core.py` | `8cd6fd7f508b3f5e76e3c6e846928513ee28d313749fc89cc570e5bbfe3cd360` |
| `r20_6g_tsn/std_rl/v7_trainers.py` | `895678ac09ecba11176b3ca9b7fa70db38b4b759092ed1514181329bd7da42a1` |
| `r20_6g_tsn/std_rl/v7_unified_study.py` | `1b30c9561f07556f6a70867b92da50c3bd65912b5a0607c17472e3c5ee3cc9d1` |
| `r20_6g_tsn/tests/test_v7_audit_closure.py` | `034662fc95dff18abafde5728c500d85f8e93c45db3cdad5fb8ab3afd6748bcd` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_flagship_and_2x2_shield_select_bundle.json` | `b6f7ab478de46f9afe1b092b1d6f2264ba72bb0f1ddddaa9669be1e0c35c9e63` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_external_deepmlp_lagppo_bundle.json` | `85afab8bcc016ad53d656618952bbb9ce9aed6e20e8cf15f5bf96e8c234fb1c7` |
| `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json` | `f1b37cfc7477834bad09d9c63c2cfa713f63c82ee713cfadee3c737454b4a5f5` |
| `r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_asym_novq_tunedpid_bundle.json` | `b6a4bdfa93c652270e17d28a39912bb5136d57fcfe1d404b0549ffc0ee05d41c` |
| `r20_6g_tsn/artifacts/v6_1_refined_dev64_20261202/v61_novq_pareto_10seeds_bundle.json` | `205d87e2dcc61f6519618e7c529c3fc089940af63f12a9e3e8f9648c3ece9b79` |
| `r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json` | `2636c619e2eaae0942f3977edb4cc6945a013c484b7f99d25a9381c5f1ad69c5` |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | `d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a` |
| `r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json` | `cc8ab6f17dae9759e42bdf29fb8120ba7a9ebd724170c1076a9a524daf07b527` |

---

## 3. Exact Execution Procedure (ONLY After Explicit User Sign-Off)

1. Upon user approval, place the finalized locked protocol (without `DRAFT` filename/banner) in `r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/PROTOCOL_V7_CERT16_LOCKED.md` (keeping `r20_6g_tsn/artifacts/v7_cert16_final_20261203/` strictly empty prior to launch!).
2. Verify cryptographic guard dry-run (`--dry-run-cert16-guard`), then execute single-shot blind `CERT16`:
   ```powershell
   python -m r20_6g_tsn.std_rl.v7_unified_study --workers 10 --final-cert16 --confirm-locked-protocol r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/PROTOCOL_V7_CERT16_LOCKED.md --i-accept-single-shot-cert16
   ```
3. Immediately after `CERT16` completes, generate the updated `v7` publication figure suite, Claim–Evidence audit matrix, read-only verifier script, and clean git commit snapshot.
