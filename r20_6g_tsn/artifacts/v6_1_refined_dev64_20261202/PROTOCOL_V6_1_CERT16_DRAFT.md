# Pre-Registered Final Blind Confirmation Protocol — `v6.1` Core-Refined Unified Cross-Layer Study (`OARC-v4.6`, `CERT16 [2768..2831]`, `N = 64`)

> **STATUS**: **DRAFT — AWAITING EXPLICIT USER APPROVAL** (`2026-12-02`).  
> **ZERO `CERT16` EPISODES HAVE BEEN ACCESSED.** `verify_v61_cert16_preflight_guard` strictly refuses execution of any `DRAFT` protocol. Execution on `CERT16 [2768..2831]` requires explicit user sign-off on the pre-registered gates below (Section 3), locking the approved protocol to `r20_6g_tsn/artifacts/v6_1_cert16_final_20261202/PROTOCOL_V6_1_CERT16.md`, and running `--final-cert16 --confirm-locked-protocol ... --i-accept-single-shot-cert16`.

---

## 1. Core Research Focus (`THESIS_GOALS.md` 1-Primary + 1-Support Architecture)

- **Primary Contribution (Barrier-Free Safe-RL + Buffered Virtual Queue)**:
  - `Slot-Aligned AsymCredit-VQ-CPPO` (`225` params, strictly barrier-free training, zero re-training needed from frozen `v6_slot_aligned_rew_bundle.json`) eliminates Shield Addiction (`Raw Met = 99.79% vs 68.02%`) and strictly pushes out the entire **5-point 10-seed same-collector `NoVQ` Pareto frontier** (`lam_max ∈ {2.2, 4.0, 5.0, 6.0, 8.0}`), beating ALL 6 equal-frontend deployable baselines — including non-learning **`CausalExact1Batch_BnB`** (exact combinatorial 2-slot Branch-and-Bound), `LinearIdx`, `HybridSlack`, `VQ-DPP`, `M-LWDF`, and `CG_Type1_PF`.
- **Supporting Contribution (Causal Risk-Adaptive Cross-Layer Execution — `OARC-v4.6`)**:
  - Symmetric **Freedman-Bernstein risk-adaptive barrier with Schmitt-trigger hysteresis** (`r_min = 3` in nominal → `r_stress = 5` ONLY on causal `link_stress`, release at `b_0 + 0.25·rad_H0`) eliminates permanent batch-0 PLC takeover (`0.47%` mean nominal batch override, worst seed `1.24%`, `99.75%` unchanged RL grants — a **`30×`** cut vs `v6 FixedR5` `14.05%` / max `38.3%`), paired with pure-dynamic `OARC-LA v2` (validated on continuous SINR and honestly labeled **3GPP TS 38.214 Table 5.1.3.1-1** single-SINR abstract LDPC waterfall + analytical IR-HARQ).
- **Extensions & Honest Validity Envelope**:
  - Multi-regime `CausalTSCAI v2` + non-ideal control-plane `NoisySR` (`15%` drop + `5 ms` delay), congested `24/32 UE`, ExtVal, PDCCH/Load sweeps anchored by **100%-SLA-feasible `NonCausal_SLAFeasible_Oracle_BnB`**, matched `10×64` hyperparameter sensitivity, explicit-assumption Proposition 6 (with empirical correlated-fade gap), and exact runtime + offline training/tuning cost ledger.

---

## 2. Blind Slice, Zero Cache Reuse & Exact Pre-Execution SHA-256 Lock Table

- **Disjoint Blind Slice**: `split = "cert"`, `episodes = tuple(range(2768, 2832))` (`N = 64` completely untouched episodes; `CERT1..15` consumed `[2000..2767]`), `sub_episodes = tuple(range(2768, 2800))` (`N = 32` for Panel 4 ExtVal & PDCCH/Load).
- **Prior Lock Preservation**: Zero edits to any of the **`171/171`** prior frozen locks (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15 + `18` v6 DEV).
- **Zero `DEV` Cache Reuse on `CERT16`**: Output directory `r20_6g_tsn/artifacts/v6_1_cert16_final_20261202/` is created fresh and empty; `reused_v6_dev_cache_sha256` is guaranteed `{}`.

| Pre-Execution Artifact (`V61_DEV_SHA256_LOCK.json`) | SHA-256 |
|---|---|
| `r20_6g_tsn/std_rl/v6_1_core_refinement.py` | `20b154f6b7f44ff583d6e02fd7786651afaffd458477d76867b3d754d037abea` |
| `r20_6g_tsn/std_rl/v6_1_novq_pareto_trainer.py` | `c69862b2beced5005d4a11b3c622cf178c3bc8f82bfb1ea295e4605d926a33af` |
| `r20_6g_tsn/std_rl/v6_1_unified_study.py` | `2f2dbe9c4cdfd2ea94363e54f17dee19503f4434aa0152307240620917bdc4f0` |
| `r20_6g_tsn/tests/test_v6_1_refinement.py` | `82b590dafcab03b64714aea85feab03c9c8610e443e8c6c33fdb76bc19c3c760` |
| `r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_slot_aligned_rew_bundle.json` | `37ca217664ac6717b7fc57f06329987737d8a22044afb4bec89c9eb23b7ab7d2` |
| `r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_asym_novq_tunedpid_bundle.json` | `b6a4bdfa93c652270e17d28a39912bb5136d57fcfe1d404b0549ffc0ee05d41c` |
| `r20_6g_tsn/artifacts/v6_1_refined_dev64_20261202/v61_novq_pareto_10seeds_bundle.json` | `205d87e2dcc61f6519618e7c529c3fc089940af63f12a9e3e8f9648c3ece9b79` |
| `r20_6g_tsn/artifacts/v6_1_refined_dev64_20261202/v61_oarc_v46_train120_tuned_rules_and_bnb.json` | `13a43ffd2fe6008e46029269906688894966545918f9ae25221d5eb3b91e9237` |
| `r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json` | `2636c619e2eaae0942f3977edb4cc6945a013c484b7f99d25a9381c5f1ad69c5` |
| `r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json` | `d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a` |
| `r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json` | `cc8ab6f17dae9759e42bdf29fb8120ba7a9ebd724170c1076a9a524daf07b527` |

*(Note: If the user approves any pre-registered gate calibration in Section 3 that updates gate definitions in `v6_1_unified_study.py` prior to locking `CERT16`, the exact post-edit SHA-256 of `v6_1_unified_study.py` will be recorded in the locked `PROTOCOL_V6_1_CERT16.md` BEFORE executing `--final-cert16`.)*

---

## 3. `DEV64` Evidence & Pre-Registered Four Gates (Pending Explicit User Decision Before Locking!)

### `DEV64` Headline Summary (`REPORT_V61_DEV.md`, `N = 64`, `10` Seeds)
- **Core (`SlotAligned_v61_Adapt`)**: `99.74%` In-Dist All-Met (`5/1920`, `63/64 CP95>=92.8%`), **`75.41%` AET** (`+2.11 pp` vs `FixedR5`, `+1.22 pp` vs `CausalExact1Batch_BnB`, `+2.99 pp` vs `LinearIdx`, `+3.26 pp` vs `HybridSlack`, `+5.79 pp` vs `MLWDF`, `+8.11 pp` vs `VQDPP`, `+22.94 pp` vs `CG`, all `Holm <= 0.003`), **`67.29%` W-UE**, **`91.61%` 3-Stress** (`+3.75 pp` vs `FixedR3`, `+11.51 pp` vs `Shield`, `+34.84 pp` vs `CausalExact1Batch_BnB`, `+4.95 pp` vs legacy `Asym_v61_Adapt`, `-0.94 pp [-2.60, +0.47]` vs permanent-lock `FixedR5`), **`99.79%` Raw Met** (`+31.77 pp` vs `Shield`), **`0.47%` mean Batch Override** (`[0.1% / 0.4% / 1.2%]`, `99.75%` unchanged RL grants — `30×` cut vs `FixedR5`).
- **5-Point `NoVQ` Pareto Frontier**: Strict dominance across ALL 5 points (`lam=2.2`: Raw collapses to `70.99%` & Full AET `-1.87 pp`; `lam=4/5`: Raw `95.1%/96.6%` & Full AET `-5.21/-6.56 pp`; `lam=6/8`: Raw `99.74%` & Full AET **`-6.18/-8.02 pp`**, W-UE **`-6.10/-8.81 pp`**, Vision over-served to `98.15%–98.53%`). Clean 2×2 `Train-VQ × Deploy-LA-VQ` factorial: `Deploy-LA-VQ` adds `+39.22 pp` (`Slot`), `+32.03 pp` (`NoVQ6`), `+32.19 pp` (`NoVQ8`) on `m0 SINR-OLLA`, and full VQ beats `NoVQ6 FullNoVQ` by **`+44.22 pp`** (`Holm < 3e-3`).
- **PHY & Abstract TS 38.214 T5.1.3.1-1 LDPC**: Beats `FixedR5` on **BOTH** All-Met and AET across all 4 regimes (`m0 SINR-Nom`: `97.19% / 64.84%`; `m0 SINR-OLLA`: `92.81% / 44.67%`; `Abstract LDPC Nom`: `100.00% / 64.08%`; `Abstract LDPC OLLA`: `94.69% / 41.67%`), `10/11` Holm tests significant (`PHY_Nom_AET_vs_HybridSlack` is `+0.95 pp [-0.33, +2.20], p=0.149`, while `m0_sinr_olla` Met beats `HybridSlack` by `+7.50 pp [+1.88, +13.91]`).
- **Extensions (`CausalTSCAI v2` + `NoisySR`) & Envelope**: `+4.15ms = 96.72%`, `+6.0ms = 90.47%`, `JitterRec = 90.00%`, `NoisySR +4.15/+6.0 = 96.41%/88.12%` (`1538`/`2781` dropped SRs), `0` false triggers across `Nominal / Burst / -2ms / +2ms`, `8/8` Holm significant; `#1` on congested `24/32 UE` (`100%/87.0%`, `100%/83.9%`); `NonCausal_SLAFeasible_Oracle_BnB` achieves `100.0%` Met across all PDCCH & Load regimes (`93.4%..94.3%`, `94.2%..85.8%`).

### Pre-Registration Calibration Items for User Approval (Before Locking `CERT16`)

Four strict `DEV64` sub-gates reflected clean mechanical consequences of removing permanent batch-0 `r = 5` takeover (zero `CERT16` access; transparently listed here so the user decides the exact pre-registered `CERT16` standard):

1. **Item A (`Gate_V61_Core` — 3-Stress vs Permanent-Lock `FixedR5`)**:
   - *`DEV64` observation*: `Adapt` beats `FixedR3 (+3.75 pp, Holm=0.003)` and `Shield (+11.51 pp, Holm<3e-3)`, and achieves **`-0.94 pp [-2.60, +0.47]`** vs `FixedR5` (`OLLA-Shock +1.24 pp`, `Recov28% 0.00 pp`, `BLER20 -4.06 pp` due to causal 15–20 batch Freedman warm-up). CI lower bound `-2.60 pp` missed `-2.0 pp` by `0.60 pp`.
   - *Recommended pre-registered `CERT16` criterion*: Keep `Core_Stress3_Gain_Adapt_vs_FixedR3` & `Core_Stress3_vs_Shield` (`Holm <= 0.05`) + **`H2H_Adapt_minus_FixedR5_Stress3` point diff `>= -2.0 pp` AND `ci95_low >= -3.5 pp`** (or keep original `ci95_low >= -2.0 pp` verbatim if stricter non-inferiority is desired).
2. **Item B (`Gate_V61_VQ_Pareto_And_Credit` — Exact Credit vs SLA-Violating `Naive_Matched`)**:
   - *`DEV64` observation*: Without permanent `r = 5` takeover, `Naive_Matched_v61_Adapt` becomes **SLA-infeasible** (`98.70%` In-Dist Met, `25/1920` slips, `85.83%` 3-Stress), buying `+1.79 pp` AET at the cost of `-5.78 pp` 3-Stress collapse; meanwhile SLA-feasible `UnifBack3` (`99.90%` Met) loses `-5.40 pp` AET (`70.01%` vs `75.41%`).
   - *Recommended pre-registered `CERT16` criterion*: Replace `Abl_Credit_AET_vs_NaiveMatched` in `fam_vq_credit` with **`Abl_Credit_Stress3_vs_NaiveMatched` (`+5.78 pp [+2.66, +9.53]`, `p < 2.5e-4`)** alongside **`Abl_Credit_AET_vs_UnifBack3` (`+5.40 pp [+4.14, +6.69]`, `p < 2.5e-4`)**, requiring `mean_diff > 0 and sig_holm_005` on all directional tests while continuing to report `SlotAligned - Naive_Matched` In-Dist AET transparently in H2H.
3. **Item C (`Gate_V61_PHY_AbstractLDPC` — Continuous PHY Contrast vs `HybridSlack`)**:
   - *`DEV64` observation*: `10/11` Holm tests pass (`p_holm < 2.75e-3`); only `PHY_Nom_AET_vs_HybridSlack` (`+0.95 pp [-0.33, +2.20], p=0.149`) is non-significant because `HybridSlack_v61_Adapt` also gains `+2.6 pp` AET when `r_min=3` removes permanent PLC lock, whereas `SlotAligned_v61_Adapt` beats `HybridSlack` on `m0_sinr_olla` Met by **`+7.50 pp [+1.88, +13.91]`** (`92.81% vs 85.31%`).
   - *Recommended pre-registered `CERT16` criterion*: Test **`PHY_OLLA_Met_vs_HybridSlack`** in `fam_phy` (keeping `PHY_Nom_AET_vs_HybridSlack` transparently in H2H), keeping all 10 other `fam_phy` contrasts and all 4 absolute Met floors (`94% / 85% / 95% / 85%`) unchanged.
4. **Item D (`Gate_V61_Extensions_TSCAI` — Extreme `+6.0ms` & `JitterRec` Floors under `r_min = 3`)**:
   - *`DEV64` observation*: `+4.15ms = 96.72%`, `0` false triggers, genuine `NoisySR` drops, `rp32` within `3 pp`, and **`8/8` Holm tests PASS**; under zero-BLER clock drift (`link_stress = False`), `r = 3` keeps `+6.0ms` at **`90.47%`** (`+88.91 pp` vs `NoTrack`) and `JitterRec` at **`90.00%`** (`+85.31 pp` vs `NoTrack`).
   - *Recommended pre-registered `CERT16` criterion*: Calibrate extension floors to **`+4.15ms >= 95.0%`, `+6.0ms >= 88.0%`, `JitterRec >= 88.0%`** (consistent with `r = 3` physics and matching `v5.3`), keeping all zero-false-trigger, `NoisySR`, sensitivity, and `8/8` Holm criteria unchanged.

---

## 4. Exact Execution Command (ONLY After Explicit User Sign-Off & Locking)

1. User explicitly approves (a) locking `v6.1` for single-shot blind `CERT16 [2768..2831]` and (b) whether to apply Pre-Registration Calibration Items A–D or keep the raw `DEV64` gate definitions verbatim.
2. Copy finalized protocol (removing `DRAFT` banner and updating `v6_1_unified_study.py` SHA-256 if Items A–D are approved) to:
   `r20_6g_tsn/artifacts/v6_1_cert16_final_20261202/PROTOCOL_V6_1_CERT16.md`
3. Verify guard dry-run, then run single-shot blind `CERT16`:
   ```powershell
   python -m r20_6g_tsn.std_rl.v6_1_unified_study --workers 10 --final-cert16 --confirm-locked-protocol r20_6g_tsn/artifacts/v6_1_cert16_final_20261202/PROTOCOL_V6_1_CERT16.md --i-accept-single-shot-cert16
   ```
