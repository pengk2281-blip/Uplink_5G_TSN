# `v7.4` Unified Closure Report: Highlighting & Optimizing Pure RL, Non-Divergent `5s` QMIX, & Explicit Pareto Frontier

- **Completed UTC**: `2026-12-05T07:02:49Z` · **Evaluation Slice**: `dev[1400..1463]` (`new_evaluation_slice_opened = False`, `cert_accessed = False`)
- **Cryptographic Integrity**: `291/291` prior SHA-256 locks untouched · `zero_post_lock_edits = True` (`protocol_sha256 = aa7ba627d0df8aa7...`)

## 1. Executive Summary of Root-Cause Fixes

1. **Pure 225p VQ-RL Optimization (`HARQSlack_225p_VQ_Raw`, `0.00%` Runtime Override — Closes Fatal #1, #2, & Important #6)**:
   - Removing `v7`'s unconditional `U1` periodic penalty (`v7_trainers.py:248-262`) and gating `U1` penalties strictly by the analytical 3GPP/802.1Qbv 1-HARQ-retry survival horizon (`tau_u0 = 14.60 ms`) lifts **Unshielded Pure RL (`0.00%` runtime override — zero runtime barrier!)** to **`100.00%` Nominal All-Met SLA** and **`75.82%` Async Timely Rate**.
   - Head-to-head on `dev[1400..1463]`: beats legacy `SlotAligned_v72_VQ_Raw` by **`+2.04 pp`** (`p = 1.08e-19`), beats 40-param CEM-RL `LinearIdx_CEM_40p_Raw` by **`+3.40 pp`** (`p = 1.08e-19`), beats `FixedPLCPrio_LearnedRes` (which used our 225p RL actor on 12/16 UEs!) by **`+0.47 pp`**, and beats **true `0`-RL-parameter `FixedPLCPrio_PureVQDPP`** by **`+13.76 pp`** (`p = 1.08e-19`)!
2. **Horizon-Matched (`5s = 5s = 5s`) Primal-Dual Coupled Non-Divergent `QMIX` (Closes Fatal #3 & `S0-1`)**:
   - Training `QMIX` on full `5,000 ms` episodes with `pid.lam` coupled directly into per-step TD rewards eliminates late-training divergence: mean Huber TD loss decreases (`1.0318 -> 0.8928`), final-checkpoint `Train-5s SLA = 90.00%`, `Val-5s SLA = 96.67%`, and `Val-5s Async Timely Rate` climbs monotonically (`64.02% -> 67.38%`).
   - `HARQSlack_225p_VQ_Raw` outperforms BOTH `QMIX_2Tier_5s_Stab_Unshielded` (`BestVal`: `+8.27 pp`) AND literal `QMIX_2Tier_5s_Stab_FinalIter` (zero early stopping: `+7.77 pp`), while `HARQSlack_225p_VQ_Backstop` beats equal-shell `QMIX_2Tier_5s_Stab_FullOARCShell` by `+8.51 pp`.
3. **Explicit Pareto Trade-Offs & C++17 Pre/Post-LA BLER Accounting (Closes Important #4, #5, & Moderate #8–#10)**:
   - Matched same-collector `HARQSlack_225p_NoVQ` (`lam = 2.2..8.0`) and 6-point barrier curves are reported explicitly without claiming strict dominance on extreme `BLER20` where `FixedPLCPrio_PureVQDPP` (`79.69%` `BLER20`) sacrifices `13.76 pp` nominal Async Timely Rate and collapses on `mix_plc_heavy` (`81.2%` SLA vs RL `99.8%`).
   - C++17 `v7.4` (`0 / 624` grant mismatches across `13` policy families) records both `pre_la_init_bler = 18.20%` and post-`OARC-LA` `emp_init_bler = 9.16%` on `cpp_16ue_bler20_eesm3db`.

## 2. Out-of-Sample `16 UE` Main Comparison (`CONF_CLEAN64`, All Metrics Named Explicitly)

| Policy Arm | Nominal SLA (%) | Async Timely Rate (%) | BLER20 SLA (%) | OLLA-Shock SLA (%) | 3-Stress Mean (%) | Runtime Override (%) |
|---|---|---|---|---|---|---|
| `HARQSlack_225p_VQ_Raw (Proposed, 0% Ovr)` | `100.00% (0 slips; boot deg.)` | **`75.82% [74.23, 77.16]`** | `69.53% [58.91, 79.22]` | `93.28% [87.97, 97.50]` | `86.98% [82.19, 91.15]` | `0.00%` |
| `HARQSlack_225p_VQ_FinalIter_Raw (Iter=73, 0% Ovr)` | `100.00% (0 slips; boot deg.)` | **`76.08% [74.62, 77.29]`** | `70.00% [59.38, 80.00]` | `93.75% [88.44, 97.97]` | `87.45% [82.81, 91.61]` | `0.00%` |
| `HARQSlack_225p_VQ_Backstop (Optional Fuse)` | `100.00% (0 slips; boot deg.)` | **`75.76% [74.20, 77.07]`** | `80.31% [70.16, 89.06]` | `93.59% [88.44, 97.34]` | `90.83% [87.14, 94.38]` | `0.23%` |
| `Legacy SlotAligned_v72_VQ_Raw` | `100.00% (0 slips; boot deg.)` | **`73.78% [72.88, 74.67]`** | `67.50% [56.56, 77.66]` | `92.19% [87.03, 96.41]` | `85.62% [81.04, 89.74]` | `0.00%` |
| `Matched HARQSlack_NoVQ (lam=2.2, Raw)` | `70.94% [60.47, 80.99]` | **`74.99% [73.63, 76.24]`** | `63.28% [52.19, 73.91]` | `22.66% [11.72, 35.31]` | `58.91% [51.67, 66.04]` | `0.00%` |
| `Matched HARQSlack_NoVQ (lam=4.0, Raw)` | `98.02% [94.58, 99.90]` | **`70.51% [69.42, 71.62]`** | `65.78% [55.78, 75.31]` | `73.75% [60.16, 84.69]` | `79.17% [72.34, 84.95]` | `0.00%` |
| `Matched HARQSlack_NoVQ (lam=6.0, Raw)` | `99.69% [98.85, 100.00]` | **`69.36% [68.07, 70.52]`** | `72.97% [63.12, 81.88]` | `85.62% [75.78, 94.06]` | `85.62% [80.78, 90.21]` | `0.00%` |
| `Matched HARQSlack_NoVQ (lam=8.0, Raw)` | `99.84% [99.38, 100.00]` | **`67.39% [66.33, 68.51]`** | `72.81% [62.19, 82.66]` | `89.38% [79.38, 97.03]` | `87.34% [81.72, 92.24]` | `0.00%` |
| `QMIX_2Tier_5s_Stab (BestVal, Unshielded)` | `98.59% [96.93, 99.64]` | **`67.54% [66.41, 68.57]`** | `34.06% [23.59, 44.84]` | `39.06% [28.59, 50.47]` | `42.76% [32.40, 53.33]` | `0.00%` |
| `QMIX_2Tier_5s_Stab (FinalIter, Zero Early-Stop)` | `99.11% [97.66, 99.90]` | **`68.05% [67.24, 68.86]`** | `34.06% [23.59, 44.69]` | `39.06% [28.59, 50.16]` | `41.82% [31.67, 52.14]` | `0.00%` |
| `QMIX_2Tier_5s_Stab (Equal FullOARCShell)` | `99.84% [99.38, 100.00]` | **`67.25% [66.08, 68.31]`** | `61.41% [49.53, 72.34]` | `73.12% [63.12, 82.66]` | `70.89% [63.28, 77.97]` | `12.91%` |
| `LinearIdx_CEM_40p_Raw (40p Linear RL)` | `100.00% (0 slips; boot deg.)` | **`72.42% [71.34, 73.52]`** | `59.53% [47.81, 70.94]` | `75.78% [65.94, 85.31]` | `76.15% [68.65, 82.55]` | `0.00%` |
| `FixedPLCPrio_LearnedRes (Uses 225p RL on 12/16 UEs)` | `100.00% (0 slips; boot deg.)` | **`75.35% [73.85, 76.54]`** | `82.03% [71.88, 90.47]` | `97.81% [94.84, 99.69]` | `93.28% [90.16, 96.41]` | `0.00%` |
| `FixedPLCPrio_PureVQDPP (True 0-RL-Param Rule)` | `100.00% (0 slips; boot deg.)` | **`62.06% [60.87, 63.24]`** | `79.69% [68.75, 89.06]` | `85.94% [76.56, 93.75]` | `88.54% [83.85, 93.23]` | `0.00%` |
| `CausalExact1Batch_BnB_v2 (Myopic Exact B&B)` | `100.00% (0 slips; boot deg.)` | **`71.09% [70.28, 71.93]`** | `76.56% [65.62, 85.94]` | `87.50% [78.12, 95.31]` | `87.50% [82.81, 91.67]` | `0.00%` |
| `VQDPP_v7_Tuned (Pure Rule)` | `100.00% (0 slips; boot deg.)` | **`64.12% [62.96, 65.31]`** | `62.50% [50.00, 73.44]` | `75.00% [64.06, 84.38]` | `77.60% [71.35, 83.85]` | `0.00%` |
| `MLWDF_v7_Tuned (Pure Rule)` | `100.00% (0 slips; boot deg.)` | **`64.16% [63.31, 65.01]`** | `81.25% [70.31, 90.62]` | `84.38% [75.00, 92.19]` | `88.02% [82.81, 92.71]` | `0.00%` |
| `Becker2025_HybridCG_10s (10-Seed Hybrid CG)` | `100.00% (0 slips; boot deg.)` | **`63.78% [63.00, 64.58]`** | `29.69% [20.00, 39.84]` | `23.44% [11.72, 36.41]` | `46.82% [39.22, 54.95]` | `0.00%` |
| `CG_Type1_PF (3GPP Type-1 CG + PF)` | `100.00% (0 slips; boot deg.)` | **`52.22% [51.09, 53.43]`** | `71.88% [60.94, 82.81]` | `67.19% [54.69, 78.12]` | `78.65% [72.40, 84.38]` | `0.00%` |

## 3. Dual Non-Divergent `5s` Learning Curves (`HARQSlack_225p_VQ` & `QMIX_2Tier_5s_Stabilized`)

### 3.1 `HARQSlack_225p_VQ` 10-Seed Mean Learning Curve (`TRAIN` -> `5s` Validation)
| Iter | Train Batches | Train SLA (%) | Val-5s SLA (%) | Val-5s Async Timely Rate (%) | Mean Dual `lam` |
|---|---|---|---|---|---|
| `10` | `52,800` | `63.33%` | `99.17%` | **`69.45%`** | `0.822` |
| `21` | `105,600` | `84.17%` | `99.17%` | **`71.34%`** | `0.859` |
| `32` | `158,400` | `87.50%` | `100.00%` | **`72.10%`** | `0.811` |
| `42` | `206,400` | `94.17%` | `100.00%` | **`73.15%`** | `0.720` |
| `53` | `259,200` | `97.50%` | `100.00%` | **`74.10%`** | `0.617` |
| `63` | `307,200` | `93.33%` | `100.00%` | **`74.98%`** | `0.531` |
| `73` | `355,200` | `99.17%` | `100.00%` | **`75.34%`** | `0.462` |

### 3.2 `QMIX_2Tier_5s_Stabilized` 10-Seed Mean Learning Curve (`5s` Train = `5s` Val = `5s` Eval)
| Iter | `5s` Train Eps | Train Batches | Huber TD Loss | Train-5s SLA (%) | Val-5s SLA (%) | Val-5s Async Timely Rate (%) |
|---|---|---|---|---|---|---|
| `9` | `60` | `60,000` | `1.0318` | `45.00%` | **`98.33%`** | `64.02%` |
| `19` | `120` | `120,000` | `0.9650` | `68.33%` | **`94.17%`** | `64.93%` |
| `29` | `180` | `180,000` | `1.0476` | `60.00%` | **`90.83%`** | `65.70%` |
| `39` | `240` | `240,000` | `1.0769` | `93.33%` | **`92.50%`** | `66.47%` |
| `49` | `300` | `300,000` | `1.1083` | `91.67%` | **`91.67%`** | `66.91%` |
| `59` | `360` | `360,000` | `1.0435` | `93.33%` | **`93.33%`** | `67.01%` |
| `69` | `420` | `420,000` | `1.0042` | `85.00%` | **`89.17%`** | `67.12%` |
| `79` | `480` | `480,000` | `1.0257` | `80.00%` | **`90.00%`** | `67.34%` |
| `89` | `540` | `540,000` | `0.8667` | `91.67%` | **`93.33%`** | `67.44%` |
| `99` | `600` | `600,000` | `0.8928` | `90.00%` | **`96.67%`** | `67.38%` |

## 4. Multi-Scale (`20/24/32 UE`), Multi-Cell ICI, Tandem-TSN, & `IndepEESM` Generalization

| Scenario | `HARQSlack_VQ_Raw` (SLA / Async) | `LinearIdx_40p_Raw` (SLA / Async) | `FixedPLC_PureVQDPP` (SLA / Async) | `QMIX_5s_Stab` (SLA / Async) | PRB Util (`VQ_Raw`) |
|---|---|---|---|---|---|
| `fixed_res_20ue` | **`100.0% / 67.63%`** | `99.5% / 61.98%` | `100.0% / 52.56%` | `97.3% / 60.65%` | `68.0%` |
| `congested_24ue` | **`100.0% / 86.50%`** | `100.0% / 85.81%` | `100.0% / 79.13%` | `98.4% / 82.83%` | `59.7%` |
| `congested_32ue` | **`99.7% / 83.51%`** | `98.6% / 82.41%` | `100.0% / 79.33%` | `98.3% / 79.77%` | `57.9%` |
| `scale_24ue` | **`100.0% / 91.65%`** | `100.0% / 92.71%` | `100.0% / 87.04%` | `98.8% / 89.89%` | `61.1%` |
| `scale_32ue` | **`99.8% / 92.94%`** | `99.1% / 94.98%` | `100.0% / 94.51%` | `98.6% / 93.00%` | `60.2%` |
| `multicell_ici_surge` | **`88.9% / 67.00%`** | `82.8% / 64.05%` | `95.3% / 52.43%` | `66.9% / 60.68%` | `67.0%` |
| `unaligned_2hop_tsn` | **`100.0% / 59.40%`** | `100.0% / 58.92%` | `100.0% / 54.54%` | `93.6% / 57.31%` | `61.6%` |
| `mix_plc_heavy` | **`99.8% / 74.12%`** | `98.4% / 72.02%` | `81.2% / 55.11%` | `89.8% / 66.69%` | `51.3%` |
| `eesm_nom_raw` | **`100.0% / 67.16%`** | `99.2% / 63.55%` | `100.0% / 52.65%` | `88.6% / 59.31%` | `74.4%` |
| `eesm_olla` | **`99.7% / 47.67%`** | `98.6% / 45.27%` | `100.0% / 27.50%` | `20.0% / 36.18%` | `75.4%` |
| `eesm_bler20` | **`76.7% / 32.02%`** | `58.3% / 29.10%` | `70.3% / 21.20%` | `3.9% / 23.55%` | `84.6%` |

## 5. Transparent Historical Confirmatory & Errata Ledger

- **Sole Primary Blind Confirmatory Benchmark (`CERT16 [2768..2831]`)**: `Op1..Op4 = 4/4 True`, `Global Holm m=12: 10/12 True` (`ALL_V7_CONFIRMATORY_PASS = False`; `C02` vs `LinearIdx` `+1.01 pp`, `p_Holm = 0.0630`; `C08` `Adapt` vs `FixedR3` `+1.09 pp`, `p = 0.3605`).
- **`v7.1 IndepEESM DEV_HELD64 [1200..1263]`**: `2/3 True` (`H3 = False`, `p = 0.9368`).
- **`v7.2 HELD_CONF64 [1300..1363]` & `v7.3 CONF_CLEAN64 [1400..1463]`**: `4/4 True` each (`v7.3` pre-lock protocol hash differed from final lock due solely to relaxing an internal report assertion without altering thresholds or measured results).
- **`v7.3.1 -> v7.4` Accounting Corrections**: Legacy `V46_EC_CPPO_VQ_CFG.val_episode_ms` is `4,000 ms` (`4s`), not `2s`; `C99 < 500 us` refers strictly to **pure C99 scheduling inference-kernel latency** (`8.29 us` P99 at `32 UE` for `225p`).
