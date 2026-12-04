# v6 Hardened Unified Cross-Layer Study (`OARC-v4.5`, DEV N=64, 10 Seeds)

- **Prior Locks Verified**: `153/153` untouched (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15)
- **CERT Accessed**: `False` | **Elapsed**: `5322.6s`
- **Flagship Training**: Barrier-free `Slot-Aligned AsymCredit` (`beta_u1 = 0.08`, `target = reward_avoidable`, `10` seeds) | **Converged NoVQ**: Same-collector non-buffered `Asym_NoVQ_TunedPID` (`selected_lam_max = 8.0`, `10` seeds)
- **4 Powered Gates**: `Core=False` | `CleanAbl=True` | `PHY+3GPP=True` | `TSCAI+NoisySR=True` | **`ALL_4_V6_GATES_PASS=False`**

## 1. Unified Main In-Distribution, Per-Regime Stress, Worst-Regime & 4-Unit Reliability (`OARC-v4.5`)

| Arm | In-Dist All-Met (95% CI) | Base-Ep Pass (`CP95`) | Rollout Slips | AET (95% CI) | W-UE (95% CI) | 3-Stress (95% CI) | Worst-Stress (Regime) | BLER20 | OLLA-Shock | Recov28%-10s |
|---|---|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 73.30% [72.35, 74.25] | 64.83% [63.50, 66.15] | 92.55% [88.39, 96.30] | 87.66% (`imp_high_bler_20pct`) | 87.66% | 96.88% | 93.12% |
| `Asym_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 73.55% [72.12, 75.04] | 65.01% [63.15, 67.07] | 90.94% [85.94, 95.36] | 87.19% (`imp_high_bler_20pct`) | 87.19% | 95.00% | 90.62% |
| `SlotAligned_v6_r3` | 99.74% [99.06, 100.00] | 63/64 (CP95>=92.8%) | `5/1920` | 75.45% [74.39, 76.52] | 67.35% [66.01, 68.66] | 87.86% [82.92, 92.50] | 72.50% (`imp_high_bler_20pct`) | 72.50% | 98.59% | 92.50% |
| `SlotAligned_v6_Static_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 73.30% [72.36, 74.25] | 64.83% [63.51, 66.16] | 90.68% [85.94, 94.95] | 84.84% (`imp_high_bler_20pct`) | 84.84% | 95.78% | 91.41% |
| `RD_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 71.01% [69.96, 71.99] | 60.46% [58.87, 62.04] | 93.54% [89.48, 97.08] | 88.91% (`imp_high_bler_20pct`) | 88.91% | 98.91% | 92.81% |
| `Shield_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 75.63% [74.39, 76.79] | 69.10% [67.71, 70.46] | 85.99% [80.26, 91.20] | 79.38% (`ns_bler_recover_28pct_10s`) | 87.03% | 91.56% | 79.38% |
| `NoVQ_TunedPID_v6_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 67.31% [65.95, 68.52] | 58.36% [56.87, 59.87] | 93.02% [89.22, 96.35] | 84.53% (`imp_high_bler_20pct`) | 84.53% | 97.34% | 97.19% |
| `Asym_NoVQ_SamePID_v6_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 71.59% [70.35, 73.00] | 63.82% [62.53, 65.17] | 83.75% [76.82, 90.00] | 76.72% (`phy_olla_inspired_shock`) | 79.06% | 76.72% | 95.47% |
| `Naive_Matched_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 71.78% [70.64, 72.93] | 63.07% [61.49, 64.57] | 91.46% [86.93, 95.57] | 86.88% (`imp_high_bler_20pct`) | 86.88% | 97.19% | 90.31% |
| `UnifBack3_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 69.51% [68.25, 70.70] | 59.06% [57.55, 60.66] | 93.96% [90.10, 97.40] | 88.91% (`imp_high_bler_20pct`) | 88.91% | 98.75% | 94.22% |
| `LinearIdx_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 69.10% [67.90, 70.30] | 61.60% [60.06, 63.15] | 87.97% [82.40, 93.12] | 85.47% (`imp_high_bler_20pct`) | 85.47% | 87.97% | 90.47% |
| `HybridSlack_v6_r5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 69.20% [68.18, 70.26] | 60.73% [59.38, 62.08] | 89.17% [84.48, 93.39] | 82.81% (`ns_bler_recover_28pct_10s`) | 87.81% | 96.88% | 82.81% |
| `VQDPP_v6_Tuned` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 61.66% [60.18, 63.18] | 51.10% [48.95, 53.24] | 79.69% [72.92, 85.94] | 70.31% (`phy_olla_inspired_shock`) | 79.69% | 70.31% | 89.06% |
| `MLWDF_v6_Tuned` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 63.29% [62.23, 64.24] | 44.22% [41.79, 46.50] | 86.98% [81.25, 92.19] | 76.56% (`imp_high_bler_20pct`) | 76.56% | 85.94% | 98.44% |
| `CG_Type1_PF` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 52.47% [51.44, 53.48] | 42.20% [40.98, 43.39] | 79.69% [73.44, 85.42] | 67.19% (`phy_olla_inspired_shock`) | 75.00% | 67.19% | 96.88% |

## 2. Raw Autonomy (No-BBF) & Full `10 seeds x 64 eps` Counterfactual Override Audit

| Arm | Raw All-Met (95% CI) | Raw Slips | Batch Ovr% (95% CI) | Seed `[min / med / max]` (`std`) | UE-Set% | Slot-Only% | Unch. Grant% (95% CI) | Same-UE Grant% | Nom TSCAI False Trigs |
|---|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v6_r5` | 99.79% [99.22, 100.00] | `4/1920` | 14.05% [8.97, 20.50] | `[3.5 / 12.2 / 38.3]` (`10.0`) | 6.16% | 7.89% | 92.98% [89.96, 95.49] | 98.28% | `0.0000` |
| `Asym_v6_r5` | 98.80% [96.82, 100.00] | `23/1920` | 55.55% [39.34, 71.93] | `[14.6 / 59.8 / 96.1]` (`28.3`) | 14.48% | 41.08% | 70.75% [62.29, 78.92] | 96.12% | `0.0000` |
| `SlotAligned_v6_r3` | — | — | 0.26% [0.10, 0.47] | `[0.0 / 0.2 / 0.9]` (`0.3`) | 0.12% | 0.14% | 99.87% [99.76, 99.95] | 99.97% | `0.0000` |
| `RD_v6_r5` | 99.90% [99.38, 100.00] | `2/1920` | 13.57% [7.30, 22.53] | `[2.3 / 10.3 / 48.6]` (`13.2`) | 5.16% | 8.41% | 93.26% [89.24, 96.18] | 98.55% | `0.0000` |
| `Shield_v6_r5` | 68.02% [49.90, 83.33] | `614/1920` | 67.53% [52.05, 81.65] | `[21.1 / 75.7 / 97.5]` (`25.0`) | 23.59% | 43.94% | 67.55% [60.12, 75.19] | 92.96% | `0.0000` |
| `NoVQ_TunedPID_v6_FullNoVQ` | 99.74% [99.06, 100.00] | `5/1920` | 0.37% [0.09, 0.82] | `[0.0 / 0.2 / 1.9]` (`0.6`) | 0.20% | 0.17% | 99.81% [99.60, 99.95] | 99.96% | `0.0000` |
| `Asym_NoVQ_SamePID_v6_FullNoVQ` | 70.99% [55.83, 85.68] | `557/1920` | 10.29% [5.16, 15.76] | `[0.5 / 8.7 / 23.8]` (`8.6`) | 5.89% | 4.40% | 95.19% [92.65, 97.53] | 98.50% | `0.0000` |
| `Naive_Matched_v6_r5` | 97.86% [95.00, 99.84] | `41/1920` | 72.87% [55.47, 86.69] | `[14.1 / 86.4 / 93.9]` (`27.0`) | 19.30% | 53.57% | 61.79% [55.04, 70.15] | 94.72% | `0.0000` |
| `UnifBack3_v6_r5` | 99.90% [99.38, 100.00] | `2/1920` | 6.32% [4.30, 8.79] | `[3.0 / 4.5 / 14.1]` (`3.7`) | 2.73% | 3.59% | 96.65% [95.43, 97.66] | 99.23% | `0.0000` |

## 3. Continuous PHY, 3GPP TS 38.214 NR-LDPC Link & Clean 2x2 `Train-VQ x Deploy-LA-VQ` Factorial

| Arm | `m0 SINR-Nom` Met / AET | `m0 SINR-OLLA` Met / AET | `m5 SINR-Nom` Met / AET | `3GPP NR-Nom` Met / AET | `3GPP NR-OLLA` Met / AET |
|---|---|---|---|---|---|
| `SlotAligned_v6_r5` | 96.88% / 61.66% | 91.09% / 42.48% | 73.12% / 68.83% | 99.06% / 60.71% | 93.12% / 39.47% |
| `SlotAligned_v6_NoLAVQ` | 82.34% / 63.95% | 53.44% / 41.09% | 73.28% / 68.83% | 82.34% / 61.61% | 51.25% / 37.54% |
| `Asym_v6_r5` | 97.03% / 61.87% | 90.94% / 43.94% | 72.19% / 69.35% | 98.59% / 60.83% | 91.72% / 41.04% |
| `Asym_v6_NoLAVQ` | 81.72% / 64.51% | 53.12% / 42.54% | 71.25% / 69.38% | 80.94% / 62.20% | 50.62% / 38.96% |
| `NoVQ_TunedPID_v6_WithLAVQ` | 94.69% / 57.84% | 85.31% / 41.67% | 74.69% / 64.19% | 97.66% / 56.43% | 87.03% / 39.24% |
| `NoVQ_TunedPID_v6_FullNoVQ` | 82.81% / 60.96% | 48.91% / 41.54% | 74.84% / 64.59% | 82.34% / 58.94% | 46.72% / 38.34% |
| `Asym_NoVQ_SamePID_v6_FullNoVQ` | 70.31% / 63.22% | 42.66% / 41.79% | 64.69% / 67.56% | 71.56% / 60.93% | 42.03% / 38.23% |
| `SlotAligned_v6_Static_r5` | 97.03% / 61.69% | 89.69% / 42.95% | 72.50% / 69.48% | 98.91% / 60.69% | 90.31% / 40.04% |
| `SlotAligned_v6_NoLA_r5` | 89.22% / 64.07% | 52.66% / 37.61% | 71.88% / 68.02% | 90.47% / 61.81% | 47.34% / 33.45% |
| `SlotAligned_v6_Static_NoLA_r5` | 88.59% / 64.22% | 45.78% / 37.91% | 71.25% / 68.72% | 89.22% / 61.91% | 40.47% / 33.56% |
| `RD_v6_r5` | 98.44% / 60.14% | 89.84% / 41.78% | 72.81% / 65.88% | 98.91% / 58.95% | 94.53% / 38.96% |
| `LinearIdx_v6_r5` | 95.94% / 58.27% | 87.66% / 40.67% | 67.97% / 64.56% | 97.81% / 57.27% | 88.91% / 37.86% |
| `HybridSlack_v6_r5` | 96.72% / 60.41% | 86.25% / 40.76% | 71.25% / 63.78% | 99.22% / 59.34% | 88.59% / 37.98% |
| `VQDPP_v6_Tuned` | 93.75% / 46.59% | 82.81% / 29.36% | 62.50% / 56.80% | 96.88% / 46.29% | 85.94% / 26.28% |
| `MLWDF_v6_Tuned` | 96.88% / 54.34% | 82.81% / 29.68% | 67.19% / 58.08% | 98.44% / 53.20% | 85.94% / 26.57% |
| `CG_StdOLLA10%` | 56.25% / 50.88% | 23.44% / 29.97% | 51.56% / 52.01% | 54.69% / 47.95% | 23.44% / 26.54% |
| `CG_URLLC_OLLA3%` | 64.06% / 53.79% | 25.00% / 32.56% | 51.56% / 54.92% | 60.94% / 51.46% | 23.44% / 29.30% |

## 4. Multi-Regime Non-BLER TSCAI (`CausalTSCAI v2`) & Non-Ideal Control-Plane (`NoisySR`: 15% Drop + 5 ms Delay)

| Arm | `Burst` Met / AET (Trigs) | `+4.15ms` Met / AET (Trigs) | `+6.0ms` Met / AET (Trigs) | `JitterRec` Met / AET (Trigs) | `-2ms` / `+2ms` Trigs | `+4.15ms NoisySR` Met (Drops) | `+6.0ms NoisySR` Met (Drops) |
|---|---|---|---|---|---|---|---|
| `SlotAligned_v6_r5` | 100.00% / 42.77% (`0`) | 99.84% / 79.72% (`9759`) | 93.91% / 72.41% (`11336`) | 95.16% / 76.33% (`8932`) | `0` / `0` | 99.38% (`701`) | 92.66% (`2695`) |
| `Asym_v6_r5` | 100.00% / 43.36% (`0`) | 100.00% / 80.36% (`9473`) | 94.38% / 72.46% (`11143`) | 95.78% / 76.43% (`8514`) | `0` / `0` | 99.53% (`698`) | 94.06% (`2556`) |
| `SlotAligned_v6_NoTrack_r5` | 100.00% / 42.77% (`0`) | 1.56% / 63.52% (`0`) | 1.56% / 59.36% (`0`) | 6.25% / 65.98% (`0`) | `0` / `0` | 1.56% (`0`) | 1.56% (`0`) |
| `RD_v6_r5` | 100.00% / 39.41% (`0`) | 100.00% / 75.62% (`10215`) | 93.28% / 70.60% (`11632`) | 94.06% / 73.53% (`9453`) | — | — | — |
| `LinearIdx_v6_r5` | 100.00% / 40.04% (`0`) | 99.84% / 76.71% (`10037`) | 93.59% / 68.78% (`11292`) | 95.31% / 72.65% (`8875`) | `0` / `0` | 99.22% (`675`) | 93.44% (`2381`) |
| `HybridSlack_v6_r5` | 100.00% / 41.30% (`0`) | 100.00% / 75.48% (`9450`) | 92.03% / 70.52% (`11380`) | 95.31% / 72.84% (`8843`) | — | — | — |
| `VQDPP_v6_Tuned` | 100.00% / 30.70% (`0`) | 100.00% / 73.42% (`1014`) | 90.62% / 65.03% (`1158`) | 93.75% / 67.60% (`857`) | — | — | — |
| `MLWDF_v6_Tuned` | 100.00% / 33.38% (`0`) | 100.00% / 71.40% (`966`) | 92.19% / 65.46% (`1090`) | 95.31% / 67.31% (`838`) | — | — | — |
| `CG_Type1_PF` | 100.00% / 28.30% (`0`) | 1.56% / 47.62% (`0`) | 1.56% / 45.55% (`0`) | 7.81% / 51.23% (`0`) | `0` / `0` | 1.56% (`0`) | 1.56% (`0`) |

## 5. Congested Large-Scale (`24/32 UE`) & External Validity (`OARC-v4.5`)

Exogenous grant load ratios (`scale_cap_bounds`): `congested_24ue=87.5%` (AsyncCap=100.0%), `congested_32ue=95.2%` (AsyncCap=100.0%), `scale_20ue=91.5%` (AsyncCap=100.0%), `scale_24ue=72.9%` (AsyncCap=100.0%), `scale_32ue=71.4%` (AsyncCap=100.0%)

| Scenario | `SlotAligned_v6_r5` | `Asym_v6_r5` | `LinearIdx_v6_r5` | `HybridSlack_v6_r5` | `VQDPP_v6_Tuned` | `MLWDF_v6_Tuned` | `CG_Type1_PF` |
|---|---|---|---|---|---|---|---|
| `congested_24ue` | 100.0% / 85.9% | 100.0% / 83.8% | 100.0% / 84.0% | 100.0% / 83.0% | 100.0% / 79.1% | 100.0% / 76.8% | 100.0% / 77.0% |
| `congested_32ue` | 100.0% / 82.5% | 100.0% / 80.9% | 100.0% / 80.3% | 100.0% / 81.3% | 100.0% / 77.9% | 100.0% / 72.5% | 100.0% / 67.8% |
| `scale_20ue` | 100.0% / 64.2% | 100.0% / 64.1% | 100.0% / 58.6% | 100.0% / 61.7% | 100.0% / 50.9% | 100.0% / 54.5% | 100.0% / 38.1% |
| `scale_24ue` | 100.0% / 91.7% | 100.0% / 90.9% | 100.0% / 91.5% | 100.0% / 88.1% | 100.0% / 88.6% | 100.0% / 85.4% | 100.0% / 85.4% |
| `scale_32ue` | 100.0% / 93.3% | 100.0% / 93.1% | 100.0% / 94.1% | 100.0% / 90.8% | 100.0% / 95.2% | 100.0% / 90.6% | 100.0% / 90.9% |
| `unaligned_2hop_tsn` | 100.0% / 59.5% | 100.0% / 60.0% | 100.0% / 57.7% | 100.0% / 54.7% | 100.0% / 54.7% | 100.0% / 56.2% | 100.0% / 44.9% |
| `multicell_ici_surge` | 97.5% / 64.9% | 96.2% / 65.2% | 96.2% / 61.8% | 98.1% / 60.8% | 81.2% / 54.1% | 87.5% / 54.8% | 87.5% / 48.8% |
| `mix_plc_heavy` | 100.0% / 69.6% | 100.0% / 69.2% | 100.0% / 67.4% | 100.0% / 68.3% | 100.0% / 56.5% | 100.0% / 53.2% | 78.1% / 58.9% |
| `mix_vision_heavy` | 100.0% / 80.3% | 100.0% / 79.9% | 100.0% / 75.0% | 100.0% / 74.4% | 100.0% / 70.5% | 100.0% / 72.5% | 100.0% / 56.0% |
| `mix_bursty_exp` | 100.0% / 74.8% | 100.0% / 74.2% | 100.0% / 71.2% | 100.0% / 70.1% | 100.0% / 64.5% | 100.0% / 65.3% | 100.0% / 56.1% |

## 6. PDCCH & Load Sweep with Exogenous Capacity Bounds (`NonCausal_1Batch_GreedyRef`)

> Note: `NonCausal_1Batch_GreedyRef` is a 1-batch non-causal `r=2` greedy reference (observed `All-Met` range `78.1%..90.6%` across the 8 PDCCH/Load sweeps vs `SlotAligned_v6_r5` `100.0%..100.0%`), NOT an SLA-feasible upper bound.

| Scenario | Exog. Load / Uncon. AsyncCap | `SlotAligned_v6_r5` | `Asym_v6_r5` | `LinearIdx_v6_r5` | `HybridSlack_v6_r5` | `VQDPP_v6_Tuned` | `CG_Type1_PF` | `NonCausal_1Batch_GreedyRef` | `AsyncOnly_EDF_Ceiling` |
|---|---|---|---|---|---|---|---|---|---|
| `pdcch_4dci` | — | 100.0% / 79.9% | 100.0% / 79.1% | 100.0% / 76.3% | 100.0% / 75.5% | 100.0% / 70.6% | 100.0% / 60.1% | 78.1% / 94.6% | 0.0% / 96.3% |
| `pdcch_6dci` | — | 100.0% / 88.0% | 100.0% / 87.5% | 100.0% / 89.6% | 100.0% / 82.4% | 100.0% / 93.2% | 100.0% / 81.4% | 78.1% / 96.6% | 0.0% / 97.0% |
| `pdcch_8dci` | — | 100.0% / 88.3% | 100.0% / 87.9% | 100.0% / 90.1% | 100.0% / 82.5% | 100.0% / 93.9% | 100.0% / 83.3% | 78.1% / 96.6% | 0.0% / 97.0% |
| `load_0.50x` | 59.8% / 100.0% | 100.0% / 86.6% | 100.0% / 86.0% | 100.0% / 87.7% | 100.0% / 82.0% | 100.0% / 91.5% | 100.0% / 73.1% | 84.4% / 97.7% | 0.0% / 98.0% |
| `load_0.75x` | 67.7% / 100.0% | 100.0% / 84.6% | 100.0% / 83.6% | 100.0% / 83.2% | 100.0% / 79.3% | 100.0% / 83.1% | 100.0% / 67.4% | 90.6% / 96.6% | 0.0% / 97.2% |
| `load_1.00x` | 75.6% / 100.0% | 100.0% / 79.9% | 100.0% / 79.1% | 100.0% / 76.3% | 100.0% / 75.5% | 100.0% / 70.6% | 100.0% / 60.1% | 78.1% / 94.6% | 0.0% / 96.3% |
| `load_1.25x` | 83.5% / 100.0% | 100.0% / 72.7% | 100.0% / 72.2% | 100.0% / 67.7% | 100.0% / 69.1% | 100.0% / 58.5% | 100.0% / 51.5% | 81.2% / 89.5% | 0.0% / 95.2% |
| `load_1.50x` | 91.5% / 100.0% | 100.0% / 64.0% | 100.0% / 64.1% | 100.0% / 59.5% | 100.0% / 61.6% | 100.0% / 48.7% | 100.0% / 41.7% | 84.4% / 82.1% | 0.0% / 94.0% |

## 7. Matched Full `10 seeds x 64 eps` Hyperparameter Sensitivity (`SlotAligned_v6_r5` + `OARC-v4.5`)

| Scenario | Variant | All-Met% | AET% | Trigs |
|---|---|---|---|---|
| `phy_m0_sinr_nom` | `la_gain_0.85x` | 96.88% | 63.04% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.35x` | 96.88% | 61.66% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.85x` | 96.56% | 60.06% | `0` |
| `phy_m0_sinr_nom` | `pvi_floor_2` | 97.81% | 58.44% | `0` |
| `phy_m0_sinr_nom` | `pvi_floor_4` | 96.25% | 62.15% | `0` |
| `phy_m0_sinr_olla` | `la_gain_0.85x` | 84.84% | 43.33% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.35x` | 91.09% | 42.48% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.85x` | 93.44% | 41.87% | `0` |
| `phy_m0_sinr_olla` | `pvi_floor_2` | 88.44% | 40.37% | `0` |
| `phy_m0_sinr_olla` | `pvi_floor_4` | 82.03% | 42.14% | `0` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_12` | 98.44% | 79.28% | `14263` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_20` | 99.84% | 79.72% | `9759` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_32` | 100.00% | 80.09% | `7547` |
| `tscai_pos_6ms` | `tscai_rp_12` | 93.91% | 72.25% | `15977` |
| `tscai_pos_6ms` | `tscai_rp_20` | 93.91% | 72.41% | `11336` |
| `tscai_pos_6ms` | `tscai_rp_32` | 94.84% | 72.62% | `8353` |
| `tscai_jitter_recover` | `tscai_rp_12` | 95.78% | 76.40% | `11394` |
| `tscai_jitter_recover` | `tscai_rp_20` | 95.16% | 76.33% | `8932` |
| `tscai_jitter_recover` | `tscai_rp_32` | 94.38% | 75.96% | `7234` |

## 8. Proposition 6 Quantitative Two-Phase Bounds & Measured `OARC-v4.5` Runtime Latency

| Regime | VQ Mode | `r` | `U0` Analytical LB | `U1` Analytical LB | `U0` Margin Gain |
|---|---|---|---|---|---|
| `nominal_10pct_bler` | `BufferedVQ_kappa05` | `3` | 100.00% | 99.74% | +0.26 pp |
| `nominal_10pct_bler` | `BufferedVQ_kappa05` | `5` | 100.00% | 99.87% | +0.13 pp |
| `stress_bler20_fixed_mcs` | `BufferedVQ_kappa05` | `3` | 100.00% | 7.47% | +92.53 pp |
| `stress_bler20_fixed_mcs` | `BufferedVQ_kappa05` | `5` | 100.00% | 16.12% | +83.88 pp |
| `stress_bler20_oarc_la_3pct` | `BufferedVQ_kappa05` | `3` | 100.00% | 100.00% | +0.00 pp |
| `stress_bler20_oarc_la_3pct` | `BufferedVQ_kappa05` | `5` | 100.00% | 100.00% | +0.00 pp |
| `stress_bler28_fixed_mcs` | `BufferedVQ_kappa05` | `3` | 100.00% | 0.00% | +100.00 pp |
| `stress_bler28_fixed_mcs` | `BufferedVQ_kappa05` | `5` | 100.00% | 0.01% | +99.99 pp |

| Scale | Policy | Params / Mem | Mean (`us`) | p50 (`us`) | p95 (`us`) | p99 (`us`) |
|---|---|---|---|---|---|---|
| `16ue_nominal` | `Asym_OARCv45_r5` | `225` / `3.40 KiB` | 194.0 | 185.9 | 306.8 | 450.6 |
| `16ue_nominal` | `Asym_OARCv45_r3` | `225` / `3.40 KiB` | 185.6 | 179.3 | 286.4 | 413.6 |
| `16ue_nominal` | `LinearIdx_OARCv45_r5` | `40` / `1.85 KiB` | 153.9 | 148.4 | 229.8 | 327.5 |
| `16ue_nominal` | `HybridSlack_OARCv45_r5` | `12` / `1.65 KiB` | 137.5 | 130.2 | 216.4 | 310.8 |
| `16ue_nominal` | `VQDPP_OARCv45_r5` | `7` / `1.55 KiB` | 130.8 | 122.8 | 199.3 | 283.6 |
| `16ue_nominal` | `MLWDF_OARCv45_r5` | `3` / `1.50 KiB` | 139.9 | 134.2 | 207.2 | 299.3 |
| `16ue_nominal` | `CG_Type1_PF` | `0` / `0.80 KiB` | 54.3 | 52.3 | 76.1 | 119.2 |
| `32ue_congested` | `Asym_OARCv45_r5` | `225` / `3.40 KiB` | 351.6 | 341.6 | 507.9 | 672.4 |
| `32ue_congested` | `Asym_OARCv45_r3` | `225` / `3.40 KiB` | 351.6 | 341.7 | 497.2 | 653.4 |
| `32ue_congested` | `LinearIdx_OARCv45_r5` | `40` / `1.85 KiB` | 294.0 | 284.0 | 414.8 | 577.9 |
| `32ue_congested` | `HybridSlack_OARCv45_r5` | `12` / `1.65 KiB` | 298.8 | 286.0 | 453.0 | 634.0 |
| `32ue_congested` | `VQDPP_OARCv45_r5` | `7` / `1.55 KiB` | 252.7 | 242.6 | 358.2 | 504.8 |
| `32ue_congested` | `MLWDF_OARCv45_r5` | `3` / `1.50 KiB` | 284.8 | 276.8 | 391.3 | 527.1 |
| `32ue_congested` | `CG_Type1_PF` | `0` / `0.80 KiB` | 94.4 | 89.5 | 119.7 | 191.8 |

## 9. Confirmatory Within-Family Holm-FWER Tests & Head-to-Head (`SlotAligned` vs `Asym`)

### Family `core_flagship` (`m = 10`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `Core_AET_vs_LinearIdx` | +4.20 pp | [+3.64, +4.79] pp | < 2.5e-04 | < 2.50e-03 | `True` |
| `Core_AET_vs_HybridSlack` | +4.10 pp | [+3.17, +5.11] pp | < 2.5e-04 | < 2.50e-03 | `True` |
| `Core_AET_vs_VQDPP_v6Tuned` | +11.64 pp | [+10.66, +12.62] pp | < 2.5e-04 | < 2.50e-03 | `True` |
| `Core_AET_vs_MLWDF_v6Tuned` | +10.01 pp | [+9.29, +10.72] pp | < 2.5e-04 | < 2.50e-03 | `True` |
| `Core_AET_vs_CG` | +20.83 pp | [+20.16, +21.52] pp | < 2.5e-04 | < 2.50e-03 | `True` |
| `Core_Stress3_vs_Static` | +1.88 pp | [+0.52, +3.49] pp | 0.0090 | 0.0090 | `True` |
| `Core_Stress3_vs_Shield` | +6.56 pp | [+3.49, +10.00] pp | 5.00e-04 | 0.0025 | `True` |
| `Core_RawMet_vs_Shield` | +31.77 pp | [+16.56, +48.54] pp | < 2.5e-04 | < 2.50e-03 | `True` |
| `Core_BatchOvrReduction_Asym_minus_SlotAligned` | +41.50 pp | [+26.79, +54.95] pp | < 2.5e-04 | < 2.50e-03 | `True` |
| `Core_UnchGrantGain_SlotAligned_minus_Asym` | +22.23 pp | [+14.97, +29.08] pp | < 2.5e-04 | < 2.50e-03 | `True` |

### Family `clean_2x2_ablations` (`m = 11`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `Abl_2x2_TrainVQ_AET_SlotAligned_vs_NoVQTuned` | +5.99 pp | [+5.01, +7.11] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `Abl_2x2_TrainVQ_WUE_SlotAligned_vs_NoVQTuned` | +6.47 pp | [+5.10, +7.78] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `Abl_2x2_TrainVQ_Stress3_SlotAligned_vs_NoVQTuned` | -0.47 pp | [-2.71, +1.77] pp | 0.6855 | 1.0000 | `False` |
| `Abl_2x2_TrainVQ_RawMet_SlotAligned_vs_NoVQTuned` | +0.05 pp | [-0.62, +0.73] pp | 0.9695 | 1.0000 | `False` |
| `Abl_2x2_TrainVQ_PureNoLAVQ_m0OLLA_Slot_vs_NoVQTuned` | +4.53 pp | [-0.94, +10.62] pp | 0.1085 | 0.3255 | `False` |
| `Abl_2x2_DeployLAVQ_m0OLLA_SlotFull_vs_SlotNoLAVQ` | +37.66 pp | [+27.66, +48.44] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `Abl_2x2_DeployLAVQ_m0OLLA_NoVQWithLA_vs_FullNoVQ` | +36.41 pp | [+26.56, +46.56] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `Abl_2x2_FullVQ_m0OLLA_SlotFull_vs_FullNoVQ` | +42.19 pp | [+31.56, +52.34] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `Abl_2x2_FullVQ_NR3GPPOLLA_SlotFull_vs_FullNoVQ` | +46.41 pp | [+35.47, +57.50] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `Abl_Credit_AET_SlotAligned_vs_NaiveMatched` | +1.52 pp | [+0.75, +2.32] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `Abl_Credit_AET_SlotAligned_vs_UnifBack3` | +3.79 pp | [+2.48, +5.14] pp | < 2.5e-04 | < 2.75e-03 | `True` |

### Family `phy_and_nr3gpp` (`m = 11`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `PHY_Nom_Met_vs_CG3` | +32.81 pp | [+21.56, +43.91] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_Nom_AET_vs_LinearIdx` | +3.40 pp | [+2.69, +4.24] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_Nom_AET_vs_HybridSlack` | +1.26 pp | [+0.13, +2.44] pp | 0.0280 | 0.0280 | `True` |
| `PHY_Nom_AET_vs_VQDPP_v6Tuned` | +15.08 pp | [+13.88, +16.28] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_Nom_AET_vs_MLWDF_v6Tuned` | +7.32 pp | [+6.24, +8.41] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_OLLA_Met_vs_StaticNoLA` | +45.31 pp | [+35.31, +55.78] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_OLLA_AET_vs_StaticNoLA` | +4.57 pp | [+3.93, +5.22] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_OLLA_Met_vs_CG3` | +66.09 pp | [+55.16, +77.03] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `NR3GPP_Nom_Met_vs_CG3` | +38.12 pp | [+26.56, +50.00] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `NR3GPP_OLLA_Met_vs_CG3` | +69.69 pp | [+58.44, +79.84] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `NR3GPP_OLLA_Met_vs_StaticNoLA` | +52.66 pp | [+42.19, +63.44] pp | < 2.5e-04 | < 2.75e-03 | `True` |

### Family `tscai_and_noisysr` (`m = 9`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `TSCAI_415_Met_vs_NoTrack` | +98.28 pp | [+94.84, +100.00] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_415_AET_vs_NoTrack` | +16.19 pp | [+15.13, +17.26] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_415_AET_vs_LinearIdx` | +3.01 pp | [+2.11, +3.87] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_415_AET_vs_HybridSlack` | +4.24 pp | [+3.03, +5.43] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_415_AET_vs_VQDPP_v6Tuned` | +6.30 pp | [+5.18, +7.42] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_600_Met_vs_NoTrack` | +92.34 pp | [+85.62, +97.81] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_JRec_Met_vs_NoTrack` | +88.91 pp | [+81.25, +95.31] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_415_NoisySR_Met_vs_NoTrack` | +97.81 pp | [+93.75, +100.00] pp | < 2.5e-04 | < 2.25e-03 | `True` |
| `TSCAI_600_NoisySR_Met_vs_NoTrack` | +91.09 pp | [+83.91, +97.03] pp | < 2.5e-04 | < 2.25e-03 | `True` |

### Head-to-Head Non-Inferiority & Exploratory Contrasts (NOT Holm-adjusted)
| Contrast | Mean Diff | 95% CI |
|---|---|---|
| `H2H_Slot_minus_Asym_AET` | -0.25 pp | [-1.64, +1.11] pp |
| `H2H_Slot_minus_Asym_WUE` | -0.17 pp | [-2.60, +2.23] pp |
| `H2H_Slot_minus_Asym_Stress3` | +1.61 pp | [-0.05, +3.70] pp |
| `H2H_Slot_minus_Asym_BLER20` | +0.47 pp | [-1.56, +2.50] pp |
| `H2H_Slot_minus_Asym_RawMet` | +0.99 pp | [+0.00, +2.81] pp |
| `H2H_Slot_minus_Asym_m0OLLA` | +0.16 pp | [-3.91, +4.22] pp |
| `H2H_Slot_minus_Asym_NR3GPPOLLA` | +1.41 pp | [-1.72, +5.00] pp |
| `H2H_Asym_minus_NoVQTuned_AET` | +6.24 pp | [+4.39, +8.35] pp |
| `H2H_Asym_minus_NoVQTuned_m0OLLA` | +42.03 pp | [+31.87, +52.50] pp |

