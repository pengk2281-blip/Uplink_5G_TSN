# v7 Audit-Closed Unified Cross-Layer Study (`OARC-v5`, DEV N=64, 10 Seeds)

- **Prior Locks Verified**: `{'frozen': 96, 'v52': 17, 'v53_dev': 22, 'v53_cert15': 18, 'v6_dev': 18, 'total': 189, 'v61_dev': 18}` | **CERT Accessed**: `False`
- **Execution Window (UTC)**: `2026-12-02T19:36:06.805928+00:00` → `2026-12-03T01:58:53.712902+00:00` | **Script Wall**: `22966.91s` (separated Training / Panel Eval / Online µs Latency in Section 7)
- **Confirmatory Verdict (`Global Holm m=12` + `Op1..Op4`)**: `Global12=True` | `Op1_InDist=True` | `Op2_Autonomy=True` | `Op3_CleanPHY=True` | `Op4_TSCAI=True` | **`ALL_V7_CONFIRMATORY_PASS=True`**

## 1. Main Arms (`OARC-v5`, Incl. `RD`, `FixedPLCPrio+Res`, External 909-Param `DeepMLP`, Non-Strawman `BnB v2` & 2×2 `Shield × Select`)

| Arm | In-Dist All-Met (95% CI) | Base-Ep Pass (`CP95`) | Slips | PLC% / Vis% | AET (95% CI) | W-UE (95% CI) | 3-Stress (95% CI) | BLER20 | OLLA-Shock | Recov28%-10s |
|---|---|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 99.84% [99.38, 100.00] | 63/64 (CP95>=92.8%) | `3/1920` | 99.60% / 96.29% | 73.86% [72.81, 74.86] | 65.35% [63.87, 66.82] | 91.72% [87.45, 95.62] | 86.09% | 95.94% | 93.12% |
| `SlotAligned_v7_FixedR5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 96.09% | 72.04% [70.98, 73.02] | 63.29% [61.69, 64.80] | 92.97% [88.75, 96.67] | 88.28% | 97.50% | 93.12% |
| `SlotAligned_v7_FixedR3` | 99.84% [99.38, 100.00] | 63/64 (CP95>=92.8%) | `3/1920` | 99.59% / 96.29% | 73.89% [72.85, 74.89] | 65.37% [63.91, 66.85] | 88.59% [83.54, 93.18] | 76.25% | 97.19% | 92.34% |
| `SlotAligned_v7_StaticR5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 96.08% | 72.05% [70.99, 73.02] | 63.32% [61.75, 64.81] | 90.36% [85.21, 94.90] | 84.38% | 95.94% | 90.78% |
| `SlotAligned_v7_NoDeployScoreVQ` | 99.58% [98.75, 100.00] | 62/64 (CP95>=90.5%) | `8/1920` | 99.65% / 95.63% | 69.28% [67.97, 70.69] | 60.71% [59.09, 62.44] | 65.21% [56.41, 73.49] | 70.62% | 58.75% | 66.25% |
| `FixedPLCPrio_LearnedRes` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 96.00% | 72.48% [71.40, 73.49] | 63.65% [62.02, 65.22] | 94.01% [90.83, 96.93] | 85.47% | 98.12% | 98.44% |
| `RD_v7_Adapt` | 99.90% [99.38, 100.00] | 63/64 (CP95>=92.8%) | `2/1920` | 99.65% / 97.64% | 72.12% [70.97, 73.24] | 61.91% [60.44, 63.33] | 91.56% [86.93, 95.57] | 83.44% | 98.44% | 92.81% |
| `Asym_v7_Adapt` | 99.01% [96.93, 100.00] | 62/64 (CP95>=90.5%) | `19/1920` | 99.39% / 95.88% | 77.83% [76.28, 79.43] | 69.87% [67.72, 72.17] | 86.67% [80.78, 92.14] | 76.88% | 92.50% | 90.62% |
| `NoShield_ShieldSel_v7_Adapt` | 99.69% [98.75, 100.00] | 63/64 (CP95>=92.8%) | `6/1920` | 99.58% / 96.29% | 73.71% [72.59, 74.82] | 65.30% [63.76, 66.86] | 91.77% [87.45, 95.62] | 85.78% | 96.41% | 93.12% |
| `Shield_RawSel_v7_Adapt` | 98.54% [95.94, 100.00] | 62/64 (CP95>=90.5%) | `28/1920` | 99.14% / 95.40% | 75.46% [73.87, 76.88] | 67.74% [65.73, 69.62] | 84.64% [78.33, 90.42] | 75.94% | 88.59% | 89.38% |
| `Shield_ShieldSel_v7_Adapt` | 98.49% [95.83, 100.00] | 62/64 (CP95>=90.5%) | `29/1920` | 99.14% / 95.34% | 76.66% [75.75, 77.56] | 69.20% [67.70, 70.61] | 82.71% [75.73, 89.17] | 74.69% | 87.81% | 85.62% |
| `Naive_Matched_v7_Adapt` | 98.70% [96.20, 100.00] | 62/64 (CP95>=90.5%) | `25/1920` | 99.36% / 96.03% | 77.20% [76.07, 78.30] | 69.36% [67.87, 70.78] | 85.83% [79.69, 91.30] | 74.53% | 92.50% | 90.47% |
| `UnifBack3_v7_Adapt` | 99.90% [99.38, 100.00] | 63/64 (CP95>=92.8%) | `2/1920` | 99.73% / 98.07% | 70.01% [68.57, 71.43] | 59.62% [57.97, 61.35] | 92.71% [88.49, 96.41] | 85.00% | 98.91% | 94.22% |
| `External_DeepMLP_LagPPO_VQ` | 98.96% [96.77, 100.00] | 62/64 (CP95>=90.5%) | `10/960` | 99.44% / 97.98% | 72.86% [70.89, 74.86] | 64.91% [62.01, 67.61] | 87.71% [81.67, 92.60] | 75.94% | 96.25% | 90.94% |
| `External_DeepMLP_LagPPO_NoVQ22` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/960` | 99.77% / 97.62% | 69.66% [67.22, 72.27] | 60.65% [58.86, 62.73] | 87.50% [82.08, 92.29] | 80.94% | 92.19% | 89.38% |
| `External_DeepMLP_LagPPO_NoVQ60` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/960` | 99.81% / 99.21% | 63.91% [61.13, 66.45] | 55.33% [52.02, 58.91] | 90.52% [84.90, 95.31] | 83.44% | 99.06% | 89.06% |
| `NoVQ_lam2.2_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.72% / 95.31% | 73.54% [72.08, 75.11] | 65.65% [63.96, 67.45] | 82.19% [74.74, 88.80] | 79.06% | 72.03% | 95.47% |
| `NoVQ_lam4.0_FullNoVQ` | 99.95% [99.69, 100.00] | 63/64 (CP95>=92.8%) | `1/1920` | 99.86% / 97.33% | 70.20% [69.23, 71.26] | 62.03% [60.31, 63.89] | — (Pareto) | — | — | — |
| `NoVQ_lam5.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.86% / 97.84% | 68.85% [67.69, 70.28] | 60.89% [59.35, 62.73] | — (Pareto) | — | — | — |
| `NoVQ_lam6.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.88% / 98.15% | 69.24% [68.16, 70.21] | 61.19% [60.18, 62.35] | 91.98% [87.76, 95.68] | 83.91% | 95.31% | 96.72% |
| `NoVQ_lam8.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.88% / 98.53% | 67.39% [66.01, 68.63] | 58.49% [56.98, 60.00] | 93.07% [89.22, 96.46] | 84.53% | 97.50% | 97.19% |
| `CausalExact1Batch_BnB_v2` | 98.96% [96.88, 100.00] | 63/64 (CP95>=92.8%) | `2/192` | 99.57% / 95.49% | 71.18% [70.33, 72.01] | 66.25% [65.40, 67.11] | 87.50% [80.73, 93.23] | 79.69% | 92.19% | 90.62% |
| `LinearIdx_v7_Adapt` | 98.96% [96.88, 100.00] | 62/64 (CP95>=90.5%) | `20/1920` | 99.20% / 94.27% | 72.42% [71.26, 73.62] | 64.96% [63.42, 66.53] | 84.11% [77.92, 89.95] | 76.88% | 85.00% | 90.47% |
| `HybridSlack_v7_Adapt` | 99.06% [97.24, 100.00] | 62/64 (CP95>=90.5%) | `18/1920` | 99.51% / 97.27% | 72.15% [71.05, 73.27] | 63.45% [61.90, 65.00] | 85.83% [80.31, 90.89] | 79.69% | 94.53% | 83.28% |
| `VQDPP_v7_Tuned` | 98.96% [96.88, 100.00] | 63/64 (CP95>=92.8%) | `2/192` | 99.12% / 93.77% | 64.60% [63.33, 65.85] | 53.48% [50.77, 55.94] | 83.33% [77.60, 89.06] | 71.88% | 85.94% | 92.19% |
| `MLWDF_v7_Tuned` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.74% / 95.29% | 64.78% [63.88, 65.67] | 46.70% [44.52, 48.80] | 84.90% [78.12, 90.62] | 78.12% | 81.25% | 95.31% |
| `CG_Type1_PF` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.89% / 99.21% | 52.47% [51.44, 53.48] | 42.20% [40.98, 43.39] | 79.69% [73.44, 85.42] | 75.00% | 67.19% | 96.88% |
| `NonCausal_SLAFeasible_Oracle_BnB` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.88% / 99.20% | 91.01% [90.76, 91.24] | 87.29% [87.00, 87.58] | 76.04% [68.75, 82.81] | 59.38% | 98.44% | 70.31% |

> **Note on `NonCausal_SLAFeasible_Oracle_BnB`**: Serves strictly as a 1-batch non-causal arrival-information upper bound in nominal & PDCCH/Load sweeps (`100.0%` Met, `91.01%` AET); it does NOT include `OARC-LA/DynV` link defense and is NOT a physical upper bound under `BLER20` stress.
> **[External Item 02] `BLER20` Common-Failure Physical Feasibility**: `4` episodes failed across all deployable arms; dedicated uncontested single-UE `U0` physical upper bound classifies **`4` as exogenously physically infeasible** and **`0` as potentially schedulable (contention/decision)**.

### 1B. Raw Autonomy (No-BBF), Full `10×64` CF Override Audit & Clean 2×2 `Train-Shield × Val-Select` (Item 07)

| Arm | Raw All-Met (95% CI) | Raw Slips | Raw AET | Batch Ovr% (95% CI) | Seed `[min / med / max]` (`std`) | UE-Set% | Slot-Only% | Unch. Grant% (95% CI) |
|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 99.84% [99.38, 100.00] | `3/1920` | 73.93% | 0.28% [0.19, 0.39] | `[0.1 / 0.3 / 0.5]` (`0.1`) | 0.12% | 0.16% | 99.85% [99.79, 99.90] |
| `SlotAligned_v7_FixedR5` | 99.84% [99.38, 100.00] | `3/1920` | 73.93% | 8.16% [6.27, 10.42] | `[4.7 / 7.1 / 14.3]` (`3.3`) | 3.67% | 4.49% | 95.84% [94.74, 96.78] |
| `SlotAligned_v7_FixedR3` | 99.84% [99.38, 100.00] | `3/1920` | 73.93% | 0.09% [0.04, 0.15] | `[0.0 / 0.1 / 0.2]` (`0.1`) | 0.03% | 0.05% | 99.95% [99.92, 99.98] |
| `RD_v7_Adapt` | 99.90% [99.38, 100.00] | `2/1920` | 72.16% | 0.51% [0.24, 0.92] | `[0.1 / 0.4 / 2.1]` (`0.6`) | 0.20% | 0.31% | 99.74% [99.54, 99.88] |
| `Asym_v7_Adapt` | 98.80% [96.82, 100.00] | `23/1920` | 78.18% | 4.64% [1.88, 8.32] | `[0.2 / 2.8 / 16.3]` (`5.4`) | 1.12% | 3.52% | 97.55% [95.64, 99.01] |
| `Shield_RawSel_v7_Adapt` | 95.83% [91.82, 98.91] | `80/1920` | 75.84% | 21.73% [11.87, 32.72] | `[2.9 / 11.4 / 48.6]` (`17.5`) | 4.81% | 16.91% | 88.82% [83.29, 93.92] |
| `Shield_ShieldSel_v7_Adapt` | 85.89% [65.68, 98.12] | `271/1920` | 76.49% | 29.31% [14.12, 46.40] | `[3.5 / 17.0 / 86.7]` (`27.3`) | 6.65% | 22.65% | 84.97% [76.21, 92.57] |
| `NoVQ_lam2.2_FullNoVQ` | 70.99% [55.83, 85.68] | `557/1920` | 74.65% | 4.17% [1.78, 6.78] | `[0.0 / 3.5 / 11.1]` (`4.0`) | 2.27% | 1.90% | 98.03% [96.81, 99.12] |
| `NoVQ_lam6.0_FullNoVQ` | 99.74% [99.17, 100.00] | `5/1920` | 69.28% | 0.08% [0.00, 0.27] | `[0.0 / 0.0 / 0.4]` (`0.1`) | 0.04% | 0.04% | 99.95% [99.86, 100.00] |
| `NoVQ_lam8.0_FullNoVQ` | 99.74% [99.06, 100.00] | `5/1920` | 67.42% | 0.07% [0.00, 0.23] | `[0.0 / 0.0 / 0.5]` (`0.1`) | 0.03% | 0.04% | 99.96% [99.87, 100.00] |

#### Clean 10-Seed 2×2 `Train-Shield × Val-Select` Table (External Audit Item 07)
| Cell (`Train-Shield × Val-Select`) | Raw All-Met% | Full All-Met% | Full AET% | 3-Stress% |
|---|---|---|---|---|
| `NoShield × RawSel` (`SlotAligned_v7_Adapt`) | **99.84%** | 99.84% | 73.86% | 91.72% |
| `NoShield × ShieldSel` | 99.69% | 99.69% | 73.71% | 91.77% |
| `Shield × RawSel` | 95.83% | 98.54% | 75.46% | 84.64% |
| `Shield × ShieldSel` | 85.89% | 98.49% | 76.66% | 82.71% |

## 2. Core VQ Frontier Shift — 5-Point `NoVQ` Pareto + External 909-Param `DeepMLP` VQ vs NoVQ

> Accurate framing (Red-Team Item 7): VQ **shifts the efficiency–autonomy frontier** (`+5..+8 pp` AET & `+6..+9 pp` W-UE at matched `>=99.7%` Raw SLA), whereas high-penalty `NoVQ_lam8` acts as a conservative high-protection anchor trading away heavy AET for marginally higher 3-Stress.

| Policy | `lam_max` | Full Met% | Vis% (90%) | Full AET% | Full W-UE% | Raw Met% | Batch Ovr% | 3-Stress% | `SlotAligned - Policy` AET |
|---|---|---|---|---|---|---|---|---|---|
| **`SlotAligned_v7_Adapt` (225p VQ)** | `2.2` | **99.84%** | 96.29% | **73.86%** | **65.35%** | **99.84%** | **0.28%** | **91.72%** | **Reference** |
| `NoVQ_lam2.2` (225p NoVQ) | `2.2` | 100.00% | 95.31% | 73.54% | 65.65% | 70.99% | 4.17% | 82.19% | +0.32 pp [-1.60, +2.12] |
| `NoVQ_lam4` (225p NoVQ) | `4` | 99.95% | 97.33% | 70.20% | 62.03% | 95.10% | — | — | +3.66 pp [+2.86, +4.54] |
| `NoVQ_lam5` (225p NoVQ) | `5` | 100.00% | 97.84% | 68.85% | 60.89% | 96.56% | — | — | +5.01 pp [+3.62, +6.35] |
| `NoVQ_lam6` (225p NoVQ) | `6` | 100.00% | 98.15% | 69.23% | 61.19% | 99.74% | 0.08% | 91.98% | +4.63 pp [+4.02, +5.24] |
| `NoVQ_lam8` (225p NoVQ) | `8` | 100.00% | 98.53% | 67.39% | 58.49% | 99.74% | 0.07% | 93.07% | +6.47 pp [+5.21, +7.81] |
| `DeepMLP_LagPPO_VQ` (909p Ext.) | — | 98.96% | 97.98% | 72.86% | 64.91% | 98.33% | — | 87.71% | — |
| `DeepMLP_LagPPO_NoVQ2.2` (909p Ext.) | — | 100.00% | 97.62% | 69.66% | 60.65% | 91.46% | — | 87.50% | — |
| `DeepMLP_LagPPO_NoVQ6.0` (909p Ext.) | — | 100.00% | 99.21% | 63.91% | 55.33% | 95.62% | — | 90.52% | — |

## 3. Audit-Closed Continuous PHY & Abstract TS 38.214 Table 5.1.3.1-1 LDPC (Items 01 & 09 Strictly Fixed!)

> **Items 01 & 09 Closure**: Side-effect-free `observed_cqi_mcs` separated from `executed_mcs` (invalidating pre-decision diagnostic cache reads) AND unified `fb_pub_ns < cut_ns` OLLA event queue (`U0 @ batch+1`, `U1 @ batch+2`). Values show `Met% / AET% (LA% grants adjusted)`.

| Arm | `m0 SINR-Nom` | `m0 SINR-OLLA` | `m5 SINR-Nom` | `Abstract LDPC Nom` | `Abstract LDPC OLLA` |
|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 97.03% / 62.59% (`36.7%`) | 90.94% / 43.57% (`52.7%`) | 69.06% / 67.57% (`19.2%`) | 99.22% / 62.91% (`35.7%`) | 93.75% / 40.73% (`54.6%`) |
| `SlotAligned_v7_NoLAVQ` | 78.59% / 63.30% (`8.8%`) | 55.00% / 41.05% (`27.9%`) | 67.66% / 67.04% (`7.5%`) | 81.41% / 62.80% (`7.8%`) | 52.34% / 37.47% (`30.3%`) |
| `SlotAligned_v7_FixedR5` | 97.19% / 59.92% (`29.9%`) | 90.62% / 41.38% (`47.3%`) | 70.62% / 66.10% (`16.7%`) | 99.22% / 59.62% (`29.2%`) | 92.03% / 38.56% (`49.3%`) |
| `SlotAligned_v7_NoLA` | 83.12% / 63.63% (`0.0%`) | 50.78% / 38.33% (`0.0%`) | 67.50% / 65.93% (`0.0%`) | 91.09% / 63.21% (`0.0%`) | 48.59% / 34.41% (`0.0%`) |
| `SlotAligned_v7_Static_NoLA` | 85.31% / 61.53% (`0.0%`) | 45.00% / 37.94% (`0.0%`) | 69.22% / 65.55% (`0.0%`) | 88.44% / 60.70% (`0.0%`) | 40.00% / 33.93% (`0.0%`) |
| `NoVQ_lam6.0_WithLAVQ` | 92.50% / 58.99% (`26.3%`) | 81.56% / 43.33% (`47.0%`) | 71.56% / 65.02% (`13.1%`) | 95.94% / 58.37% (`25.3%`) | 82.66% / 40.82% (`49.1%`) |
| `NoVQ_lam6.0_FullNoVQ` | 79.69% / 62.35% (`8.2%`) | 44.22% / 42.69% (`26.4%`) | 73.12% / 65.42% (`7.0%`) | 84.84% / 61.70% (`7.2%`) | 45.94% / 39.26% (`28.7%`) |
| `NoVQ_lam8.0_WithLAVQ` | 94.22% / 58.01% (`24.2%`) | 83.12% / 42.67% (`45.6%`) | 74.38% / 63.29% (`12.4%`) | 96.25% / 57.29% (`23.2%`) | 84.38% / 40.19% (`47.7%`) |
| `NoVQ_lam8.0_FullNoVQ` | 83.91% / 60.80% (`8.3%`) | 48.12% / 42.04% (`26.4%`) | 73.75% / 63.69% (`7.0%`) | 86.88% / 60.11% (`7.3%`) | 46.88% / 38.61% (`28.7%`) |
| `External_DeepMLP_LagPPO_VQ` | 99.06% / 62.67% (`31.7%`) | 94.06% / 44.17% (`49.8%`) | 74.69% / 67.00% (`17.8%`) | 99.69% / 62.51% (`30.3%`) | 97.19% / 41.23% (`51.5%`) |
| `CausalExact1Batch_BnB_v2` | 96.88% / 62.19% (`39.2%`) | 85.94% / 46.43% (`57.8%`) | 67.19% / 64.97% (`19.7%`) | 96.88% / 62.70% (`36.9%`) | 87.50% / 43.99% (`59.6%`) |
| `FixedPLCPrio_LearnedRes` | 95.94% / 61.03% (`28.6%`) | 93.44% / 42.95% (`46.3%`) | 71.56% / 66.51% (`16.7%`) | 98.12% / 60.86% (`28.0%`) | 90.94% / 39.96% (`48.0%`) |
| `LinearIdx_v7_Adapt` | 95.94% / 61.28% (`50.9%`) | 85.16% / 43.61% (`61.0%`) | 65.47% / 66.08% (`29.2%`) | 97.66% / 61.02% (`50.4%`) | 88.91% / 40.96% (`62.3%`) |
| `HybridSlack_v7_Adapt` | 97.34% / 62.51% (`34.6%`) | 87.34% / 43.04% (`51.7%`) | 65.16% / 63.90% (`17.4%`) | 98.75% / 63.09% (`32.8%`) | 90.94% / 40.18% (`53.1%`) |
| `VQDPP_v7_Tuned` | 96.88% / 53.16% (`56.0%`) | 89.06% / 31.72% (`67.5%`) | 62.50% / 58.20% (`32.1%`) | 98.44% / 53.10% (`55.8%`) | 87.50% / 27.93% (`69.5%`) |
| `MLWDF_v7_Tuned` | 95.31% / 55.40% (`43.4%`) | 82.81% / 31.45% (`60.8%`) | 65.62% / 56.05% (`20.8%`) | 98.44% / 55.74% (`42.1%`) | 87.50% / 28.73% (`61.8%`) |
| `CG_StdOLLA10%` | 59.38% / 49.37% (`0.0%`) | 26.56% / 30.14% (`0.0%`) | 51.56% / 50.26% (`0.0%`) | 56.25% / 47.92% (`0.0%`) | 18.75% / 26.55% (`0.0%`) |
| `CG_URLLC_OLLA3%` | 62.50% / 52.23% (`0.0%`) | 25.00% / 32.48% (`0.0%`) | 48.44% / 53.41% (`0.0%`) | 60.94% / 51.53% (`0.0%`) | 23.44% / 29.27% (`0.0%`) |

## 4. Extensions — Multi-Regime `CausalTSCAI v2` (Cell-Wide `r: 3→5`) & Non-Ideal `NoisySR`

| Arm | `Burst` Met / AET (Trigs) | `+4.15ms` Met / AET (Trigs) | `+6.0ms` Met / AET (Trigs) | `JitterRec` Met / AET (Trigs) | `-2ms / +2ms` Trigs | `+4.15ms NoisySR` (Drops) | `+6.0ms NoisySR` (Drops) |
|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 99.69% / 43.34% (`0`) | 99.53% / 79.11% (`10387`) | 89.53% / 72.72% (`11727`) | 92.66% / 76.08% (`9524`) | `0` / `0` | 98.28% (`865`) | 86.72% (`2737`) |
| `SlotAligned_v7_NoTrack` | 99.69% / 43.34% (`0`) | 0.62% / 62.76% (`0`) | 0.78% / 60.11% (`0`) | 2.97% / 65.33% (`0`) | `0` / `0` | 0.62% (`0`) | 0.78% (`0`) |
| `CausalExact1Batch_BnB_v2` | 98.44% / 44.30% (`0`) | 98.44% / 76.74% (`1063`) | 84.38% / 71.05% (`1203`) | 90.62% / 73.60% (`961`) | — | — | — |
| `FixedPLCPrio_LearnedRes` | 100.00% / 42.56% (`0`) | 100.00% / 78.48% (`10377`) | 92.03% / 72.33% (`11738`) | 95.31% / 75.55% (`9472`) | — | — | — |
| `LinearIdx_v7_Adapt` | 98.44% / 41.85% (`0`) | 94.69% / 78.96% (`10008`) | 88.12% / 71.08% (`11378`) | 87.34% / 75.24% (`8881`) | `0` / `0` | 93.59% (`904`) | 86.25% (`2437`) |
| `HybridSlack_v7_Adapt` | 97.97% / 43.02% (`0`) | 99.06% / 76.88% (`9420`) | 79.53% / 71.76% (`11535`) | 88.91% / 74.09% (`8922`) | — | — | — |
| `VQDPP_v7_Tuned` | 98.44% / 32.82% (`0`) | 93.75% / 73.22% (`1066`) | 78.12% / 64.76% (`1181`) | 87.50% / 68.56% (`918`) | — | — | — |
| `MLWDF_v7_Tuned` | 100.00% / 33.97% (`0`) | 98.44% / 72.39% (`991`) | 89.06% / 65.93% (`1100`) | 90.62% / 68.34% (`865`) | — | — | — |
| `CG_Type1_PF` | 100.00% / 28.30% (`0`) | 1.56% / 47.62% (`0`) | 1.56% / 45.55% (`0`) | 7.81% / 51.23% (`0`) | `0` / `0` | 1.56% (`0`) | 1.56% (`0`) |

## 5. Validity Envelope — Decoupled Scaling (Fixed-Res vs Congested vs Prop.), PDCCH/Load & Multi-Horizon Rolling 5s Window

| Scenario | `SlotAligned_v7_Adapt` | `SlotAligned_v7_FixedR5` | `FixedPLCPrio_LearnedRes` | `CausalExact1Batch_BnB_v2` | `LinearIdx_v7_Adapt` | `HybridSlack_v7_Adapt` | `VQDPP_v7_Tuned` | `MLWDF_v7_Tuned` | `CG_Type1_PF` |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_res_20ue` | 97.8% / 66.0% | 100.0% / 64.0% | 100.0% / 64.8% | 100.0% / 64.3% | 95.9% / 61.7% | 93.8% / 64.9% | 96.9% / 54.4% | 100.0% / 56.1% | 100.0% / 38.1% |
| `congested_24ue` | 100.0% / 85.8% | 100.0% / 85.0% | 100.0% / 85.1% | 100.0% / 84.5% | 99.7% / 86.1% | 99.1% / 85.9% | 100.0% / 81.9% | 100.0% / 78.9% | 100.0% / 77.0% |
| `congested_32ue` | 100.0% / 81.5% | 100.0% / 81.0% | 100.0% / 81.0% | 100.0% / 81.5% | 99.4% / 82.1% | 99.7% / 83.3% | 100.0% / 80.4% | 100.0% / 73.3% | 100.0% / 67.8% |
| `scale_24ue` | 100.0% / 91.1% | 100.0% / 90.9% | 100.0% / 90.9% | 100.0% / 90.4% | 99.7% / 92.8% | 100.0% / 89.7% | 100.0% / 89.9% | 100.0% / 86.1% | 100.0% / 85.4% |
| `scale_32ue` | 100.0% / 92.6% | 100.0% / 92.6% | 100.0% / 92.6% | 100.0% / 92.4% | 99.7% / 94.8% | 100.0% / 91.5% | 100.0% / 95.8% | 100.0% / 91.2% | 100.0% / 90.9% |
| `unaligned_2hop_tsn` | 99.7% / 58.1% | 100.0% / 57.5% | 100.0% / 57.7% | 96.9% / 55.3% | 95.0% / 59.6% | 95.0% / 55.6% | 93.8% / 55.3% | 100.0% / 56.7% | 100.0% / 44.9% |
| `multicell_ici_surge` | 97.8% / 64.9% | 98.8% / 63.9% | 99.4% / 64.2% | 96.9% / 63.4% | 94.1% / 64.3% | 95.9% / 62.8% | 93.8% / 55.4% | 90.6% / 55.3% | 87.5% / 48.8% |
| `mix_plc_heavy` | 100.0% / 74.5% | 100.0% / 69.8% | 78.1% / 70.2% | 100.0% / 73.9% | 98.1% / 71.9% | 99.7% / 76.2% | 100.0% / 60.2% | 100.0% / 56.8% | 78.1% / 58.9% |
| `mix_vision_heavy` | 97.5% / 78.8% | 100.0% / 78.1% | 100.0% / 78.5% | 96.9% / 75.4% | 95.9% / 78.2% | 95.0% / 75.9% | 96.9% / 72.2% | 100.0% / 72.4% | 100.0% / 56.0% |
| `mix_bursty_exp` | 100.0% / 74.2% | 100.0% / 72.9% | 100.0% / 73.0% | 96.9% / 71.6% | 96.9% / 74.7% | 96.2% / 73.4% | 96.9% / 66.7% | 100.0% / 66.5% | 100.0% / 56.1% |

### 5B. PDCCH & Load Sweep (`NonCausal_SLAFeasible_Oracle_BnB` & `CausalExact1Batch_BnB_v2`)

| Scenario | Exog. Load | `SlotAligned_v7_Adapt` | `SlotAligned_v7_FixedR5` | `CausalExact1Batch_BnB_v2` | `LinearIdx_v7_Adapt` | `HybridSlack_v7_Adapt` | `VQDPP_v7_Tuned` | `CG_Type1_PF` | `NonCausal_SLAFeasible_Oracle_BnB` | `AsyncOnly_EDF_Ceiling` |
|---|---|---|---|---|---|---|---|---|---|---|
| `pdcch_4dci` | — | 100.0% / 80.0% | 100.0% / 78.6% | 96.9% / 77.1% | 96.9% / 79.8% | 96.6% / 78.5% | 96.9% / 72.9% | 100.0% / 60.1% | 100.0% / 93.4% | 0.0% / 96.3% |
| `pdcch_6dci` | — | 100.0% / 86.3% | 100.0% / 86.3% | 100.0% / 83.8% | 98.4% / 90.0% | 100.0% / 82.9% | 96.9% / 93.0% | 100.0% / 81.4% | 100.0% / 94.2% | 0.0% / 97.0% |
| `pdcch_8dci` | — | 100.0% / 86.8% | 100.0% / 86.8% | 100.0% / 84.1% | 98.1% / 90.2% | 100.0% / 82.8% | 93.8% / 94.0% | 100.0% / 83.3% | 100.0% / 94.3% | 0.0% / 97.0% |
| `load_0.50x` | 59.8% | 99.7% / 85.4% | 100.0% / 85.0% | 100.0% / 83.4% | 97.8% / 89.4% | 99.4% / 84.0% | 96.9% / 91.5% | 100.0% / 73.1% | 100.0% / 94.2% | 0.0% / 98.0% |
| `load_0.75x` | 67.7% | 100.0% / 83.4% | 100.0% / 82.7% | 100.0% / 81.0% | 97.5% / 85.8% | 98.4% / 81.7% | 96.9% / 82.9% | 100.0% / 67.4% | 100.0% / 94.1% | 0.0% / 97.2% |
| `load_1.00x` | 75.6% | 100.0% / 80.0% | 100.0% / 78.6% | 96.9% / 77.1% | 96.9% / 79.8% | 96.6% / 78.5% | 96.9% / 72.9% | 100.0% / 60.1% | 100.0% / 93.4% | 0.0% / 96.3% |
| `load_1.25x` | 83.5% | 99.4% / 73.3% | 100.0% / 71.5% | 93.8% / 70.9% | 95.6% / 71.3% | 95.0% / 72.3% | 96.9% / 62.1% | 100.0% / 51.5% | 100.0% / 91.3% | 0.0% / 95.2% |
| `load_1.50x` | 91.5% | 99.1% / 65.4% | 100.0% / 63.5% | 93.8% / 64.3% | 95.6% / 62.7% | 94.4% / 64.7% | 93.8% / 52.9% | 100.0% / 41.7% | 100.0% / 85.8% | 0.0% / 94.0% |

### 5C. [External Items 03 & 04] Multi-Horizon Continuous Runs (`10s / 20s`), 5s Rolling-Window SLA & Max Consecutive Misses

| Arm | Horizon | Full-Horizon Met% | Rolling-5s Window Pass% | AET% | W-UE% | Max Consec. PLC Miss (mean / max) | Max Consec. Vis Miss (mean / max) |
|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | `10000ms` | 100.00% | 100.00% | 77.02% | 72.00% | 0.94 / `1` | 1.19 / `2` |
| `SlotAligned_v7_Adapt` | `20000ms` | 100.00% | 100.00% | 76.93% | 73.18% | 0.94 / `1` | 1.25 / `2` |
| `SlotAligned_v7_FixedR5` | `10000ms` | 100.00% | 100.00% | 77.02% | 72.00% | 0.94 / `1` | 1.19 / `2` |
| `SlotAligned_v7_FixedR5` | `20000ms` | 100.00% | 100.00% | 76.93% | 73.18% | 0.94 / `1` | 1.25 / `2` |
| `FixedPLCPrio_LearnedRes` | `10000ms` | 100.00% | 100.00% | 76.24% | 71.30% | 0.69 / `1` | 1.19 / `2` |
| `FixedPLCPrio_LearnedRes` | `20000ms` | 100.00% | 100.00% | 75.99% | 72.00% | 0.75 / `1` | 1.38 / `3` |
| `CausalExact1Batch_BnB_v2` | `10000ms` | 100.00% | 100.00% | 76.35% | 73.23% | 0.88 / `2` | 1.25 / `2` |
| `CausalExact1Batch_BnB_v2` | `20000ms` | 100.00% | 100.00% | 76.25% | 73.50% | 1.00 / `2` | 1.75 / `2` |
| `LinearIdx_v7_Adapt` | `10000ms` | 100.00% | 100.00% | 77.88% | 71.51% | 1.06 / `2` | 1.25 / `2` |
| `LinearIdx_v7_Adapt` | `20000ms` | 100.00% | 100.00% | 77.33% | 70.95% | 1.06 / `2` | 1.38 / `2` |
| `CG_Type1_PF` | `10000ms` | 100.00% | 100.00% | 59.51% | 50.03% | 0.69 / `1` | 1.56 / `3` |
| `CG_Type1_PF` | `20000ms` | 100.00% | 100.00% | 59.18% | 50.30% | 0.75 / `1` | 1.88 / `3` |

### 5D. Matched `10×64` Sensitivity (`SlotAligned_v7_Adapt`)
| Scenario | Variant | All-Met% | AET% | Trigs |
|---|---|---|---|---|
| `phy_m0_sinr_nom` | `la_gain_0.85x` | 96.56% | 63.85% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.35x` | 97.03% | 62.59% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.85x` | 97.19% | 61.32% | `0` |
| `phy_m0_sinr_olla` | `la_gain_0.85x` | 86.25% | 44.21% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.35x` | 90.94% | 43.57% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.85x` | 92.66% | 43.28% | `0` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_20` | 99.53% | 79.11% | `10387` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_32` | 99.06% | 79.29% | `7923` |
| `tscai_jitter_recover` | `tscai_rp_20` | 92.66% | 76.08% | `9524` |
| `tscai_jitter_recover` | `tscai_rp_32` | 91.25% | 75.74% | `7757` |

## 6. Global Cross-Family Holm-Bonferroni Confirmatory Tests (`m = 12`, FWER <= 0.05) & Exploratory Diagnostics

### Confirmatory Global Family (`m = 12`, Single Study-Wide FWER Control)
| Contrast | Mean Diff | 95% CI | Raw `p` | Global Holm `p` | Dir > 0 & Sig (0.05) |
|---|---|---|---|---|---|
| `C01_AET_vs_CausalExactBnBv2` | +2.68 pp | [+1.88, +3.41] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C02_AET_vs_LinearIdx` | +1.44 pp | [+0.51, +2.50] pp | 0.0015 | 0.0045 | `True` |
| `C03_AET_vs_HybridSlack` | +1.71 pp | [+0.51, +2.80] pp | 0.0065 | 0.0100 | `True` |
| `C04_AET_vs_VQDPP` | +9.26 pp | [+8.25, +10.28] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C05_AET_vs_MLWDF` | +9.09 pp | [+8.22, +9.92] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C06_AET_vs_CG` | +21.39 pp | [+20.51, +22.24] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C07_OvrCut_FixedR5_minus_Adapt` | +7.89 pp | [+6.01, +10.11] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C08_Stress3_Adapt_vs_FixedR3` | +3.12 pp | [+0.89, +5.68] pp | 0.0050 | 0.0100 | `True` |
| `C09_RawMet_NoShield_vs_Shield_SameRawSel` | +4.01 pp | [+1.09, +7.76] pp | 5.00e-04 | 0.0030 | `True` |
| `C10_Pareto_AET_vs_NoVQ_lam6` | +4.63 pp | [+4.02, +5.23] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C11_PHY_CleanOLLA_Met_vs_NoLAVQ` | +35.94 pp | [+26.09, +46.25] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C12_PHY_CleanLDPC_OLLA_Met_vs_CG3` | +70.31 pp | [+59.38, +80.94] pp | < 2.5e-04 | < 3.00e-03 | `True` |

### Exploratory Mechanism & Head-to-Head Diagnostics (Reported Verbatim, NOT Holm-Adjusted)
| Diagnostic Contrast | Mean Diff | 95% CI | Raw `p` |
|---|---|---|---|
| `E01_Adapt_minus_FixedR5_AET` | +1.82 pp | [+1.32, +2.39] pp | < 2.5e-04 |
| `E02_Adapt_minus_FixedR5_Stress3` | -1.25 pp | [-2.76, +0.00] pp | 0.0505 |
| `E03_Adapt_minus_FixedR5_BLER20` | -2.19 pp | [-5.47, +0.00] pp | 0.0935 |
| `E04_Adapt_minus_RD_AET` | +1.74 pp | [+1.18, +2.29] pp | < 2.5e-04 |
| `E05_Adapt_minus_RD_Stress3` | +0.16 pp | [-1.72, +2.19] pp | 0.8900 |
| `E06_Adapt_minus_Asym_AET` | -3.97 pp | [-5.54, -2.49] pp | < 2.5e-04 |
| `E07_Adapt_minus_Asym_Stress3` | +5.05 pp | [+1.88, +8.59] pp | < 2.5e-04 |
| `E08_Adapt_minus_FixedPLCPrio_AET` | +1.38 pp | [+1.01, +1.83] pp | < 2.5e-04 |
| `E09_Adapt_minus_FixedPLCPrio_Stress3` | -2.29 pp | [-4.90, +0.26] pp | 0.0775 |
| `E10_Adapt_minus_DeepMLP_VQ_AET_5s` | +1.34 pp | [-1.25, +3.41] pp | 0.2870 |
| `E11_Adapt_minus_DeepMLP_VQ_Stress3_5s` | +4.06 pp | [+0.52, +8.33] pp | 0.0300 |
| `E12_DeepMLP_VQ_minus_NoVQ60_AET` | +8.95 pp | [+6.43, +11.75] pp | < 2.5e-04 |
| `E13_Adapt_minus_NoDeployScoreVQ_AET` | +4.58 pp | [+3.52, +5.70] pp | < 2.5e-04 |
| `E14_Adapt_minus_Naive_Stress3` | +5.89 pp | [+2.50, +9.84] pp | 5.00e-04 |
| `E15_Adapt_minus_Naive_AET` | -3.34 pp | [-4.28, -2.43] pp | < 2.5e-04 |
| `E16_Adapt_minus_UnifBack3_AET` | +3.85 pp | [+2.45, +5.27] pp | < 2.5e-04 |
| `E17_Pareto_AET_vs_NoVQ_lam8` | +6.47 pp | [+5.19, +7.73] pp | < 2.5e-04 |
| `E18_Pareto_WUE_vs_NoVQ_lam6` | +4.16 pp | [+3.07, +5.38] pp | < 2.5e-04 |
| `E19_TSCAI_415_Met_vs_NoTrack` | +98.91 pp | [+96.88, +100.00] pp | < 2.5e-04 |
| `E20_TSCAI_600_Met_vs_NoTrack` | +88.75 pp | [+81.56, +94.84] pp | < 2.5e-04 |
| `E21_TSCAI_JRec_Met_vs_NoTrack` | +89.69 pp | [+82.81, +95.47] pp | < 2.5e-04 |
| `E22_PHY_CleanOLLA_vs_StaticNoLA` | +45.94 pp | [+35.31, +57.03] pp | < 2.5e-04 |

## 7. Honest Theory (Explicit Assumptions + Empirical Gap) & Separated Training / Eval / Online Inference Latency

> **Proposition 6 Scope**: Assumes uniform step-wise conditional outage dominance P(miss_k | F_{k-1}) <= p_post across independent per-cycle HARQ attempts (stationary effective BLER) and union/independent UE aggregation. Under correlated Gauss-Markov deep fades (rho=0.85, sigma=4.2 dB), instantaneous conditional outage during deep-fade clusters exceeds stationary average BLER; hence empirical correlated-channel All-Met (e.g., ~87-88% on BLER20) falls below the idealized 100% U0 stationary proxy. The analytical value of Proposition 6 lies in quantifying the sharp U0-vs-U1 HARQ-headroom cliff (+83.9 pp) and OARC-LA recovery mechanism, NOT claiming a hard 100% correlated-fade SLA certificate.
> **Empirical Correlated-Channel `BLER20` (`SlotAligned_v7_Adapt`)**: `86.09%` (vs idealized stationary `U0` proxy `100.00%`, `U1` proxy `16.12%`).
> **Online Inference Hardware**: Python `3.12.10` on `Intel64 Family 6 Model 151 Stepping 2, GenuineIntel` (Windows 11); PDCCH prep slot budget = `500.0 µs`.

| Scale | Policy | Params / Mem | Mean (`µs`) | p50 (`µs`) | p95 (`µs`) | p99 (`µs`) | `>500 µs`% | B&B Nodes |
|---|---|---|---|---|---|---|---|---|
| `16ue_nominal` | `SlotAligned_v7_Adapt` | `225` / `3.40 KiB` | 186.8 | 182.7 | 264.6 | 378.2 | 0.24% | — |
| `16ue_nominal` | `External_DeepMLP_LagPPO_VQ` | `909` / `8.60 KiB` | 300.2 | 293.1 | 455.9 | 587.1 | 2.56% | — |
| `16ue_nominal` | `FixedPLCPrio_LearnedRes` | `225` / `3.40 KiB` | 159.0 | 157.4 | 221.5 | 316.4 | 0.23% | — |
| `16ue_nominal` | `CausalExact1Batch_BnB_v2` | `9` / `1.95 KiB` | 128.3 | 124.0 | 182.4 | 267.7 | 0.15% | 13.7 |
| `16ue_nominal` | `LinearIdx_v7_Adapt` | `40` / `1.85 KiB` | 155.4 | 151.7 | 212.3 | 319.9 | 0.16% | — |
| `16ue_nominal` | `HybridSlack_v7_Adapt` | `12` / `1.65 KiB` | 136.4 | 130.4 | 199.3 | 336.3 | 0.26% | — |
| `16ue_nominal` | `VQDPP_v7_Tuned` | `7` / `1.55 KiB` | 127.1 | 123.7 | 166.8 | 264.4 | 0.18% | — |
| `16ue_nominal` | `MLWDF_v7_Tuned` | `3` / `1.50 KiB` | 135.3 | 132.1 | 178.9 | 278.4 | 0.16% | — |
| `16ue_nominal` | `CG_Type1_PF` | `0` / `0.80 KiB` | 52.5 | 51.2 | 68.1 | 117.2 | 0.10% | — |
| `32ue_congested` | `SlotAligned_v7_Adapt` | `225` / `3.40 KiB` | 361.1 | 353.6 | 485.4 | 659.5 | 3.99% | — |
| `32ue_congested` | `External_DeepMLP_LagPPO_VQ` | `909` / `8.60 KiB` | 578.4 | 569.9 | 827.0 | 1043.8 | 71.05% | — |
| `32ue_congested` | `FixedPLCPrio_LearnedRes` | `225` / `3.40 KiB` | 287.5 | 282.6 | 385.5 | 498.3 | 0.98% | — |
| `32ue_congested` | `CausalExact1Batch_BnB_v2` | `9` / `1.95 KiB` | 222.6 | 206.9 | 311.7 | 450.2 | 0.64% | 35.1 |
| `32ue_congested` | `LinearIdx_v7_Adapt` | `40` / `1.85 KiB` | 290.8 | 284.9 | 384.3 | 549.9 | 1.49% | — |
| `32ue_congested` | `HybridSlack_v7_Adapt` | `12` / `1.65 KiB` | 298.6 | 287.8 | 423.6 | 614.3 | 2.01% | — |
| `32ue_congested` | `VQDPP_v7_Tuned` | `7` / `1.55 KiB` | 246.9 | 239.7 | 323.5 | 456.7 | 0.65% | — |
| `32ue_congested` | `MLWDF_v7_Tuned` | `3` / `1.50 KiB` | 282.7 | 275.4 | 378.7 | 565.0 | 1.80% | — |
| `32ue_congested` | `CG_Type1_PF` | `0` / `0.80 KiB` | 92.8 | 88.1 | 112.4 | 204.0 | 0.15% | — |

### 7B. Separated Offline Training vs Offline Multi-Panel Evaluation Wall-Clock Ledger (Red-Team Item 17)
- **Offline RL Training (`TRAIN [0..911]`, 960 eps/seed)**: Flagship + 2×2 `Shield×Select` (20 seeds total) = `1512.66s`; External 909-param `DeepMLP Lag-PPO` (15 seeds) = `2726.88s`.
- **Offline Rule + `BnB v2` Grid Tuning (`TRAIN [0..39]`, 160 eps/pt incl. OLLA)**: `632.56s`.
- **Offline Multi-Panel Evaluation Wall-Clock (`DEV`)**: Panel 1=`13296.26s`, Panel 2=`4157.92s`, Panel 3=`1914.93s`, Panel 4=`3512.01s` (script wall=`22966.91s`).
