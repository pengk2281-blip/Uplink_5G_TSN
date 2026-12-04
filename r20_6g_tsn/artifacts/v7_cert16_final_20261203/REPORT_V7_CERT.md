# v7 Audit-Closed Unified Cross-Layer Study (`OARC-v5`, CERT N=64, 10 Seeds)

- **Prior Locks Verified**: `{'frozen': 96, 'v52': 17, 'v53_dev': 22, 'v53_cert15': 18, 'v6_dev': 18, 'total': 189, 'v61_dev': 18}` | **CERT Accessed**: `True`
- **Execution Window (UTC)**: `2026-12-03T02:03:44.716005+00:00` → `2026-12-03T07:59:28.807812+00:00` | **Script Wall**: `21344.09s` (separated Training / Panel Eval / Online µs Latency in Section 7)
- **Confirmatory Verdict (`Global Holm m=12` + `Op1..Op4`)**: `Global12=False` | `Op1_InDist=True` | `Op2_Autonomy=True` | `Op3_CleanPHY=True` | `Op4_TSCAI=True` | **`ALL_V7_CONFIRMATORY_PASS=False`**

## 1. Main Arms (`OARC-v5`, Incl. `RD`, `FixedPLCPrio+Res`, External 909-Param `DeepMLP`, Non-Strawman `BnB v2` & 2×2 `Shield × Select`)

| Arm | In-Dist All-Met (95% CI) | Base-Ep Pass (`CP95`) | Slips | PLC% / Vis% | AET (95% CI) | W-UE (95% CI) | 3-Stress (95% CI) | BLER20 | OLLA-Shock | Recov28%-10s |
|---|---|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.64% / 96.57% | 74.20% [73.19, 75.13] | 65.90% [64.46, 67.36] | 91.93% [87.66, 95.89] | 83.59% | 96.41% | 95.78% |
| `SlotAligned_v7_FixedR5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.92% / 96.37% | 72.58% [71.56, 73.56] | 64.05% [62.34, 65.61] | 92.55% [88.12, 96.35] | 84.84% | 97.03% | 95.78% |
| `SlotAligned_v7_FixedR3` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.63% / 96.57% | 74.23% [73.21, 75.17] | 65.91% [64.48, 67.36] | 90.83% [86.09, 95.05] | 80.00% | 97.34% | 95.16% |
| `SlotAligned_v7_StaticR5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.92% / 96.36% | 72.59% [71.57, 73.57] | 64.08% [62.37, 65.64] | 91.41% [86.88, 95.36] | 83.75% | 95.94% | 94.53% |
| `SlotAligned_v7_NoDeployScoreVQ` | 99.22% [98.02, 100.00] | 60/64 (CP95>=86.3%) | `15/1920` | 99.70% / 95.80% | 70.02% [68.70, 71.31] | 61.90% [60.31, 63.46] | 70.31% [61.51, 78.59] | 73.44% | 68.59% | 68.91% |
| `FixedPLCPrio_LearnedRes` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.92% / 96.29% | 72.90% [71.89, 73.89] | 64.28% [62.55, 65.88] | 93.54% [89.53, 97.08] | 84.22% | 99.53% | 96.88% |
| `RD_v7_Adapt` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.68% / 97.86% | 72.26% [71.13, 73.38] | 62.57% [61.17, 63.94] | 92.34% [87.92, 96.20] | 83.44% | 97.50% | 96.09% |
| `Asym_v7_Adapt` | 99.90% [99.53, 100.00] | 63/64 (CP95>=92.8%) | `2/1920` | 99.42% / 96.12% | 78.43% [76.94, 79.99] | 70.77% [68.75, 72.96] | 88.33% [82.92, 93.28] | 77.97% | 93.28% | 93.75% |
| `NoShield_ShieldSel_v7_Adapt` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.62% / 96.57% | 74.07% [73.02, 75.10] | 65.86% [64.30, 67.39] | 91.98% [87.71, 95.89] | 83.44% | 96.56% | 95.94% |
| `Shield_RawSel_v7_Adapt` | 99.74% [99.11, 100.00] | 62/64 (CP95>=90.5%) | `5/1920` | 99.16% / 95.66% | 75.74% [74.20, 77.14] | 68.06% [66.14, 69.91] | 84.43% [78.18, 90.21] | 75.00% | 88.28% | 90.00% |
| `Shield_ShieldSel_v7_Adapt` | 99.74% [99.11, 100.00] | 62/64 (CP95>=90.5%) | `5/1920` | 99.16% / 95.60% | 76.89% [76.04, 77.73] | 69.50% [68.14, 70.79] | 82.24% [75.05, 88.85] | 74.06% | 86.25% | 86.41% |
| `Naive_Matched_v7_Adapt` | 99.74% [99.06, 100.00] | 63/64 (CP95>=92.8%) | `5/1920` | 99.39% / 96.25% | 77.82% [76.76, 78.86] | 70.26% [68.94, 71.63] | 86.09% [80.05, 91.56] | 75.16% | 90.94% | 92.19% |
| `UnifBack3_v7_Adapt` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.76% / 98.28% | 70.19% [68.75, 71.60] | 60.38% [58.75, 61.99] | 93.23% [89.06, 96.98] | 85.16% | 97.81% | 96.72% |
| `External_DeepMLP_LagPPO_VQ` | 99.90% [99.38, 100.00] | 63/64 (CP95>=92.8%) | `1/960` | 99.45% / 98.18% | 73.33% [71.37, 75.26] | 65.53% [62.63, 68.16] | 88.12% [82.40, 93.12] | 75.94% | 95.62% | 92.81% |
| `External_DeepMLP_LagPPO_NoVQ22` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/960` | 99.80% / 97.85% | 70.04% [67.58, 72.65] | 61.29% [59.55, 63.44] | 89.27% [83.44, 94.06] | 84.06% | 93.75% | 90.00% |
| `External_DeepMLP_LagPPO_NoVQ60` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/960` | 99.84% / 99.31% | 64.46% [61.82, 66.86] | 55.99% [52.73, 59.55] | 91.15% [85.83, 95.62] | 84.69% | 98.44% | 90.31% |
| `NoVQ_lam2.2_FullNoVQ` | 99.79% [99.22, 100.00] | 62/64 (CP95>=90.5%) | `4/1920` | 99.77% / 95.57% | 74.18% [72.65, 75.75] | 66.51% [64.77, 68.43] | 86.46% [80.99, 91.35] | 83.75% | 78.44% | 97.19% |
| `NoVQ_lam4.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 97.58% | 70.62% [69.65, 71.66] | 62.64% [61.01, 64.36] | — (Pareto) | — | — | — |
| `NoVQ_lam5.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 98.04% | 69.24% [68.05, 70.68] | 61.44% [59.90, 63.23] | — (Pareto) | — | — | — |
| `NoVQ_lam6.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.90% / 98.31% | 69.69% [68.63, 70.68] | 61.67% [60.54, 62.79] | 93.49% [89.79, 96.82] | 84.84% | 98.12% | 97.50% |
| `NoVQ_lam8.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.91% / 98.68% | 67.87% [66.51, 69.10] | 58.94% [57.33, 60.40] | 93.91% [90.16, 97.14] | 85.00% | 98.59% | 98.12% |
| `CausalExact1Batch_BnB_v2` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.61% / 95.87% | 72.19% [71.43, 72.90] | 67.14% [66.39, 67.88] | 88.54% [82.29, 93.75] | 81.25% | 92.19% | 92.19% |
| `LinearIdx_v7_Adapt` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.22% / 94.47% | 73.19% [72.00, 74.36] | 65.90% [64.39, 67.42] | 86.67% [81.46, 91.51] | 79.69% | 86.72% | 93.59% |
| `HybridSlack_v7_Adapt` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.53% / 97.53% | 72.70% [71.65, 73.76] | 64.25% [62.75, 65.78] | 85.89% [80.00, 91.25] | 81.72% | 92.81% | 83.12% |
| `VQDPP_v7_Tuned` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.13% / 93.87% | 65.80% [64.41, 67.11] | 55.72% [53.18, 58.18] | 82.29% [76.04, 88.54] | 70.31% | 82.81% | 93.75% |
| `MLWDF_v7_Tuned` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.79% / 95.63% | 65.02% [64.04, 65.96] | 46.39% [44.32, 48.39] | 90.10% [84.90, 94.27] | 82.81% | 90.62% | 96.88% |
| `CG_Type1_PF` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.91% / 99.31% | 53.33% [52.17, 54.47] | 43.46% [42.38, 44.56] | 82.81% [77.08, 88.54] | 73.44% | 81.25% | 93.75% |
| `NonCausal_SLAFeasible_Oracle_BnB` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.88% / 99.16% | 90.80% [90.49, 91.12] | 87.22% [86.82, 87.60] | 78.12% [70.83, 84.90] | 64.06% | 96.88% | 73.44% |

> **Note on `NonCausal_SLAFeasible_Oracle_BnB`**: Serves strictly as a 1-batch non-causal arrival-information upper bound in nominal & PDCCH/Load sweeps (`100.0%` Met, `91.01%` AET); it does NOT include `OARC-LA/DynV` link defense and is NOT a physical upper bound under `BLER20` stress.
> **[External Item 02] `BLER20` Common-Failure Physical Feasibility**: `7` episodes failed across all deployable arms; dedicated uncontested single-UE `U0` physical upper bound classifies **`6` as exogenously physically infeasible** and **`1` as potentially schedulable (contention/decision)**.

### 1B. Raw Autonomy (No-BBF), Full `10×64` CF Override Audit & Clean 2×2 `Train-Shield × Val-Select` (Item 07)

| Arm | Raw All-Met (95% CI) | Raw Slips | Raw AET | Batch Ovr% (95% CI) | Seed `[min / med / max]` (`std`) | UE-Set% | Slot-Only% | Unch. Grant% (95% CI) |
|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 100.00% (0 slips; boot deg.) | `0/1920` | 74.26% | 0.21% [0.14, 0.30] | `[0.1 / 0.2 / 0.4]` (`0.1`) | 0.09% | 0.12% | 99.89% [99.84, 99.93] |
| `SlotAligned_v7_FixedR5` | 100.00% (0 slips; boot deg.) | `0/1920` | 74.26% | 7.37% [5.59, 9.54] | `[3.9 / 6.6 / 13.3]` (`3.1`) | 3.30% | 4.07% | 96.22% [95.13, 97.12] |
| `SlotAligned_v7_FixedR3` | 100.00% (0 slips; boot deg.) | `0/1920` | 74.26% | 0.06% [0.03, 0.10] | `[0.0 / 0.1 / 0.2]` (`0.0`) | 0.02% | 0.04% | 99.97% [99.94, 99.98] |
| `RD_v7_Adapt` | 100.00% (0 slips; boot deg.) | `0/1920` | 72.30% | 0.43% [0.20, 0.77] | `[0.1 / 0.3 / 1.7]` (`0.5`) | 0.17% | 0.26% | 99.78% [99.62, 99.89] |
| `Asym_v7_Adapt` | 99.32% [97.97, 100.00] | `13/1920` | 78.80% | 4.67% [1.92, 8.15] | `[0.3 / 2.6 / 16.1]` (`5.3`) | 1.07% | 3.60% | 97.52% [95.63, 98.99] |
| `Shield_RawSel_v7_Adapt` | 97.34% [94.17, 99.43] | `51/1920` | 76.22% | 22.03% [11.79, 33.29] | `[2.5 / 11.2 / 49.5]` (`18.0`) | 4.55% | 17.47% | 88.67% [82.87, 93.90] |
| `Shield_ShieldSel_v7_Adapt` | 87.81% [67.66, 99.17] | `234/1920` | 76.79% | 29.84% [14.34, 47.23] | `[2.8 / 17.0 / 86.8]` (`27.6`) | 6.31% | 23.54% | 84.72% [75.74, 92.41] |
| `NoVQ_lam2.2_FullNoVQ` | 73.85% [60.05, 87.66] | `502/1920` | 75.11% | 3.39% [1.45, 5.46] | `[0.1 / 2.7 / 8.9]` (`3.3`) | 1.82% | 1.58% | 98.41% [97.41, 99.29] |
| `NoVQ_lam6.0_FullNoVQ` | 99.90% [99.58, 100.00] | `2/1920` | 69.72% | 0.04% [0.01, 0.11] | `[0.0 / 0.0 / 0.1]` (`0.0`) | 0.02% | 0.02% | 99.98% [99.95, 100.00] |
| `NoVQ_lam8.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | `0/1920` | 67.88% | 0.03% [0.00, 0.08] | `[0.0 / 0.0 / 0.1]` (`0.0`) | 0.01% | 0.01% | 99.99% [99.96, 100.00] |

#### Clean 10-Seed 2×2 `Train-Shield × Val-Select` Table (External Audit Item 07)
| Cell (`Train-Shield × Val-Select`) | Raw All-Met% | Full All-Met% | Full AET% | 3-Stress% |
|---|---|---|---|---|
| `NoShield × RawSel` (`SlotAligned_v7_Adapt`) | **100.00%** | 100.00% | 74.20% | 91.93% |
| `NoShield × ShieldSel` | 100.00% | 100.00% | 74.07% | 91.98% |
| `Shield × RawSel` | 97.34% | 99.74% | 75.74% | 84.43% |
| `Shield × ShieldSel` | 87.81% | 99.74% | 76.89% | 82.24% |

## 2. Core VQ Frontier Shift — 5-Point `NoVQ` Pareto + External 909-Param `DeepMLP` VQ vs NoVQ

> Accurate framing (Red-Team Item 7): VQ **shifts the efficiency–autonomy frontier** (`+5..+8 pp` AET & `+6..+9 pp` W-UE at matched `>=99.7%` Raw SLA), whereas high-penalty `NoVQ_lam8` acts as a conservative high-protection anchor trading away heavy AET for marginally higher 3-Stress.

| Policy | `lam_max` | Full Met% | Vis% (90%) | Full AET% | Full W-UE% | Raw Met% | Batch Ovr% | 3-Stress% | `SlotAligned - Policy` AET |
|---|---|---|---|---|---|---|---|---|---|
| **`SlotAligned_v7_Adapt` (225p VQ)** | `2.2` | **100.00%** | 96.57% | **74.20%** | **65.90%** | **100.00%** | **0.21%** | **91.93%** | **Reference** |
| `NoVQ_lam2.2` (225p NoVQ) | `2.2` | 99.79% | 95.57% | 74.18% | 66.51% | 73.85% | 3.39% | 86.46% | +0.02 pp [-1.80, +1.73] |
| `NoVQ_lam4` (225p NoVQ) | `4` | 100.00% | 97.58% | 70.62% | 62.64% | 97.03% | — | — | +3.57 pp [+2.78, +4.39] |
| `NoVQ_lam5` (225p NoVQ) | `5` | 100.00% | 98.04% | 69.24% | 61.43% | 96.88% | — | — | +4.96 pp [+3.57, +6.30] |
| `NoVQ_lam6` (225p NoVQ) | `6` | 100.00% | 98.31% | 69.69% | 61.67% | 99.90% | 0.04% | 93.49% | +4.51 pp [+3.89, +5.14] |
| `NoVQ_lam8` (225p NoVQ) | `8` | 100.00% | 98.68% | 67.87% | 58.94% | 100.00% | 0.03% | 93.91% | +6.33 pp [+5.09, +7.62] |
| `DeepMLP_LagPPO_VQ` (909p Ext.) | — | 99.90% | 98.18% | 73.33% | 65.53% | 99.27% | — | 88.12% | — |
| `DeepMLP_LagPPO_NoVQ2.2` (909p Ext.) | — | 100.00% | 97.85% | 70.04% | 61.29% | 93.33% | — | 89.27% | — |
| `DeepMLP_LagPPO_NoVQ6.0` (909p Ext.) | — | 100.00% | 99.31% | 64.46% | 55.99% | 96.35% | — | 91.15% | — |

## 3. Audit-Closed Continuous PHY & Abstract TS 38.214 Table 5.1.3.1-1 LDPC (Items 01 & 09 Strictly Fixed!)

> **Items 01 & 09 Closure**: Side-effect-free `observed_cqi_mcs` separated from `executed_mcs` (invalidating pre-decision diagnostic cache reads) AND unified `fb_pub_ns < cut_ns` OLLA event queue (`U0 @ batch+1`, `U1 @ batch+2`). Values show `Met% / AET% (LA% grants adjusted)`.

| Arm | `m0 SINR-Nom` | `m0 SINR-OLLA` | `m5 SINR-Nom` | `Abstract LDPC Nom` | `Abstract LDPC OLLA` |
|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 98.59% / 64.56% (`33.1%`) | 86.41% / 45.49% (`50.2%`) | 67.97% / 68.85% (`18.3%`) | 98.59% / 64.47% (`32.1%`) | 91.25% / 42.59% (`52.1%`) |
| `SlotAligned_v7_NoLAVQ` | 81.25% / 64.98% (`8.8%`) | 48.12% / 43.05% (`27.8%`) | 66.72% / 68.35% (`7.5%`) | 88.75% / 64.46% (`7.9%`) | 52.66% / 39.60% (`30.2%`) |
| `SlotAligned_v7_FixedR5` | 97.97% / 62.00% (`27.8%`) | 86.56% / 43.49% (`45.4%`) | 66.56% / 67.50% (`16.2%`) | 99.38% / 61.70% (`27.4%`) | 91.09% / 40.71% (`47.5%`) |
| `SlotAligned_v7_NoLA` | 90.62% / 65.33% (`0.0%`) | 49.38% / 40.58% (`0.0%`) | 66.41% / 67.39% (`0.0%`) | 90.62% / 64.74% (`0.0%`) | 58.91% / 36.85% (`0.0%`) |
| `SlotAligned_v7_Static_NoLA` | 87.50% / 63.19% (`0.0%`) | 44.38% / 40.21% (`0.0%`) | 66.41% / 67.09% (`0.0%`) | 89.38% / 62.42% (`0.0%`) | 49.53% / 36.34% (`0.0%`) |
| `NoVQ_lam6.0_WithLAVQ` | 94.84% / 60.96% (`23.4%`) | 78.75% / 45.19% (`45.0%`) | 72.81% / 66.21% (`12.9%`) | 95.78% / 60.31% (`22.7%`) | 83.91% / 42.75% (`46.9%`) |
| `NoVQ_lam6.0_FullNoVQ` | 88.12% / 63.73% (`8.2%`) | 42.34% / 44.79% (`26.2%`) | 71.88% / 66.55% (`7.1%`) | 87.66% / 63.07% (`7.3%`) | 47.50% / 41.75% (`28.6%`) |
| `NoVQ_lam8.0_WithLAVQ` | 95.00% / 59.87% (`21.4%`) | 82.19% / 44.34% (`43.5%`) | 75.78% / 64.57% (`12.2%`) | 97.19% / 59.23% (`20.3%`) | 87.34% / 42.00% (`45.6%`) |
| `NoVQ_lam8.0_FullNoVQ` | 88.75% / 62.11% (`8.2%`) | 44.84% / 44.02% (`26.2%`) | 74.38% / 64.84% (`7.1%`) | 88.59% / 61.27% (`7.3%`) | 48.75% / 40.97% (`28.7%`) |
| `External_DeepMLP_LagPPO_VQ` | 98.75% / 64.71% (`29.2%`) | 89.69% / 46.23% (`47.0%`) | 73.75% / 68.73% (`17.5%`) | 100.00% / 64.44% (`27.5%`) | 94.06% / 43.38% (`48.8%`) |
| `CausalExact1Batch_BnB_v2` | 95.31% / 64.22% (`34.8%`) | 85.94% / 48.34% (`54.9%`) | 65.62% / 66.62% (`19.0%`) | 100.00% / 64.28% (`33.3%`) | 87.50% / 45.39% (`56.5%`) |
| `FixedPLCPrio_LearnedRes` | 96.88% / 63.09% (`26.4%`) | 86.88% / 44.51% (`44.4%`) | 66.88% / 67.81% (`16.2%`) | 99.69% / 62.84% (`25.8%`) | 91.72% / 41.46% (`46.0%`) |
| `LinearIdx_v7_Adapt` | 97.34% / 64.12% (`47.7%`) | 83.28% / 46.05% (`58.7%`) | 67.19% / 68.28% (`28.9%`) | 98.44% / 63.99% (`47.1%`) | 86.88% / 43.36% (`60.2%`) |
| `HybridSlack_v7_Adapt` | 96.72% / 64.56% (`31.1%`) | 81.72% / 44.62% (`48.8%`) | 64.06% / 65.41% (`17.2%`) | 99.22% / 64.38% (`29.8%`) | 87.81% / 41.82% (`50.6%`) |
| `VQDPP_v7_Tuned` | 96.88% / 56.64% (`53.5%`) | 81.25% / 33.53% (`65.4%`) | 64.06% / 61.12% (`32.8%`) | 100.00% / 57.00% (`53.4%`) | 89.06% / 30.51% (`67.2%`) |
| `MLWDF_v7_Tuned` | 96.88% / 58.12% (`38.9%`) | 79.69% / 33.52% (`57.3%`) | 62.50% / 58.37% (`19.9%`) | 100.00% / 58.57% (`37.5%`) | 84.38% / 30.37% (`58.9%`) |
| `CG_StdOLLA10%` | 68.75% / 50.58% (`0.0%`) | 25.00% / 31.08% (`0.0%`) | 51.56% / 51.44% (`0.0%`) | 71.88% / 49.03% (`0.0%`) | 21.88% / 27.58% (`0.0%`) |
| `CG_URLLC_OLLA3%` | 71.88% / 53.11% (`0.0%`) | 26.56% / 34.04% (`0.0%`) | 45.31% / 55.17% (`0.0%`) | 70.31% / 52.46% (`0.0%`) | 20.31% / 30.34% (`0.0%`) |

## 4. Extensions — Multi-Regime `CausalTSCAI v2` (Cell-Wide `r: 3→5`) & Non-Ideal `NoisySR`

| Arm | `Burst` Met / AET (Trigs) | `+4.15ms` Met / AET (Trigs) | `+6.0ms` Met / AET (Trigs) | `JitterRec` Met / AET (Trigs) | `-2ms / +2ms` Trigs | `+4.15ms NoisySR` (Drops) | `+6.0ms NoisySR` (Drops) |
|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | 100.00% / 43.95% (`0`) | 98.28% / 79.36% (`10202`) | 91.25% / 73.80% (`11709`) | 97.03% / 76.49% (`9525`) | `0` / `0` | 98.28% (`990`) | 93.75% (`2653`) |
| `SlotAligned_v7_NoTrack` | 100.00% / 43.95% (`0`) | 0.00% / 63.49% (`0`) | 0.00% / 60.73% (`0`) | 2.97% / 65.70% (`0`) | `0` / `0` | 0.00% (`0`) | 0.00% (`0`) |
| `CausalExact1Batch_BnB_v2` | 100.00% / 44.73% (`0`) | 95.31% / 77.50% (`1052`) | 84.38% / 71.86% (`1199`) | 92.19% / 74.51% (`962`) | — | — | — |
| `FixedPLCPrio_LearnedRes` | 100.00% / 43.13% (`0`) | 98.44% / 78.80% (`10204`) | 90.62% / 73.17% (`11891`) | 98.44% / 75.92% (`9486`) | — | — | — |
| `LinearIdx_v7_Adapt` | 99.84% / 42.54% (`0`) | 98.59% / 79.68% (`9787`) | 91.88% / 72.22% (`11249`) | 93.12% / 76.09% (`8864`) | `0` / `0` | 98.28% (`1081`) | 91.09% (`2362`) |
| `HybridSlack_v7_Adapt` | 100.00% / 43.80% (`0`) | 93.91% / 77.09% (`9239`) | 78.12% / 72.49% (`11335`) | 90.62% / 74.69% (`8941`) | — | — | — |
| `VQDPP_v7_Tuned` | 98.44% / 34.18% (`0`) | 93.75% / 75.10% (`1036`) | 78.12% / 66.70% (`1190`) | 90.62% / 70.43% (`931`) | — | — | — |
| `MLWDF_v7_Tuned` | 100.00% / 34.64% (`0`) | 96.88% / 72.20% (`975`) | 89.06% / 67.03% (`1099`) | 96.88% / 68.85% (`864`) | — | — | — |
| `CG_Type1_PF` | 100.00% / 28.95% (`0`) | 0.00% / 49.18% (`0`) | 0.00% / 46.36% (`0`) | 3.12% / 52.48% (`0`) | `0` / `0` | 0.00% (`0`) | 0.00% (`0`) |

## 5. Validity Envelope — Decoupled Scaling (Fixed-Res vs Congested vs Prop.), PDCCH/Load & Multi-Horizon Rolling 5s Window

| Scenario | `SlotAligned_v7_Adapt` | `SlotAligned_v7_FixedR5` | `FixedPLCPrio_LearnedRes` | `CausalExact1Batch_BnB_v2` | `LinearIdx_v7_Adapt` | `HybridSlack_v7_Adapt` | `VQDPP_v7_Tuned` | `MLWDF_v7_Tuned` | `CG_Type1_PF` |
|---|---|---|---|---|---|---|---|---|---|
| `fixed_res_20ue` | 100.0% / 66.9% | 100.0% / 65.2% | 100.0% / 65.8% | 100.0% / 65.4% | 100.0% / 63.2% | 100.0% / 65.8% | 100.0% / 56.1% | 100.0% / 57.7% | 100.0% / 40.0% |
| `congested_24ue` | 100.0% / 85.8% | 100.0% / 85.0% | 100.0% / 85.1% | 100.0% / 84.1% | 100.0% / 85.8% | 100.0% / 85.8% | 100.0% / 81.5% | 100.0% / 78.6% | 100.0% / 77.4% |
| `congested_32ue` | 100.0% / 81.8% | 100.0% / 81.2% | 100.0% / 81.2% | 100.0% / 81.7% | 100.0% / 82.5% | 100.0% / 83.5% | 100.0% / 80.7% | 100.0% / 73.6% | 100.0% / 68.2% |
| `scale_24ue` | 100.0% / 91.3% | 100.0% / 91.0% | 100.0% / 91.0% | 100.0% / 90.4% | 100.0% / 92.6% | 100.0% / 89.5% | 100.0% / 89.9% | 100.0% / 86.2% | 100.0% / 85.6% |
| `scale_32ue` | 100.0% / 92.8% | 100.0% / 92.8% | 100.0% / 92.8% | 100.0% / 92.5% | 100.0% / 95.0% | 100.0% / 91.6% | 100.0% / 95.5% | 100.0% / 91.3% | 100.0% / 91.3% |
| `unaligned_2hop_tsn` | 100.0% / 58.1% | 100.0% / 57.6% | 100.0% / 57.7% | 100.0% / 55.5% | 99.4% / 60.5% | 100.0% / 55.6% | 100.0% / 57.4% | 100.0% / 58.0% | 100.0% / 46.0% |
| `multicell_ici_surge` | 92.2% / 67.3% | 96.9% / 66.0% | 94.4% / 66.4% | 90.6% / 65.4% | 86.2% / 67.1% | 84.7% / 64.8% | 81.2% / 57.5% | 90.6% / 57.4% | 78.1% / 51.4% |
| `mix_plc_heavy` | 99.7% / 75.3% | 100.0% / 71.2% | 84.4% / 71.3% | 100.0% / 73.9% | 99.4% / 72.9% | 99.7% / 76.4% | 100.0% / 60.3% | 100.0% / 54.7% | 84.4% / 60.3% |
| `mix_vision_heavy` | 100.0% / 79.6% | 100.0% / 79.0% | 100.0% / 79.3% | 100.0% / 76.2% | 100.0% / 79.6% | 100.0% / 76.9% | 100.0% / 74.8% | 100.0% / 75.1% | 100.0% / 57.6% |
| `mix_bursty_exp` | 100.0% / 75.3% | 100.0% / 74.1% | 100.0% / 74.3% | 100.0% / 73.4% | 100.0% / 76.5% | 100.0% / 74.5% | 100.0% / 69.5% | 100.0% / 67.2% | 100.0% / 58.0% |

### 5B. PDCCH & Load Sweep (`NonCausal_SLAFeasible_Oracle_BnB` & `CausalExact1Batch_BnB_v2`)

| Scenario | Exog. Load | `SlotAligned_v7_Adapt` | `SlotAligned_v7_FixedR5` | `CausalExact1Batch_BnB_v2` | `LinearIdx_v7_Adapt` | `HybridSlack_v7_Adapt` | `VQDPP_v7_Tuned` | `CG_Type1_PF` | `NonCausal_SLAFeasible_Oracle_BnB` | `AsyncOnly_EDF_Ceiling` |
|---|---|---|---|---|---|---|---|---|---|---|
| `pdcch_4dci` | — | 100.0% / 80.1% | 100.0% / 78.9% | 100.0% / 78.0% | 100.0% / 80.6% | 100.0% / 78.7% | 100.0% / 74.6% | 100.0% / 62.0% | 100.0% / 93.3% | 0.0% / 96.3% |
| `pdcch_6dci` | — | 100.0% / 86.2% | 100.0% / 86.1% | 100.0% / 83.9% | 100.0% / 90.1% | 100.0% / 82.8% | 100.0% / 93.5% | 100.0% / 82.4% | 100.0% / 94.2% | 0.0% / 97.1% |
| `pdcch_8dci` | — | 100.0% / 86.6% | 100.0% / 86.6% | 100.0% / 84.0% | 100.0% / 90.3% | 100.0% / 82.8% | 100.0% / 94.5% | 100.0% / 84.2% | 100.0% / 94.2% | 0.0% / 97.1% |
| `load_0.50x` | 59.4% | 100.0% / 85.5% | 100.0% / 85.1% | 100.0% / 83.7% | 100.0% / 89.7% | 100.0% / 84.0% | 100.0% / 92.4% | 100.0% / 73.9% | 100.0% / 94.2% | 0.0% / 98.0% |
| `load_0.75x` | 67.3% | 100.0% / 83.7% | 100.0% / 83.0% | 100.0% / 81.8% | 100.0% / 86.3% | 100.0% / 81.9% | 100.0% / 84.5% | 100.0% / 68.8% | 100.0% / 93.9% | 0.0% / 97.1% |
| `load_1.00x` | 75.2% | 100.0% / 80.1% | 100.0% / 78.9% | 100.0% / 78.0% | 100.0% / 80.6% | 100.0% / 78.7% | 100.0% / 74.6% | 100.0% / 62.0% | 100.0% / 93.3% | 0.0% / 96.3% |
| `load_1.25x` | 83.1% | 100.0% / 74.7% | 100.0% / 73.2% | 100.0% / 72.7% | 100.0% / 72.9% | 100.0% / 73.8% | 100.0% / 64.2% | 100.0% / 53.4% | 100.0% / 91.6% | 0.0% / 95.1% |
| `load_1.50x` | 91.1% | 100.0% / 67.0% | 100.0% / 65.3% | 100.0% / 65.5% | 100.0% / 64.4% | 100.0% / 66.1% | 100.0% / 54.7% | 100.0% / 43.9% | 100.0% / 86.6% | 0.0% / 94.1% |

### 5C. [External Items 03 & 04] Multi-Horizon Continuous Runs (`10s / 20s`), 5s Rolling-Window SLA & Max Consecutive Misses

| Arm | Horizon | Full-Horizon Met% | Rolling-5s Window Pass% | AET% | W-UE% | Max Consec. PLC Miss (mean / max) | Max Consec. Vis Miss (mean / max) |
|---|---|---|---|---|---|---|---|
| `SlotAligned_v7_Adapt` | `10000ms` | 100.00% | 100.00% | 78.75% | 73.32% | 0.88 / `1` | 1.12 / `2` |
| `SlotAligned_v7_Adapt` | `20000ms` | 100.00% | 100.00% | 78.60% | 74.73% | 0.88 / `1` | 1.19 / `2` |
| `SlotAligned_v7_FixedR5` | `10000ms` | 100.00% | 100.00% | 78.75% | 73.32% | 0.88 / `1` | 1.12 / `2` |
| `SlotAligned_v7_FixedR5` | `20000ms` | 100.00% | 100.00% | 78.60% | 74.73% | 0.88 / `1` | 1.19 / `2` |
| `FixedPLCPrio_LearnedRes` | `10000ms` | 100.00% | 100.00% | 77.97% | 71.49% | 0.50 / `1` | 1.12 / `2` |
| `FixedPLCPrio_LearnedRes` | `20000ms` | 100.00% | 100.00% | 77.81% | 72.96% | 0.75 / `1` | 1.25 / `2` |
| `CausalExact1Batch_BnB_v2` | `10000ms` | 100.00% | 100.00% | 78.60% | 74.63% | 0.81 / `1` | 1.25 / `2` |
| `CausalExact1Batch_BnB_v2` | `20000ms` | 100.00% | 100.00% | 78.41% | 75.96% | 1.00 / `1` | 1.69 / `3` |
| `LinearIdx_v7_Adapt` | `10000ms` | 100.00% | 100.00% | 79.91% | 72.90% | 1.06 / `2` | 1.00 / `1` |
| `LinearIdx_v7_Adapt` | `20000ms` | 100.00% | 100.00% | 79.82% | 73.45% | 1.12 / `2` | 1.06 / `2` |
| `CG_Type1_PF` | `10000ms` | 100.00% | 100.00% | 63.00% | 54.07% | 0.50 / `1` | 1.44 / `3` |
| `CG_Type1_PF` | `20000ms` | 100.00% | 100.00% | 62.95% | 54.96% | 0.75 / `1` | 1.88 / `4` |

### 5D. Matched `10×64` Sensitivity (`SlotAligned_v7_Adapt`)
| Scenario | Variant | All-Met% | AET% | Trigs |
|---|---|---|---|---|
| `phy_m0_sinr_nom` | `la_gain_0.85x` | 97.81% | 65.55% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.35x` | 98.59% | 64.56% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.85x` | 97.66% | 63.34% | `0` |
| `phy_m0_sinr_olla` | `la_gain_0.85x` | 82.34% | 45.73% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.35x` | 86.41% | 45.49% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.85x` | 88.12% | 45.17% | `0` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_20` | 98.28% | 79.36% | `10202` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_32` | 97.50% | 79.46% | `7874` |
| `tscai_jitter_recover` | `tscai_rp_20` | 97.03% | 76.49% | `9525` |
| `tscai_jitter_recover` | `tscai_rp_32` | 95.47% | 76.46% | `7796` |

## 6. Global Cross-Family Holm-Bonferroni Confirmatory Tests (`m = 12`, FWER <= 0.05) & Exploratory Diagnostics

### Confirmatory Global Family (`m = 12`, Single Study-Wide FWER Control)
| Contrast | Mean Diff | 95% CI | Raw `p` | Global Holm `p` | Dir > 0 & Sig (0.05) |
|---|---|---|---|---|---|
| `C01_AET_vs_CausalExactBnBv2` | +2.01 pp | [+1.28, +2.73] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C02_AET_vs_LinearIdx` | +1.01 pp | [+0.08, +2.04] pp | 0.0315 | 0.0630 | `False` |
| `C03_AET_vs_HybridSlack` | +1.49 pp | [+0.33, +2.58] pp | 0.0130 | 0.0390 | `True` |
| `C04_AET_vs_VQDPP` | +8.40 pp | [+7.39, +9.39] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C05_AET_vs_MLWDF` | +9.18 pp | [+8.27, +10.01] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C06_AET_vs_CG` | +20.87 pp | [+19.96, +21.75] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C07_OvrCut_FixedR5_minus_Adapt` | +7.16 pp | [+5.39, +9.25] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C08_Stress3_Adapt_vs_FixedR3` | +1.09 pp | [-1.15, +3.54] pp | 0.3605 | 0.3605 | `False` |
| `C09_RawMet_NoShield_vs_Shield_SameRawSel` | +2.66 pp | [+0.57, +5.78] pp | 0.0010 | 0.0040 | `True` |
| `C10_Pareto_AET_vs_NoVQ_lam6` | +4.51 pp | [+3.89, +5.14] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C11_PHY_CleanOLLA_Met_vs_NoLAVQ` | +38.28 pp | [+27.97, +49.06] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `C12_PHY_CleanLDPC_OLLA_Met_vs_CG3` | +70.94 pp | [+60.16, +80.94] pp | < 2.5e-04 | < 3.00e-03 | `True` |

### Exploratory Mechanism & Head-to-Head Diagnostics (Reported Verbatim, NOT Holm-Adjusted)
| Diagnostic Contrast | Mean Diff | 95% CI | Raw `p` |
|---|---|---|---|
| `E01_Adapt_minus_FixedR5_AET` | +1.61 pp | [+1.16, +2.12] pp | < 2.5e-04 |
| `E02_Adapt_minus_FixedR5_Stress3` | -0.62 pp | [-2.08, +0.89] pp | 0.4205 |
| `E03_Adapt_minus_FixedR5_BLER20` | -1.25 pp | [-3.12, +0.16] pp | 0.1265 |
| `E04_Adapt_minus_RD_AET` | +1.94 pp | [+1.34, +2.53] pp | < 2.5e-04 |
| `E05_Adapt_minus_RD_Stress3` | -0.42 pp | [-1.88, +1.04] pp | 0.5230 |
| `E06_Adapt_minus_Asym_AET` | -4.23 pp | [-5.76, -2.84] pp | < 2.5e-04 |
| `E07_Adapt_minus_Asym_Stress3` | +3.59 pp | [+0.94, +6.93] pp | 0.0055 |
| `E08_Adapt_minus_FixedPLCPrio_AET` | +1.30 pp | [+0.93, +1.75] pp | < 2.5e-04 |
| `E09_Adapt_minus_FixedPLCPrio_Stress3` | -1.61 pp | [-3.44, -0.05] pp | 0.0425 |
| `E10_Adapt_minus_DeepMLP_VQ_AET_5s` | +1.21 pp | [-1.23, +3.31] pp | 0.3445 |
| `E11_Adapt_minus_DeepMLP_VQ_Stress3_5s` | +4.17 pp | [+1.25, +7.92] pp | 0.0035 |
| `E12_DeepMLP_VQ_minus_NoVQ60_AET` | +8.87 pp | [+6.23, +11.81] pp | < 2.5e-04 |
| `E13_Adapt_minus_NoDeployScoreVQ_AET` | +4.18 pp | [+3.11, +5.24] pp | < 2.5e-04 |
| `E14_Adapt_minus_Naive_Stress3` | +5.83 pp | [+2.76, +9.64] pp | < 2.5e-04 |
| `E15_Adapt_minus_Naive_AET` | -3.63 pp | [-4.50, -2.74] pp | < 2.5e-04 |
| `E16_Adapt_minus_UnifBack3_AET` | +4.01 pp | [+2.67, +5.34] pp | < 2.5e-04 |
| `E17_Pareto_AET_vs_NoVQ_lam8` | +6.33 pp | [+5.07, +7.58] pp | < 2.5e-04 |
| `E18_Pareto_WUE_vs_NoVQ_lam6` | +4.23 pp | [+2.98, +5.58] pp | < 2.5e-04 |
| `E19_TSCAI_415_Met_vs_NoTrack` | +98.28 pp | [+94.84, +100.00] pp | < 2.5e-04 |
| `E20_TSCAI_600_Met_vs_NoTrack` | +91.25 pp | [+84.38, +96.88] pp | < 2.5e-04 |
| `E21_TSCAI_JRec_Met_vs_NoTrack` | +94.06 pp | [+88.12, +98.44] pp | < 2.5e-04 |
| `E22_PHY_CleanOLLA_vs_StaticNoLA` | +42.03 pp | [+31.56, +52.97] pp | < 2.5e-04 |

## 7. Honest Theory (Explicit Assumptions + Empirical Gap) & Separated Training / Eval / Online Inference Latency

> **Proposition 6 Scope**: Assumes uniform step-wise conditional outage dominance P(miss_k | F_{k-1}) <= p_post across independent per-cycle HARQ attempts (stationary effective BLER) and union/independent UE aggregation. Under correlated Gauss-Markov deep fades (rho=0.85, sigma=4.2 dB), instantaneous conditional outage during deep-fade clusters exceeds stationary average BLER; hence empirical correlated-channel All-Met (e.g., ~87-88% on BLER20) falls below the idealized 100% U0 stationary proxy. The analytical value of Proposition 6 lies in quantifying the sharp U0-vs-U1 HARQ-headroom cliff (+83.9 pp) and OARC-LA recovery mechanism, NOT claiming a hard 100% correlated-fade SLA certificate.
> **Empirical Correlated-Channel `BLER20` (`SlotAligned_v7_Adapt`)**: `83.59%` (vs idealized stationary `U0` proxy `100.00%`, `U1` proxy `16.12%`).
> **Online Inference Hardware**: Python `3.12.10` on `Intel64 Family 6 Model 151 Stepping 2, GenuineIntel` (Windows 11); PDCCH prep slot budget = `500.0 µs`.

| Scale | Policy | Params / Mem | Mean (`µs`) | p50 (`µs`) | p95 (`µs`) | p99 (`µs`) | `>500 µs`% | B&B Nodes |
|---|---|---|---|---|---|---|---|---|
| `16ue_nominal` | `SlotAligned_v7_Adapt` | `225` / `3.40 KiB` | 191.2 | 186.6 | 273.6 | 356.6 | 0.34% | — |
| `16ue_nominal` | `External_DeepMLP_LagPPO_VQ` | `909` / `8.60 KiB` | 313.9 | 304.9 | 483.4 | 607.1 | 3.82% | — |
| `16ue_nominal` | `FixedPLCPrio_LearnedRes` | `225` / `3.40 KiB` | 163.8 | 160.7 | 234.8 | 314.3 | 0.20% | — |
| `16ue_nominal` | `CausalExact1Batch_BnB_v2` | `9` / `1.95 KiB` | 131.2 | 127.2 | 182.6 | 254.2 | 0.13% | 13.7 |
| `16ue_nominal` | `LinearIdx_v7_Adapt` | `40` / `1.85 KiB` | 158.5 | 155.8 | 219.7 | 290.2 | 0.16% | — |
| `16ue_nominal` | `HybridSlack_v7_Adapt` | `12` / `1.65 KiB` | 138.0 | 134.1 | 196.7 | 261.1 | 0.15% | — |
| `16ue_nominal` | `VQDPP_v7_Tuned` | `7` / `1.55 KiB` | 131.8 | 127.8 | 178.4 | 262.0 | 0.16% | — |
| `16ue_nominal` | `MLWDF_v7_Tuned` | `3` / `1.50 KiB` | 139.2 | 135.9 | 189.0 | 258.3 | 0.15% | — |
| `16ue_nominal` | `CG_Type1_PF` | `0` / `0.80 KiB` | 53.9 | 52.6 | 72.8 | 118.6 | 0.10% | — |
| `32ue_congested` | `SlotAligned_v7_Adapt` | `225` / `3.40 KiB` | 370.2 | 365.8 | 497.0 | 614.9 | 4.71% | — |
| `32ue_congested` | `External_DeepMLP_LagPPO_VQ` | `909` / `8.60 KiB` | 593.9 | 585.4 | 834.3 | 974.5 | 74.98% | — |
| `32ue_congested` | `FixedPLCPrio_LearnedRes` | `225` / `3.40 KiB` | 296.9 | 292.6 | 398.4 | 487.7 | 0.83% | — |
| `32ue_congested` | `CausalExact1Batch_BnB_v2` | `9` / `1.95 KiB` | 226.1 | 212.7 | 304.6 | 386.0 | 0.36% | 35.1 |
| `32ue_congested` | `LinearIdx_v7_Adapt` | `40` / `1.85 KiB` | 298.0 | 293.0 | 392.7 | 490.5 | 0.96% | — |
| `32ue_congested` | `HybridSlack_v7_Adapt` | `12` / `1.65 KiB` | 302.2 | 295.5 | 425.3 | 519.0 | 1.41% | — |
| `32ue_congested` | `VQDPP_v7_Tuned` | `7` / `1.55 KiB` | 253.9 | 247.2 | 331.0 | 418.6 | 0.54% | — |
| `32ue_congested` | `MLWDF_v7_Tuned` | `3` / `1.50 KiB` | 285.5 | 282.4 | 369.0 | 453.9 | 0.56% | — |
| `32ue_congested` | `CG_Type1_PF` | `0` / `0.80 KiB` | 93.6 | 89.9 | 115.8 | 169.7 | 0.15% | — |

### 7B. Separated Offline Training vs Offline Multi-Panel Evaluation Wall-Clock Ledger (Red-Team Item 17)
- **Offline RL Training (`TRAIN [0..911]`, 960 eps/seed)**: Flagship + 2×2 `Shield×Select` (20 seeds total) = `1512.66s`; External 909-param `DeepMLP Lag-PPO` (15 seeds) = `2726.88s`.
- **Offline Rule + `BnB v2` Grid Tuning (`TRAIN [0..39]`, 160 eps/pt incl. OLLA)**: `632.56s`.
- **Offline Multi-Panel Evaluation Wall-Clock (`CERT`)**: Panel 1=`13041.38s`, Panel 2=`3567.24s`, Panel 3=`1646.41s`, Panel 4=`3003.74s` (script wall=`21344.09s`).
