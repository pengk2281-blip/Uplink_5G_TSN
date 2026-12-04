# `v7.3.1` Final Publication Tables (`CERT16`-Anchored, Zero New Slice, Zero Constants)

> **Anti-Inflation Benchmark Structure (`S1-4`)**: Single-shot blind **`CERT16 [2768..2831]`** (`Op1..Op4 = 4/4 True`, `Global Holm m=12: 10/12`, `ALL_V7_CONFIRMATORY_PASS = False`) is the **sole primary blind benchmark (`Table 1`)**. `DEV_HELD64` (`v7.1`), `HELD_CONF64` (`v7.2`), and `CONF_CLEAN64` (`v7.3` / `v7.3.1`, `Tables 2–3`) are reported strictly as targeted model-shift, external-baseline, and cross-stack replications.

## Table 1: Sole Primary Blind Benchmark — `CERT16 [2768..2831]` (`N=64`, Single-Shot Blind, `Global Holm m=12: 10/12`)

| Hypothesis ID | Seeds (`A vs B`) | Mean Diff (95% CI) | Ep `W/T/L` | Raw `p` | Holm `p` (`m=12`) | Sig (`0.05`) |
| --- | --- | --- | --- | --- | --- | --- |
| `C01_AET_vs_CausalExactBnBv2` | `10 vs 1` | `+2.01 pp [+1.28, +2.73]` | `63/0/1` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |
| `C02_AET_vs_LinearIdx` | `10 vs 10` | `+1.01 pp [+0.08, +2.04]` | `42/0/22` | `0.0315` | `0.0630` | **`False`** |
| `C03_AET_vs_HybridSlack` | `10 vs 10` | `+1.49 pp [+0.33, +2.58]` | `62/0/2` | `0.0130` | `0.0390` | **`True`** |
| `C04_AET_vs_VQDPP` | `10 vs 1` | `+8.40 pp [+7.39, +9.39]` | `64/0/0` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |
| `C05_AET_vs_MLWDF` | `10 vs 1` | `+9.18 pp [+8.27, +10.01]` | `64/0/0` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |
| `C06_AET_vs_CG` | `10 vs 1` | `+20.87 pp [+19.96, +21.75]` | `64/0/0` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |
| `C07_OvrCut_FixedR5_minus_Adapt` | `10 vs 10` | `+7.16 pp [+5.39, +9.25]` | `64/0/0` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |
| `C08_Stress3_Adapt_vs_FixedR3` | `10 vs 10` | `+1.09 pp [-1.15, +3.54]` | `8/48/8` | `0.3605` | `0.3605` | **`False`** |
| `C09_RawMet_NoShield_vs_Shield_SameRawSel` | `10 vs 10` | `+2.66 pp [+0.57, +5.78]` | `12/52/0` | `0.0010` | `0.0040` | **`True`** |
| `C10_Pareto_AET_vs_NoVQ_lam6` | `10 vs 10` | `+4.51 pp [+3.89, +5.14]` | `64/0/0` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |
| `C11_PHY_CleanOLLA_Met_vs_NoLAVQ` | `10 vs 10` | `+38.28 pp [+27.97, +49.06]` | `39/24/1` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |
| `C12_PHY_CleanLDPC_OLLA_Met_vs_CG3` | `10 vs 1` | `+70.94 pp [+60.16, +80.94]` | `49/14/1` | `< 2.5e-04` | `< 3.00e-03` | **`True`** |

## Table 2: Non-Noop Equal-`OARCShell` Isolation & `2x`-Budget (`1,920` eps/seed) QMIX Verification (`CONF_CLEAN64 [1400..1463]`)

| Arm (`CONF_CLEAN64 [1400..1463]`) | TRAIN Budget | In-Dist Met | Batch Ovr% | In-Dist AET | BLER20 | OLLA-Shock | EESM-OLLA | EESM-BLER20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` (`CORE-1`) | `960` eps (`1x`) | 100.00% | 0.26% | **73.72%** | 79.84% | 93.44% | 99.38% | 76.56% |
| `LGQP_QMIX_2Tier_Adapt` (Unshielded `1x`) | `960` eps (`1x`) | 94.58% | 0.00% | 67.96% | 32.03% | 50.16% | 16.88% | 4.38% |
| `LGQP_QMIX_2Tier_FullOARCShell` (Equal Shell `1x`) | `960` eps (`1x`) | 99.64% | 19.11% | 67.71% | 62.97% | 79.84% | 99.22% | 69.69% |
| `LGQP_QMIX_2Tier_2xBudget_Adapt` (Unshielded `2x`) | `1,920` eps (`2x`) | 98.75% | 0.00% | 67.78% | 32.97% | 47.81% | — | — |
| `LGQP_QMIX_2Tier_2xBudget_FullOARCShell` (Equal Shell `2x`) | `1,920` eps (`2x`) | 99.95% | 19.80% | 67.45% | 61.72% | 77.03% | 99.84% | 71.25% |

### Paired `10-vs-10` Equal-Shell & `2x`-Budget Contrasts

| Contrast | Mean Diff (95% CI) | Ep `W/T/L` | Exact Sign `p` |
| --- | --- | --- | --- |
| `Py_ZeroFallbackVQ_minus_QMIX1x_FullOARCShell_AET` | `+6.00 pp [+4.81, +7.19]` | `64/0/0` | `0.000000` |
| `Py_ZeroFallbackVQ_minus_QMIX1x_FullOARCShell_Met` | `+0.36 pp [+0.00, +1.25]` | `2/62/0` | `0.500000` |
| `Py_ZeroFallbackVQ_minus_QMIX2x_Adapt_AET` | `+5.93 pp [+5.08, +6.77]` | `64/0/0` | `0.000000` |
| `Py_ZeroFallbackVQ_minus_QMIX2x_FullOARCShell_AET` | `+6.26 pp [+5.40, +7.09]` | `64/0/0` | `0.000000` |
| `Cpp17_ZeroFallbackVQ_minus_QMIX1x_FullOARCShell_NomAET` | `+5.45 pp [+3.72, +7.23]` | `62/0/2` | `0.000000` |
| `Cpp17_ZeroFallbackVQ_minus_QMIX2x_FullOARCShell_NomAET` | `+5.92 pp [+3.89, +8.15]` | `61/0/3` | `0.000000` |

## Table 3: Repaired Standalone C++17 `v7.3.1` Stack & Reconciled `BLER20` (`CONF_CLEAN64 [1400..1463]`)

| Arm (`C++17 v7.3.1`) | Nom All-Met | Raw All-Met | Nom AET (95% CI) | OLLA-Shock | Repaired `BLER20-Imp` | `BLER20-EESM3dB` | 32-UE Congested |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` | 100.00% | 100.00% | 77.38% [76.00, 78.69] | 99.84% | **79.69%** | 80.47% | 100.00% |
| `NoVQ_v71_lam6.0` | 99.84% | 95.62% | 71.46% [68.81, 73.73] | 92.50% | **77.34%** | 21.56% | 100.00% |
| `External_DeepMLP_10s_VQ` | 100.00% | 100.00% | 70.97% [68.15, 73.74] | 99.84% | **72.50%** | 76.09% | 100.00% |
| `External_DeepMLP_10s_NoVQ60` | 99.22% | 85.31% | 62.85% [60.20, 65.44] | 80.62% | **46.56%** | 22.50% | 100.00% |
| `LGQP_QMIX_2Tier_Adapt` | 90.94% | 90.94% | 64.35% [61.41, 67.22] | 5.47% | **7.34%** | 0.31% | 88.59% |
| `LGQP_QMIX_2Tier_OARCShell_LAOnly` | 98.44% | 98.44% | 71.89% [70.13, 73.58] | 93.75% | **7.34%** | 57.19% | 100.00% |
| `LGQP_QMIX_2Tier_FullOARCShell` | 100.00% | 98.44% | 71.93% [70.21, 73.60] | 99.38% | **37.19%** | 75.47% | 100.00% |
| `LGQP_QMIX_2Tier_2xBudget_Adapt` | 91.56% | 91.56% | 62.55% [59.15, 65.81] | 5.31% | **7.03%** | 0.16% | 93.59% |
| `LGQP_QMIX_2Tier_2xBudget_FullOARCShell` | 100.00% | 99.22% | 71.46% [69.16, 73.57] | 99.53% | **31.87%** | 72.19% | 100.00% |
| `LyapPPO_SingleAgent_Adapt` | 97.66% | 97.66% | 62.18% [58.41, 65.89] | 19.06% | **25.47%** | 1.88% | 99.84% |
| `Becker2025_HybridCG_DynResidual` | 100.00% | 100.00% | 64.42% [62.44, 66.26] | 75.00% | **66.72%** | 3.91% | 100.00% |
| `GateEDF_DynHeuristic` | 90.62% | 90.62% | 60.51% [58.05, 62.92] | 6.25% | **3.12%** | 0.00% | 96.88% |
| `CG_Type1_PF` | 95.31% | 95.31% | 52.77% [49.56, 55.72] | 18.75% | **42.19%** | 0.00% | 100.00% |
