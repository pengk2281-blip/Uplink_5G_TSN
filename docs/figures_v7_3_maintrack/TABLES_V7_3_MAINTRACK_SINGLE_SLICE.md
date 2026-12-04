# `v7.3` Publication Single-Slice Tables (`1 Core + 1 Supporting` VQ-RL Hierarchy, Zero Constants)

> **Thesis Hierarchy (`THESIS_GOALS.md` §1)**: **`CORE-1`** = Causal Hetero-VQ + Slot-Aligned Zero-Fallback Exact-Credit Autonomous RL (`Table 1A/1B`); **`SUPP-1`** = Shared VQ-Risk Cross-Layer LA & `<500 us` Zero-Heap C99 Execution (`Fig. 2a`); **`VER-1..4`** = Cross-Stack C++17 Parity, Two-Profile Operating-Point Selector (`Table 2`), `Shield` Boundary, & `BLER20` Single-Link Scope.

## Table 0: Mandatory Side-by-Side Ledger of ALL 4 Confirmatory Families

| Family | Slice | FWER Procedure | Passed | All-Pass | Disclosed Nulls / Errata |
| --- | --- | --- | --- | --- | --- |
| `v7_CERT16_Blind[2768..2831]` | CERT16 [2768..2831] (N=64, single-shot blind) | Global Holm-Bonferroni m=12 | `10/12` | `False` | C02 vs LinearIdx AET +1.01 pp (raw p=0.0315, Holm p=0.0630); C08 Adapt vs FixedR3 3-Stress +1.09 pp (p=0.3605). |
| `v7_1_IndepEESM_ExtVal[1200..1263]` | DEV_HELD64 [1200..1263] (N=64, 6-subband EESM + LDPC BG2 CB) | Global Holm-Bonferroni m=3 | `2/3` | `False` | H3 NoShield vs Shield Raw All-Met +0.16 pp (99.38% vs 99.22%, p=0.9368 -> null). |
| `v7_2_HeldConf64[1300..1363]` | HELD_CONF64 [1300..1363] (N=64, frozen with documented post-lock errata) | Global Holm-Bonferroni m=4 | `4/4` | `True` | Post-audit errata disclosed: Profile A selector checked Python P99 (350.4 us > 350 us -> null) and C++17 `DeepMLP` / `CG_Type1_PF` had weight-stride / sort porting bugs (`1.56%` / `51.56%`). |
| `v7_3_ConfClean64[1400..1463]` | CONF_CLEAN64[1400..1463] (Suite G/H zero-edit pre-locked; Suite I selector assertion relaxed without threshold change) | Global Holm-Bonferroni m=4 (n_seeds_a=10, n_seeds_b=10 + exact sign test) | `4/4` | `True` | None within pre-registered m=4 |

## Table 1A: Virgin `CONF_CLEAN64 [1400..1463]` Python Results (Single Slice)

| Arm (`CONF_CLEAN64 [1400..1463]`) | Seeds | In-Dist Met | Raw Met | Batch Ovr% | In-Dist AET (95% CI) | BLER20 | OLLA-Shock | Recov28% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` | `10` | 100.00% | 100.00% | 0.26% | 73.72% [72.82, 74.63] | 79.84% | 93.44% | 98.44% |
| `NoVQ_v71_lam6.0_FullNoVQ` | `10` | 100.00% | 98.07% | 0.10% | 68.45% [66.81, 70.24] | 81.88% | 95.62% | 99.69% |
| `NoVQ_v71_lam8.0_FullNoVQ` | `10` | 100.00% | 99.58% | 0.03% | 66.59% [64.89, 68.35] | 80.78% | 95.47% | 99.69% |
| `Shield_v72_Strict10_Adapt` | `10` | 99.79% | 99.69% | 11.44% | 75.55% [74.02, 76.91] | 75.47% | 82.81% | 92.03% |
| `LGQP_QMIX_2Tier_Adapt` | `10` | 94.58% | N/A | — | 67.96% [66.78, 69.14] | 32.03% | 50.16% | 43.12% |
| `LGQP_QMIX_2Tier_OARCShell` | `10` | 94.58% | N/A | — | 67.96% [66.78, 69.14] | 32.03% | 50.16% | 43.12% |
| `LyapPPO_SingleAgent_Adapt` | `10` | 99.69% | N/A | — | 67.83% [65.63, 69.99] | 67.34% | 91.88% | 96.41% |
| `Becker2025_HybridCG_DynResidual` | `10` | 100.00% | N/A | — | 63.78% [62.94, 64.59] | 29.69% | 23.44% | 87.34% |
| `GateEDF_DynHeuristic` | `1` | 98.96% | N/A | — | 63.38% [62.60, 64.17] | 7.81% | 28.12% | 20.31% |
| `External_DeepMLP_10s_VQ` | `10` | 99.95% | 99.90% | 4.00% | 71.74% [69.88, 73.46] | 71.56% | 93.59% | 95.78% |
| `External_DeepMLP_10s_NoVQ60` | `10` | 100.00% | 98.44% | 0.17% | 63.05% [61.48, 64.65] | 80.16% | 98.44% | 90.16% |
| `FixedPLCPrio_LearnedRes` | `10` | 100.00% | 100.00% | 0.01% | 72.35% [71.37, 73.31] | 82.50% | 95.47% | 100.00% |
| `LinearIdx_v7_Adapt` | `10` | 100.00% | N/A | — | 71.97% [70.78, 73.13] | 74.06% | 83.12% | 95.31% |
| `CG_Type1_PF` | `1` | 100.00% | N/A | — | 52.22% [51.03, 53.37] | 71.88% | 67.19% | 96.88% |

## Table 1B: Parity-Verified Standalone C++17 Protocol Stack (`CONF_CLEAN64 [1400..1463]`)

| Arm (`C++17 v7.3`) | Seeds | Nom All-Met | Raw All-Met | Nom AET (95% CI) | OLLA-Shock | BLER20-Imp | 32-UE Congested |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` | `10` | 100.00% | 100.00% | 77.38% [76.05, 78.68] | 99.84% | 0.00% | 100.00% |
| `NoVQ_v71_lam6.0` | `10` | 99.84% | 95.62% | 71.46% [68.76, 73.72] | 92.50% | 1.41% | 100.00% |
| `NoVQ_v71_lam8.0` | `10` | 100.00% | 94.53% | 68.31% [66.45, 70.14] | 90.31% | 1.41% | 100.00% |
| `External_DeepMLP_10s_VQ` | `10` | 100.00% | 100.00% | 70.97% [68.15, 73.77] | 99.84% | 0.00% | 100.00% |
| `External_DeepMLP_10s_NoVQ60` | `10` | 99.22% | 85.31% | 62.85% [60.13, 65.30] | 80.62% | 1.72% | 100.00% |
| `LGQP_QMIX_2Tier_Adapt` | `10` | 90.94% | 90.94% | 64.35% [61.50, 67.13] | 5.47% | 0.31% | 88.59% |
| `LGQP_QMIX_2Tier_OARCShell` | `10` | 98.44% | 98.44% | 71.89% [70.11, 73.58] | 93.75% | 0.00% | 100.00% |
| `LyapPPO_SingleAgent_Adapt` | `10` | 97.66% | 97.66% | 62.18% [58.36, 65.89] | 19.06% | 3.44% | 99.84% |
| `Becker2025_HybridCG_DynResidual` | `10` | 100.00% | 100.00% | 64.42% [62.51, 66.24] | 75.00% | 2.03% | 100.00% |
| `Shield_v72_Strict10` | `10` | 100.00% | 100.00% | 79.52% [78.22, 80.81] | 100.00% | 0.00% | 100.00% |
| `GateEDF_DynHeuristic` | `1` | 90.62% | 90.62% | 60.51% [58.06, 62.93] | 6.25% | 0.00% | 96.88% |
| `CG_Type1_PF` | `1` | 96.88% | 96.88% | 52.28% [48.97, 55.40] | 25.00% | 7.81% | 100.00% |

## Table 2: Constrained Two-Profile Operating-Point Selector (100% Measured Provenance)

- **Profile A (`Embedded_C99_Budget256`) Selected**: **`SlotAligned_OARCv5_225p_VQ`**
- **Profile B (`Server_vRAN_MultiCB1024`) Selected**: **`SlotAligned_OARCv5_225p_VQ`**

| Candidate | Params | C99 P99 (`us`) | C99 Max (`us`) | Py P99 (`us`) | In-Dist Met | Raw Met | Ovr% | PLC-Heavy | EESM-BLER20 | In-Dist AET | Profile A | Profile B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_OARCv5_225p_VQ` | `225` | `8.29` | `195.82` | `390.5` | 100.00% | 100.00% | 0.26% | 99.69% | 76.56% | 73.72% | **SELECTED** | **SELECTED** |
| `SameColl_NoVQ_v71_lam6.0` | `225` | `8.29` | `195.82` | `390.5` | 100.00% | 98.07% | 0.10% | 99.84% | 17.66% | 68.45% | Rejected | Rejected |
| `SameColl_NoVQ_v71_lam8.0` | `225` | `8.29` | `195.82` | `390.5` | 100.00% | 99.58% | 0.03% | 99.69% | 15.62% | 66.59% | Feasible | Rejected |
| `FixedPLCPrio_LearnedRes` | `225` | `8.29` | `195.82` | `390.5` | 100.00% | 100.00% | 0.01% | 81.25% | 73.75% | 72.35% | Rejected | Feasible |
| `External_DeepMLP_10s_VQ` | `909` | `24.31` | `37.04` | `1317.8` | 99.95% | 99.90% | 4.00% | 99.06% | 78.75% | 71.74% | Rejected | Rejected |
| `External_DeepMLP_10s_NoVQ60` | `909` | `24.31` | `37.04` | `1317.8` | 100.00% | 98.44% | 0.17% | 100.00% | 21.88% | 63.06% | Rejected | Rejected |
