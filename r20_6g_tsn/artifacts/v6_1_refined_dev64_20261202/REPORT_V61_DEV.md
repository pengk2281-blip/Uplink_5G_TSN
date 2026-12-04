# v6.1 Core-Refined Unified Cross-Layer Study (`OARC-v4.6`, DEV N=64, 10 Seeds)

- **Prior Locks Verified**: `171/171` untouched (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15 + `18` v6 DEV)
- **CERT Accessed**: `False` | **Elapsed**: `32.86s`
- **Core Contribution (1 Primary + 1 Support)**:
  - **Primary (RL + VQ)**: Barrier-free `Slot-Aligned AsymCredit-VQ-CPPO` (`225` params) breaking the open-loop `NoVQ` safety-efficiency cliff & Shield Addiction;
  - **Support (Causal Risk-Adaptive Execution)**: `OARC-v4.6` symmetric Freedman risk-adaptive barrier (`r_min = 3` nominal -> `r_stress = 5` on `link_stress`, zero permanent batch-0 PLC takeover) + pure-dynamic `OARC-LA v2`.
- **4 Powered Gates**: `Core=False` | `VQ_Pareto_Credit=False` | `PHY_AbstractLDPC=False` | `Ext_TSCAI=False` | **`ALL_4_V61_GATES_PASS=False`**

## 1. Core Claim — Unified Main In-Dist (with Per-Class PLC/Vision), 3-Stress & True RL Autonomy (`OARC-v4.6`)

| Arm | In-Dist All-Met (95% CI) | Base-Ep Pass (`CP95`) | Slips | PLC% / Vis% | AET (95% CI) | W-UE (95% CI) | 3-Stress (95% CI) | BLER20 | OLLA-Shock | Recov28%-10s |
|---|---|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v61_Adapt` | 99.74% [99.06, 100.00] | 63/64 (CP95>=92.8%) | `5/1920` | 99.60% / 96.31% | 75.41% [74.37, 76.48] | 67.29% [65.98, 68.59] | 91.61% [87.19, 95.62] | 83.59% | 98.12% | 93.12% |
| `SlotAligned_v61_FixedR5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 96.07% | 73.30% [72.35, 74.25] | 64.83% [63.50, 66.15] | 92.55% [88.39, 96.30] | 87.66% | 96.88% | 93.12% |
| `SlotAligned_v61_FixedR3` | 99.74% [99.06, 100.00] | 63/64 (CP95>=92.8%) | `5/1920` | 99.59% / 96.31% | 75.45% [74.39, 76.52] | 67.35% [66.01, 68.66] | 87.86% [82.92, 92.50] | 72.50% | 98.59% | 92.50% |
| `SlotAligned_v61_StaticR5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 96.07% | 73.30% [72.36, 74.25] | 64.83% [63.51, 66.16] | 90.68% [85.94, 94.95] | 84.84% | 95.78% | 91.41% |
| `Asym_v61_Adapt` | 99.01% [96.93, 100.00] | 62/64 (CP95>=90.5%) | `19/1920` | 99.39% / 95.88% | 77.83% [76.28, 79.43] | 69.87% [67.72, 72.17] | 86.67% [80.78, 92.14] | 76.88% | 92.50% | 90.62% |
| `Shield_v61_Adapt` | 98.49% [95.94, 100.00] | 61/64 (CP95>=88.3%) | `29/1920` | 99.11% / 95.03% | 78.17% [76.94, 79.35] | 71.71% [70.33, 73.10] | 80.10% [72.92, 86.56] | 73.12% | 87.81% | 79.38% |
| `Shield_v61_FixedR5` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.89% / 95.14% | 75.63% [74.39, 76.79] | 69.10% [67.71, 70.46] | 85.99% [80.26, 91.20] | 87.03% | 91.56% | 79.38% |
| `Naive_Matched_v61_Adapt` | 98.70% [96.20, 100.00] | 62/64 (CP95>=90.5%) | `25/1920` | 99.36% / 96.03% | 77.20% [76.07, 78.30] | 69.36% [67.87, 70.78] | 85.83% [79.69, 91.30] | 74.53% | 92.50% | 90.47% |
| `UnifBack3_v61_Adapt` | 99.90% [99.38, 100.00] | 63/64 (CP95>=92.8%) | `2/1920` | 99.73% / 98.07% | 70.01% [68.57, 71.43] | 59.62% [57.97, 61.35] | 92.71% [88.49, 96.41] | 85.00% | 98.91% | 94.22% |
| `NoVQ_lam2.2_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.72% / 95.31% | 73.54% [72.08, 75.11] | 65.65% [63.96, 67.45] | — (Pareto) | — | — | — |
| `NoVQ_lam4.0_FullNoVQ` | 99.95% [99.69, 100.00] | 63/64 (CP95>=92.8%) | `1/1920` | 99.86% / 97.33% | 70.20% [69.23, 71.26] | 62.03% [60.31, 63.89] | — (Pareto) | — | — | — |
| `NoVQ_lam5.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.86% / 97.84% | 68.85% [67.69, 70.28] | 60.89% [59.35, 62.73] | — (Pareto) | — | — | — |
| `NoVQ_lam6.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.88% / 98.15% | 69.24% [68.16, 70.21] | 61.19% [60.18, 62.35] | 91.98% [87.76, 95.68] | 83.91% | 95.31% | 96.72% |
| `NoVQ_lam8.0_FullNoVQ` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/1920` | 99.88% / 98.53% | 67.39% [66.01, 68.63] | 58.49% [56.98, 60.00] | 93.07% [89.22, 96.46] | 84.53% | 97.50% | 97.19% |
| `CausalExact1Batch_BnB` | 97.92% [94.79, 100.00] | 61/64 (CP95>=88.3%) | `4/192` | 99.09% / 93.85% | 74.19% [73.24, 75.12] | 69.41% [68.46, 70.35] | 56.77% [48.96, 64.58] | 57.81% | 26.56% | 85.94% |
| `LinearIdx_v61_Adapt` | 98.96% [96.88, 100.00] | 62/64 (CP95>=90.5%) | `20/1920` | 99.20% / 94.27% | 72.42% [71.26, 73.62] | 64.96% [63.42, 66.53] | 84.11% [77.92, 89.95] | 76.88% | 85.00% | 90.47% |
| `HybridSlack_v61_Adapt` | 99.06% [97.24, 100.00] | 62/64 (CP95>=90.5%) | `18/1920` | 99.51% / 97.27% | 72.15% [71.05, 73.27] | 63.45% [61.90, 65.00] | 85.83% [80.31, 90.89] | 79.69% | 94.53% | 83.28% |
| `VQDPP_v61_Tuned` | 98.44% [95.83, 100.00] | 62/64 (CP95>=90.5%) | `3/192` | 99.10% / 93.06% | 67.30% [65.83, 68.74] | 57.01% [54.86, 59.12] | 75.00% [67.19, 81.77] | 59.38% | 75.00% | 90.62% |
| `MLWDF_v61_Tuned` | 99.48% [98.44, 100.00] | 63/64 (CP95>=92.8%) | `1/192` | 99.57% / 94.09% | 69.62% [68.63, 70.57] | 51.36% [49.21, 53.47] | 76.56% [69.79, 82.81] | 71.88% | 64.06% | 93.75% |
| `CG_Type1_PF` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.89% / 99.21% | 52.47% [51.44, 53.48] | 42.20% [40.98, 43.39] | 79.69% [73.44, 85.42] | 75.00% | 67.19% | 96.88% |
| `NonCausal_SLAFeasible_Oracle_BnB` | 100.00% (0 slips; boot deg.) | 64/64 (CP95>=95.4%) | `0/192` | 99.88% / 99.20% | 91.01% [90.76, 91.24] | 87.29% [87.00, 87.58] | 76.04% [68.75, 82.81] | 59.38% | 98.44% | 70.31% |

### 1B. Raw Autonomy (No-BBF) & Full `10 seeds x 64 eps` Counterfactual Override Audit

| Arm | Raw All-Met (95% CI) | Raw Slips | Raw AET | Batch Ovr% (95% CI) | Seed `[min / med / max]` (`std`) | UE-Set% | Slot-Only% | Unch. Grant% (95% CI) |
|---|---|---|---|---|---|---|---|---|
| `SlotAligned_v61_Adapt` | 99.79% [99.22, 100.00] | `4/1920` | 75.50% | 0.47% [0.28, 0.72] | `[0.1 / 0.4 / 1.2]` (`0.3`) | 0.22% | 0.26% | 99.75% [99.63, 99.85] |
| `SlotAligned_v61_FixedR5` | 99.79% [99.22, 100.00] | `4/1920` | 75.50% | 14.05% [8.97, 20.50] | `[3.5 / 12.2 / 38.3]` (`10.0`) | 6.16% | 7.89% | 92.98% [89.96, 95.49] |
| `SlotAligned_v61_FixedR3` | 99.79% [99.22, 100.00] | `4/1920` | 75.50% | 0.26% [0.10, 0.47] | `[0.0 / 0.2 / 0.9]` (`0.3`) | 0.12% | 0.14% | 99.87% [99.76, 99.95] |
| `Asym_v61_Adapt` | 98.80% [96.82, 100.00] | `23/1920` | 78.18% | 4.64% [1.88, 8.32] | `[0.2 / 2.8 / 16.3]` (`5.4`) | 1.12% | 3.52% | 97.55% [95.64, 99.01] |
| `Shield_v61_Adapt` | 68.02% [49.90, 83.33] | `614/1920` | 78.15% | 33.44% [21.72, 44.76] | `[4.4 / 37.8 / 61.7]` (`19.9`) | 10.57% | 22.88% | 83.82% [78.26, 89.57] |
| `NoVQ_lam6.0_FullNoVQ` | 99.74% [99.17, 100.00] | `5/1920` | 69.28% | 0.08% [0.00, 0.27] | `[0.0 / 0.0 / 0.4]` (`0.1`) | 0.04% | 0.04% | 99.95% [99.86, 100.00] |
| `NoVQ_lam8.0_FullNoVQ` | 99.74% [99.06, 100.00] | `5/1920` | 67.42% | 0.07% [0.00, 0.23] | `[0.0 / 0.0 / 0.5]` (`0.1`) | 0.03% | 0.04% | 99.96% [99.87, 100.00] |

## 2. Core VQ Proof — Complete 5-Point Same-Collector `NoVQ` Pareto Frontier (`lam_max in {2.2, 4.0, 5.0, 6.0, 8.0}`, 10 Seeds Each)

| Policy | `lam_max` | Full All-Met% | PLC% | Vision% (SLA=90%) | Full AET% | Full W-UE% | Raw All-Met% | Raw AET% | `SlotAligned - NoVQ` AET (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| **`SlotAligned_v61_Adapt` (VQ)** | `2.2` (VQ) | **99.74%** | 99.60% | **96.31%** | **75.41%** | **67.29%** | **99.79%** | **75.50%** | **Reference** |
| `NoVQ_lam2.2` (No VQ) | `2.2` | 100.00% | 99.72% | 95.31% | 73.54% | 65.65% | 70.99% | 74.65% | +1.87 pp [+0.11, +3.69] |
| `NoVQ_lam4` (No VQ) | `4` | 99.95% | 99.86% | 97.33% | 70.20% | 62.03% | 95.10% | 70.43% | +5.21 pp [+4.31, +6.16] |
| `NoVQ_lam5` (No VQ) | `5` | 100.00% | 99.86% | 97.84% | 68.85% | 60.89% | 96.56% | 69.02% | +6.56 pp [+4.79, +8.16] |
| `NoVQ_lam6` (No VQ) | `6` | 100.00% | 99.88% | 98.15% | 69.23% | 61.19% | 99.74% | 69.28% | +6.18 pp [+5.37, +7.05] |
| `NoVQ_lam8` (No VQ) | `8` | 100.00% | 99.88% | 98.53% | 67.39% | 58.49% | 99.74% | 67.42% | +8.02 pp [+6.80, +9.33] |

## 3. Supporting Claim — Continuous PHY, Abstract 3GPP TS 38.214 Table 5.1.3.1-1 LDPC Link & Clean 2x2 VQ Factorial

> Note: `Abstract LDPC` uses the modulation ladder of 3GPP TS 38.214 Table 5.1.3.1-1 (MCS 0..20) with literature-motivated single-SINR waterfall thresholds (`alpha=2.60 dB^-1`) and analytical IR-HARQ gain (`3.8*log2(attempt)` dB) — an analytical link abstraction, NOT bit-level LDPC/EESM decoding.

| Arm | `m0 SINR-Nom` Met / AET | `m0 SINR-OLLA` Met / AET | `m5 SINR-Nom` Met / AET | `Abstract LDPC Nom` Met / AET | `Abstract LDPC OLLA` Met / AET |
|---|---|---|---|---|---|
| `SlotAligned_v61_Adapt` | 97.19% / 64.84% | 92.81% / 44.67% | 71.72% / 70.60% | 100.00% / 64.08% | 94.69% / 41.67% |
| `SlotAligned_v61_NoLAVQ` | 83.59% / 66.53% | 53.59% / 42.30% | 70.31% / 70.32% | 87.50% / 64.46% | 53.12% / 38.70% |
| `SlotAligned_v61_FixedR5` | 96.88% / 61.66% | 91.09% / 42.48% | 73.12% / 68.83% | 99.06% / 60.71% | 93.12% / 39.47% |
| `SlotAligned_v61_NoLA` | 87.97% / 66.86% | 53.59% / 38.86% | 69.22% / 69.58% | 91.72% / 64.76% | 47.81% / 34.68% |
| `SlotAligned_v61_Static_NoLA` | 88.59% / 64.22% | 45.78% / 37.91% | 71.25% / 68.72% | 89.22% / 61.91% | 40.47% / 33.56% |
| `NoVQ_lam6.0_WithLAVQ` | 91.72% / 59.71% | 80.62% / 43.37% | 72.34% / 66.25% | 95.00% / 58.44% | 82.03% / 41.04% |
| `NoVQ_lam6.0_FullNoVQ` | 83.12% / 63.82% | 48.59% / 42.98% | 72.19% / 66.65% | 83.28% / 61.83% | 47.50% / 39.55% |
| `NoVQ_lam8.0_WithLAVQ` | 92.50% / 58.79% | 82.66% / 42.81% | 73.91% / 64.55% | 96.56% / 57.42% | 85.31% / 40.32% |
| `NoVQ_lam8.0_FullNoVQ` | 85.00% / 62.05% | 50.47% / 42.35% | 74.53% / 64.92% | 87.66% / 60.25% | 47.97% / 39.03% |
| `CausalExact1Batch_BnB` | 78.12% / 65.55% | 70.31% / 49.87% | 60.94% / 71.06% | 81.25% / 65.47% | 64.06% / 47.19% |
| `LinearIdx_v61_Adapt` | 94.69% / 61.29% | 85.94% / 43.85% | 66.25% / 67.48% | 97.19% / 60.99% | 89.38% / 41.15% |
| `HybridSlack_v61_Adapt` | 96.56% / 63.90% | 85.31% / 43.13% | 66.09% / 65.54% | 99.06% / 63.23% | 90.16% / 40.21% |
| `VQDPP_v61_Tuned` | 90.62% / 52.76% | 84.38% / 34.76% | 59.38% / 63.03% | 95.31% / 52.72% | 90.62% / 30.97% |
| `MLWDF_v61_Tuned` | 87.50% / 56.67% | 78.12% / 35.96% | 57.81% / 62.72% | 95.31% / 56.43% | 82.81% / 33.15% |
| `CG_StdOLLA10%` | 56.25% / 50.88% | 23.44% / 29.97% | 51.56% / 52.01% | 54.69% / 47.95% | 23.44% / 26.54% |
| `CG_URLLC_OLLA3%` | 64.06% / 53.79% | 25.00% / 32.56% | 51.56% / 54.92% | 60.94% / 51.46% | 23.44% / 29.30% |

## 4. Extensions — Multi-Regime `CausalTSCAI v2` & Non-Ideal Control-Plane `NoisySR` (`15%` Drop + `5 ms` Delay)

| Arm | `Burst` Met / AET (Trigs) | `+4.15ms` Met / AET (Trigs) | `+6.0ms` Met / AET (Trigs) | `JitterRec` Met / AET (Trigs) | `-2ms` / `+2ms` Trigs | `+4.15ms NoisySR` Met (Drops) | `+6.0ms NoisySR` Met (Drops) |
|---|---|---|---|---|---|---|---|
| `SlotAligned_v61_Adapt` | 99.38% / 44.02% (`0`) | 96.72% / 81.11% (`9480`) | 90.47% / 76.18% (`12491`) | 90.00% / 78.66% (`9176`) | `0` / `0` | 96.41% (`1538`) | 88.12% (`2781`) |
| `SlotAligned_v61_NoTrack` | 99.38% / 44.02% (`0`) | 1.09% / 65.32% (`0`) | 1.56% / 60.95% (`0`) | 4.69% / 67.71% (`0`) | `0` / `0` | 1.09% (`0`) | 1.56% (`0`) |
| `CausalExact1Batch_BnB` | 96.88% / 44.42% (`0`) | 89.06% / 81.19% (`1088`) | 65.62% / 76.00% (`1330`) | 75.00% / 78.08% (`1030`) | — | — | — |
| `LinearIdx_v61_Adapt` | 98.44% / 41.85% (`0`) | 92.81% / 79.30% (`9723`) | 87.19% / 72.71% (`12634`) | 82.50% / 75.82% (`9137`) | `0` / `0` | 92.81% (`1880`) | 84.69% (`2443`) |
| `HybridSlack_v61_Adapt` | 97.97% / 43.02% (`0`) | 97.03% / 77.19% (`8033`) | 80.47% / 73.71% (`12230`) | 86.72% / 75.16% (`8777`) | — | — | — |
| `VQDPP_v61_Tuned` | 96.88% / 35.04% (`0`) | 84.38% / 78.26% (`1038`) | 65.62% / 69.08% (`1189`) | 70.31% / 72.63% (`929`) | — | — | — |
| `MLWDF_v61_Tuned` | 98.44% / 37.82% (`0`) | 96.88% / 77.75% (`968`) | 87.50% / 72.85% (`1102`) | 93.75% / 74.48% (`856`) | — | — | — |
| `CG_Type1_PF` | 100.00% / 28.30% (`0`) | 1.56% / 47.62% (`0`) | 1.56% / 45.55% (`0`) | 7.81% / 51.23% (`0`) | `0` / `0` | 1.56% (`0`) | 1.56% (`0`) |

## 5. Validity Envelope — Congested Large-Scale (`24/32 UE`), ExtVal & PDCCH/Load (with SLA-Feasible Oracle & Exact 1-Batch B&B)

| Scenario | `SlotAligned_v61_Adapt` | `SlotAligned_v61_FixedR5` | `CausalExact1Batch_BnB` | `LinearIdx_v61_Adapt` | `HybridSlack_v61_Adapt` | `VQDPP_v61_Tuned` | `MLWDF_v61_Tuned` | `CG_Type1_PF` |
|---|---|---|---|---|---|---|---|---|
| `congested_24ue` | 100.0% / 87.0% | 100.0% / 85.4% | 96.9% / 86.8% | 99.7% / 86.1% | 99.1% / 85.9% | 96.9% / 84.1% | 100.0% / 82.8% | 100.0% / 77.0% |
| `congested_32ue` | 100.0% / 83.9% | 100.0% / 82.3% | 96.9% / 83.3% | 99.4% / 82.1% | 99.7% / 83.3% | 96.9% / 82.1% | 100.0% / 77.2% | 100.0% / 67.8% |
| `scale_20ue` | 98.1% / 66.8% | 100.0% / 64.5% | 93.8% / 65.2% | 95.9% / 61.7% | 93.8% / 64.9% | 90.6% / 55.2% | 100.0% / 59.4% | 100.0% / 38.1% |
| `scale_24ue` | 100.0% / 91.8% | 100.0% / 91.3% | 100.0% / 92.9% | 99.7% / 92.8% | 100.0% / 89.7% | 96.9% / 92.4% | 100.0% / 89.8% | 100.0% / 85.4% |
| `scale_32ue` | 100.0% / 93.0% | 100.0% / 92.9% | 100.0% / 93.2% | 99.7% / 94.8% | 100.0% / 91.5% | 100.0% / 96.5% | 100.0% / 93.3% | 100.0% / 90.9% |
| `unaligned_2hop_tsn` | 100.0% / 59.7% | 100.0% / 59.0% | 90.6% / 57.6% | 95.0% / 59.6% | 95.0% / 55.6% | 90.6% / 57.9% | 100.0% / 60.8% | 100.0% / 44.9% |
| `multicell_ici_surge` | 97.2% / 66.3% | 98.4% / 65.1% | 71.9% / 66.1% | 94.1% / 64.3% | 95.9% / 62.8% | 81.2% / 57.0% | 71.9% / 58.1% | 87.5% / 48.8% |
| `mix_plc_heavy` | 100.0% / 75.6% | 100.0% / 69.5% | 90.6% / 74.5% | 98.1% / 71.9% | 99.7% / 76.2% | 96.9% / 62.5% | 100.0% / 63.5% | 78.1% / 58.9% |
| `mix_vision_heavy` | 97.5% / 80.8% | 100.0% / 80.2% | 93.8% / 79.7% | 95.9% / 78.2% | 95.0% / 75.9% | 93.8% / 75.9% | 96.9% / 77.1% | 100.0% / 56.0% |
| `mix_bursty_exp` | 98.8% / 76.3% | 100.0% / 74.5% | 93.8% / 75.5% | 96.9% / 74.7% | 96.2% / 73.4% | 93.8% / 70.8% | 100.0% / 72.7% | 100.0% / 56.1% |

### 5B. PDCCH & Load Sweep (`NonCausal_SLAFeasible_Oracle_BnB` & `CausalExact1Batch_BnB`)

| Scenario | Exog. Load | `SlotAligned_v61_Adapt` | `SlotAligned_v61_FixedR5` | `CausalExact1Batch_BnB` | `LinearIdx_v61_Adapt` | `HybridSlack_v61_Adapt` | `VQDPP_v61_Tuned` | `CG_Type1_PF` | `NonCausal_SLAFeasible_Oracle_BnB` | `AsyncOnly_EDF_Ceiling` |
|---|---|---|---|---|---|---|---|---|---|---|
| `pdcch_4dci` | — | 100.0% / 81.6% | 100.0% / 79.8% | 93.8% / 81.2% | 96.9% / 79.8% | 96.6% / 78.5% | 93.8% / 76.6% | 100.0% / 60.1% | 100.0% / 93.4% | 0.0% / 96.3% |
| `pdcch_6dci` | — | 100.0% / 87.1% | 100.0% / 86.9% | 100.0% / 86.3% | 98.4% / 90.0% | 100.0% / 82.9% | 96.9% / 94.3% | 100.0% / 81.4% | 100.0% / 94.2% | 0.0% / 97.0% |
| `pdcch_8dci` | — | 100.0% / 87.3% | 100.0% / 87.3% | 100.0% / 86.3% | 98.1% / 90.2% | 100.0% / 82.8% | 93.8% / 94.7% | 100.0% / 83.3% | 100.0% / 94.3% | 0.0% / 97.0% |
| `load_0.50x` | 59.8% | 99.4% / 86.5% | 100.0% / 85.8% | 96.9% / 86.7% | 97.8% / 89.4% | 99.4% / 84.0% | 96.9% / 94.5% | 100.0% / 73.1% | 100.0% / 94.2% | 0.0% / 98.0% |
| `load_0.75x` | 67.7% | 100.0% / 85.0% | 100.0% / 83.8% | 96.9% / 85.8% | 97.5% / 85.8% | 98.4% / 81.7% | 93.8% / 87.7% | 100.0% / 67.4% | 100.0% / 94.1% | 0.0% / 97.2% |
| `load_1.00x` | 75.6% | 100.0% / 81.6% | 100.0% / 79.8% | 93.8% / 81.2% | 96.9% / 79.8% | 96.6% / 78.5% | 93.8% / 76.6% | 100.0% / 60.1% | 100.0% / 93.4% | 0.0% / 96.3% |
| `load_1.25x` | 83.5% | 98.1% / 75.0% | 100.0% / 72.9% | 93.8% / 73.5% | 95.6% / 71.3% | 95.0% / 72.3% | 93.8% / 64.8% | 100.0% / 51.5% | 100.0% / 91.3% | 0.0% / 95.2% |
| `load_1.50x` | 91.5% | 98.4% / 66.8% | 100.0% / 64.3% | 93.8% / 65.3% | 95.6% / 62.7% | 94.4% / 64.7% | 93.8% / 54.4% | 100.0% / 41.7% | 100.0% / 85.8% | 0.0% / 94.0% |

### 5C. Matched `10 seeds x 64 eps` Hyperparameter Sensitivity (`SlotAligned_v61_Adapt`)

| Scenario | Variant | All-Met% | AET% | Trigs |
|---|---|---|---|---|
| `phy_m0_sinr_nom` | `la_gain_0.85x` | 96.25% | 66.03% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.35x` | 97.19% | 64.84% | `0` |
| `phy_m0_sinr_nom` | `la_gain_1.85x` | 97.19% | 63.12% | `0` |
| `phy_m0_sinr_olla` | `la_gain_0.85x` | 86.41% | 45.39% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.35x` | 92.81% | 44.67% | `0` |
| `phy_m0_sinr_olla` | `la_gain_1.85x` | 93.44% | 44.36% | `0` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_20` | 96.72% | 81.11% | `9480` |
| `nonbler_periodic_tscai_drift` | `tscai_rp_32` | 97.81% | 81.32% | `7055` |
| `tscai_jitter_recover` | `tscai_rp_20` | 90.00% | 78.66% | `9176` |
| `tscai_jitter_recover` | `tscai_rp_32` | 89.69% | 78.49% | `7587` |

## 6. Honest Theory (Explicit Assumptions + Empirical Correlated-Fade Gap) & Runtime / Training Cost Ledger

> **Proposition 6 Scope**: Assumes uniform step-wise conditional outage dominance P(miss_k | F_{k-1}) <= p_post across independent per-cycle HARQ attempts (stationary effective BLER) and union/independent UE aggregation. Under correlated Gauss-Markov deep fades (rho=0.85, sigma=4.2 dB), instantaneous conditional outage during deep-fade clusters exceeds stationary average BLER; hence empirical correlated-channel All-Met (e.g., ~87-88% on BLER20) falls below the idealized 100% U0 stationary proxy. The analytical value of Proposition 6 lies in quantifying the sharp U0-vs-U1 HARQ-headroom cliff (+83.9 pp) and OARC-LA recovery mechanism, NOT claiming a hard 100% correlated-fade SLA certificate.
> **Empirical Correlated-Channel `BLER20` All-Met (`SlotAligned_v61_Adapt`)**: `83.59%` (vs idealized stationary i.i.d. `U0` proxy `100.00%`, `U1` proxy `16.12%`).

| Scale | Policy | Params / Mem | Mean (`us`) | p50 (`us`) | p95 (`us`) | p99 (`us`) | B&B Nodes/Batch |
|---|---|---|---|---|---|---|---|
| `16ue_nominal` | `SlotAligned_v61_Adapt` | `225` / `3.40 KiB` | 182.2 | 176.8 | 264.8 | 385.9 | — |
| `16ue_nominal` | `SlotAligned_v6_r5` | `225` / `3.40 KiB` | 183.4 | 179.4 | 261.9 | 367.3 | — |
| `16ue_nominal` | `CausalExact1Batch_BnB` | `8` / `1.90 KiB` | 122.3 | 117.1 | 170.7 | 290.6 | 15.3 |
| `16ue_nominal` | `LinearIdx_v61_Adapt` | `40` / `1.85 KiB` | 154.1 | 150.2 | 212.3 | 339.2 | — |
| `16ue_nominal` | `HybridSlack_v61_Adapt` | `12` / `1.65 KiB` | 132.3 | 127.0 | 191.5 | 316.1 | — |
| `16ue_nominal` | `VQDPP_v61_Adapt` | `7` / `1.55 KiB` | 126.0 | 122.5 | 170.5 | 261.9 | — |
| `16ue_nominal` | `MLWDF_v61_Adapt` | `3` / `1.50 KiB` | 141.5 | 137.1 | 195.7 | 305.8 | — |
| `16ue_nominal` | `CG_Type1_PF` | `0` / `0.80 KiB` | 54.0 | 52.3 | 70.9 | 124.7 | — |
| `32ue_congested` | `SlotAligned_v61_Adapt` | `225` / `3.40 KiB` | 347.0 | 339.4 | 472.1 | 603.2 | — |
| `32ue_congested` | `SlotAligned_v6_r5` | `225` / `3.40 KiB` | 353.1 | 345.9 | 484.3 | 606.2 | — |
| `32ue_congested` | `CausalExact1Batch_BnB` | `8` / `1.90 KiB` | 209.1 | 200.8 | 277.5 | 407.4 | 36.7 |
| `32ue_congested` | `LinearIdx_v61_Adapt` | `40` / `1.85 KiB` | 289.6 | 283.4 | 389.5 | 514.6 | — |
| `32ue_congested` | `HybridSlack_v61_Adapt` | `12` / `1.65 KiB` | 293.3 | 285.6 | 417.7 | 529.4 | — |
| `32ue_congested` | `VQDPP_v61_Adapt` | `7` / `1.55 KiB` | 251.9 | 244.8 | 343.2 | 448.1 | — |
| `32ue_congested` | `MLWDF_v61_Adapt` | `3` / `1.50 KiB` | 281.5 | 275.4 | 377.0 | 493.2 | — |
| `32ue_congested` | `CG_Type1_PF` | `0` / `0.80 KiB` | 95.9 | 90.1 | 121.2 | 233.0 | — |

### 6B. Explicit Offline Training / Tuning Cost Ledger (`THESIS_GOALS.md` Section 5)
- **`SlotAligned_v61_Adapt` (RL flagship)**: `960` `TRAIN` eps/seed × `10` seeds (`755 s` total on 10 workers; zero re-training needed for `OARC-v4.6` adaptive deployment!).
- **`NoVQ_lam{2.2, 4, 5, 6, 8}` (Pareto ablations)**: identical `960` `TRAIN` eps/seed × `10` seeds per `lam_max` point (`AsymNoVQExactCollector`).
- **`CausalExact1Batch_BnB` / `VQDPP_v61_Tuned` / `MLWDF_v61_Tuned`**: `16`-point grid × `120` `TRAIN` eps/point each (`903.35s` total for all 3 families).

## 7. Confirmatory Within-Family Holm-FWER Statistical Tests & Head-to-Head Diagnostics

### Family `core_flagship` (`m = 12`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `Core_AET_vs_CausalExactBnB` | +1.22 pp | [+0.46, +2.07] pp | 0.0010 | 0.0030 | `True` |
| `Core_AET_vs_LinearIdx` | +2.99 pp | [+1.98, +4.07] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_AET_vs_HybridSlack` | +3.26 pp | [+1.96, +4.48] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_AET_vs_VQDPP_Tuned` | +8.11 pp | [+7.02, +9.21] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_AET_vs_MLWDF_Tuned` | +5.79 pp | [+4.92, +6.71] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_AET_vs_CG` | +22.94 pp | [+22.09, +23.81] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_AET_Gain_Adapt_vs_FixedR5` | +2.11 pp | [+1.40, +2.88] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_Stress3_Gain_Adapt_vs_FixedR3` | +3.75 pp | [+1.41, +6.35] pp | 5.00e-04 | 0.0030 | `True` |
| `Core_Stress3_vs_Shield` | +11.51 pp | [+6.93, +16.61] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_RawMet_vs_Shield` | +31.77 pp | [+16.35, +48.54] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_OvrCut_FixedR5_minus_Adapt` | +13.58 pp | [+8.74, +19.80] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Core_UnchGrantGain_Adapt_vs_FixedR5` | +6.77 pp | [+4.38, +9.67] pp | < 2.5e-04 | < 3.00e-03 | `True` |

### Family `vq_pareto_and_credit` (`m = 12`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `Pareto_AET_vs_NoVQ_lam6` | +6.18 pp | [+5.40, +7.05] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Pareto_WUE_vs_NoVQ_lam6` | +6.10 pp | [+5.09, +7.13] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Pareto_AET_vs_NoVQ_lam8` | +8.02 pp | [+6.81, +9.29] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Pareto_WUE_vs_NoVQ_lam8` | +8.81 pp | [+7.41, +10.15] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Pareto_AET_vs_NoVQ_lam5` | +6.56 pp | [+4.78, +8.16] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Pareto_RawMet_vs_NoVQ_lam2.2` | +28.80 pp | [+13.91, +44.22] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Abl_DeployLAVQ_m0OLLA_Slot` | +39.22 pp | [+28.75, +49.53] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Abl_DeployLAVQ_m0OLLA_NoVQ6` | +32.03 pp | [+22.50, +41.88] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Abl_DeployLAVQ_m0OLLA_NoVQ8` | +32.19 pp | [+22.81, +42.50] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Abl_FullVQ_m0OLLA_vs_FullNoVQ6` | +44.22 pp | [+33.59, +54.69] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Abl_Credit_AET_vs_NaiveMatched` | -1.79 pp | [-2.83, -0.76] pp | < 2.5e-04 | < 3.00e-03 | `True` |
| `Abl_Credit_AET_vs_UnifBack3` | +5.40 pp | [+4.14, +6.69] pp | < 2.5e-04 | < 3.00e-03 | `True` |

### Family `phy_abstract_ldpc` (`m = 11`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `PHY_Nom_Met_vs_CG3` | +33.12 pp | [+21.88, +44.06] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_Nom_AET_vs_LinearIdx` | +3.56 pp | [+2.46, +4.66] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_Nom_AET_vs_HybridSlack` | +0.95 pp | [-0.33, +2.20] pp | 0.1490 | 0.1490 | `False` |
| `PHY_Nom_AET_vs_VQDPP` | +12.08 pp | [+10.61, +13.49] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_Nom_AET_vs_MLWDF` | +8.18 pp | [+7.01, +9.35] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_OLLA_Met_vs_StaticNoLA` | +47.03 pp | [+36.56, +57.81] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_OLLA_AET_vs_StaticNoLA` | +6.76 pp | [+6.06, +7.46] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `PHY_OLLA_Met_vs_CG3` | +67.81 pp | [+56.88, +78.75] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `LDPC_Nom_Met_vs_CG3` | +39.06 pp | [+28.12, +51.56] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `LDPC_OLLA_Met_vs_CG3` | +71.25 pp | [+60.31, +81.56] pp | < 2.5e-04 | < 2.75e-03 | `True` |
| `LDPC_OLLA_Met_vs_StaticNoLA` | +54.22 pp | [+43.75, +64.84] pp | < 2.5e-04 | < 2.75e-03 | `True` |

### Family `ext_tscai_noisysr` (`m = 8`)
| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |
|---|---|---|---|---|---|
| `TSCAI_415_Met_vs_NoTrack` | +95.62 pp | [+91.72, +98.75] pp | < 2.5e-04 | < 2.00e-03 | `True` |
| `TSCAI_415_AET_vs_NoTrack` | +15.79 pp | [+14.46, +17.13] pp | < 2.5e-04 | < 2.00e-03 | `True` |
| `TSCAI_415_AET_vs_LinearIdx` | +1.81 pp | [+0.58, +2.96] pp | 0.0045 | 0.0045 | `True` |
| `TSCAI_415_AET_vs_HybridSlack` | +3.92 pp | [+2.33, +5.48] pp | < 2.5e-04 | < 2.00e-03 | `True` |
| `TSCAI_600_Met_vs_NoTrack` | +88.91 pp | [+82.34, +94.69] pp | < 2.5e-04 | < 2.00e-03 | `True` |
| `TSCAI_JRec_Met_vs_NoTrack` | +85.31 pp | [+77.66, +92.03] pp | < 2.5e-04 | < 2.00e-03 | `True` |
| `TSCAI_415_NoisySR_Met_vs_NoTrack` | +95.31 pp | [+91.09, +98.59] pp | < 2.5e-04 | < 2.00e-03 | `True` |
| `TSCAI_600_NoisySR_Met_vs_NoTrack` | +86.56 pp | [+78.75, +93.12] pp | < 2.5e-04 | < 2.00e-03 | `True` |

### Head-to-Head Diagnostics (Exploratory, NOT Holm-adjusted)
| Contrast | Mean Diff | 95% CI |
|---|---|---|
| `H2H_Adapt_minus_FixedR5_Stress3` | -0.94 pp | [-2.60, +0.47] pp |
| `H2H_Adapt_minus_FixedR5_BLER20` | -4.06 pp | [-8.12, -1.09] pp |
| `H2H_Adapt_minus_Asym_AET` | -2.42 pp | [-4.40, -0.65] pp |
| `H2H_Adapt_minus_ShieldR5_AET` | -0.22 pp | [-1.46, +0.99] pp |
| `H2H_Adapt_minus_Lin_IndMet` | +0.78 pp | [+0.00, +2.45] pp |
| `H2H_Adapt_minus_Hyb_IndMet` | +0.68 pp | [+0.00, +2.03] pp |
| `H2H_Adapt_minus_Asym_Stress3` | +4.95 pp | [+2.19, +8.02] pp |
| `H2H_Adapt_minus_Naive_Stress3` | +5.78 pp | [+2.66, +9.53] pp |
| `H2H_Adapt_minus_BnB_Stress3` | +34.84 pp | [+28.59, +40.94] pp |
| `H2H_Adapt_minus_Hyb_m0OLLA_Met` | +7.50 pp | [+1.88, +13.91] pp |
