# Table 1B — Pre-Registered Virgin `HELD_CONF64 [1300..1363]` (Strictly Single-Slice, `N = 64`, `10` Seeds)

> **Confirmatory Verdict (`m = 4`, Holm `FWER <= 0.05`)**: `4/4` (`ALL_V72_HELDCONF_PASS = True`). Zero algorithm or endpoint changes (`Red-Team S0-3`).

## Panel A — Python Simulator (`HELD_CONF64 [1300..1363]`, Individual Per-Axis Stress)

| Arm (`Python HELD_CONF64`) | In-Dist All-Met | Raw All-Met | Batch Ovr% | In-Dist AET (95% CI) | BLER20 | OLLA-Shock | Recov28% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` | 100.00% | 100.00% | 0.29% | 73.12% [72.25, 74.02] | 80.78% | 93.28% | 95.94% |
| `SlotAligned_v7_Adapt` | 100.00% | 100.00% | 0.29% | 73.04% [72.03, 73.98] | 81.88% | 92.97% | 95.62% |
| `NoVQ_v71_lam6.0_FullNoVQ` | 100.00% | 97.97% | 0.21% | 68.02% [66.33, 69.79] | 81.56% | 92.66% | 99.06% |
| `NoVQ_v71_lam8.0_FullNoVQ` | 100.00% | 99.06% | — | 66.20% [64.53, 67.99] | 82.50% | 93.44% | 98.91% |
| `Shield_v72_Strict10_Adapt` | 100.00% | 99.64% | 13.28% | 74.89% [73.40, 76.27] | 67.50% | 84.53% | 91.25% |
| `Lit_Zhang2024_LyapPPO` | 99.69% | N/A (Unshielded) | — | 67.06% [64.98, 69.13] | 62.97% | 92.50% | 94.06% |
| `Lit_JointFlow2025_GateEDF` | 98.44% | N/A (Unshielded) | — | 62.97% [62.18, 63.76] | 3.12% | 32.81% | 23.44% |
| `External_DeepMLP_10s_VQ` | 100.00% | 99.79% | — | 70.65% [68.97, 72.18] | 69.22% | 93.91% | 94.38% |
| `External_DeepMLP_10s_NoVQ60` | 100.00% | 98.02% | — | 62.56% [60.93, 64.15] | 80.16% | 96.88% | 91.72% |
| `FixedPLCPrio_LearnedRes` | 100.00% | N/A (Unshielded) | — | 71.66% [70.68, 72.68] | 80.94% | 92.66% | 100.00% |
| `LinearIdx_v7_Adapt` | 100.00% | N/A (Unshielded) | — | 70.97% [69.74, 72.21] | 71.09% | 83.44% | 93.91% |
| `CG_Type1_PF` | 100.00% | N/A (Unshielded) | — | 51.22% [50.02, 52.45] | 71.88% | 73.44% | 93.75% |

## Panel B — Standalone Compiled C++17 3GPP-MAC/8-HARQ/Short-BSR + IEEE 802.1Qbv Stack (`HELD_CONF64 [1300..1363]`)

| Arm (`C++17 Stack HELD_CONF64`) | Nom All-Met | Raw All-Met | Nom AET (95% CI) | OLLA-Shock | BLER20 | 32-UE Congested |
| --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` | 100.00% | 100.00% | 76.57% [74.94, 78.02] | 100.00% | 96.56% | 100.00% |
| `SlotAligned_v7_Adapt` | 100.00% | 100.00% | 76.75% [75.17, 78.21] | 100.00% | 95.47% | 100.00% |
| `NoVQ_v71_lam6.0` | 99.84% | 92.19% | 69.31% [66.24, 72.10] | 90.62% | 66.09% | 100.00% |
| `NoVQ_v71_lam8.0` | 99.84% | 93.59% | 67.09% [64.67, 69.50] | 85.78% | 61.56% | 100.00% |
| `External_DeepMLP_10s_VQ` | 83.28% | 1.56% | 70.15% [65.77, 74.74] | 48.75% | 33.12% | 95.62% |
| `External_DeepMLP_10s_NoVQ60` | 33.59% | 1.25% | 75.35% [71.91, 78.65] | 17.19% | 0.78% | 40.00% |
| `Lit_Zhang2024_LyapPPO` | 92.66% | 92.66% | 57.52% [53.23, 61.97] | 15.00% | 7.50% | 99.38% |
| `Shield_v72_Strict10` | 99.84% | 99.84% | 78.96% [77.69, 80.23] | 100.00% | 95.00% | 100.00% |
| `Lit_JointFlow2025_GateEDF` | 89.06% | 89.06% | 60.21% [58.00, 62.28] | 1.56% | 0.00% | 95.31% |
| `CG_Type1_PF` | 51.56% | 51.56% | 50.80% [47.30, 54.20] | 0.00% | 0.00% | 48.44% |
