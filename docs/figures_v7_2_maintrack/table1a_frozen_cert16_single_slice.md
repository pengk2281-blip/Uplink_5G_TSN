# Table 1A — Frozen Blind Confirmation `CERT16 [2768..2831]` (Strictly Single-Slice, `N = 64`, `10` Seeds)

> **Slice Purity Guarantee**: Every column in this table comes exclusively from frozen `CERT16 [2768..2831]` (`Global Holm m=12: 10/12`, `ALL_V7_CONFIRMATORY_PASS = False`).

| Arm (`CERT16 [2768..2831]`) | In-Dist All-Met | Raw All-Met | Batch Ovr% | In-Dist AET (95% CI) | BLER20 | OLLA-Shock | Recov28% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v7_Adapt` | 100.00% | 100.00% | 0.21% | 74.20% [73.19, 75.13] | 83.59% | 96.41% | 95.78% |
| `FixedPLCPrio_LearnedRes` | 100.00% | — | — | 72.90% [71.89, 73.89] | 84.22% | 99.53% | 96.88% |
| `NoVQ_lam2.2_FullNoVQ` | 99.79% | 73.85% | 3.39% | 74.18% [72.65, 75.75] | 83.75% | 78.44% | 97.19% |
| `NoVQ_lam6.0_FullNoVQ` | 100.00% | 99.90% | 0.04% | 69.69% [68.63, 70.68] | 84.84% | 98.12% | 97.50% |
| `NoVQ_lam8.0_FullNoVQ` | 100.00% | 100.00% | 0.03% | 67.87% [66.51, 69.10] | 85.00% | 98.59% | 98.12% |
| `Shield_RawSel_v7_Adapt` | 99.74% | 97.34% | 22.03% | 75.74% [74.20, 77.14] | 75.00% | 88.28% | 90.00% |
| `LinearIdx_v7_Adapt` | 100.00% | 99.79% | — | 73.19% [72.00, 74.36] | 79.69% | 86.72% | 93.59% |
| `External_DeepMLP_LagPPO_VQ` | 99.90% | 99.27% | — | 73.33% [71.37, 75.26] | 75.94% | 95.62% | 92.81% |
| `CG_Type1_PF` | 100.00% | — | — | 53.33% [52.17, 54.47] | 73.44% | 81.25% | 93.75% |
