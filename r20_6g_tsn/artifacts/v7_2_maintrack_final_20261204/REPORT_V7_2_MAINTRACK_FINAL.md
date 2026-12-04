# `v7.2` Final ICC/GLOBECOM Main-Track Closure Report

- **Prior Frozen Locks Verified Intact**: `241/241` (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 + `14` v7.1)
- **Frozen `CERT16 [2768..2831]` Status**: **Untouched (`Global Holm 10/12`, `ALL_V7_CONFIRMATORY_PASS = False`)**
- **Frozen `v7.1 DEV_HELD64 [1200..1263]` Status**: **Untouched (`IndepEESM Holm 2/3`, `H3 = False`)**
- **Virgin `HELD_CONF64 [1300..1363]` Confirmatory Verdict (`m = 4`, Holm `FWER <= 0.05`)**: `4/4` (`ALL_V72_HELDCONF_PASS = True`)

## 1. Pre-Registered `HELD_CONF64 [1300..1363]` Confirmatory Family (`m = 4`)

| ID | Hypothesis | Mean Diff (95% CI) | Raw p | Holm p | Verdict |
| --- | --- | --- | --- | --- | --- |
| `C1_HeldConf_ZeroFallbackVQ_vs_SameCollNoVQ6` | Primary AET + SLA/Autonomy Guard | `+5.10 pp [+3.23, +6.78]` | `< 1.0e-04` | `< 4.00e-04` | **`True`** |
| `C2_HeldConf_vs_Published_Zhang2024_LyapPPO` | Primary AET + SLA/Autonomy Guard | `+6.06 pp [+4.12, +7.94]` | `< 1.0e-04` | `< 4.00e-04` | **`True`** |
| `C3_HeldConf_vs_Published_JointFlow2025_GateEDF` | Primary AET + SLA/Autonomy Guard | `+10.14 pp [+9.43, +10.85]` | `< 1.0e-04` | `< 4.00e-04` | **`True`** |
| `C4_IndepCpp17Stack_ZeroFallbackVQ_vs_SameCollNoVQ6` | Primary AET + SLA/Autonomy Guard | `+7.26 pp [+4.47, +10.23]` | `< 1.0e-04` | `< 4.00e-04` | **`True`** |

## 2. Single-Slice `HELD_CONF64 [1300..1363]` Python Results (Individual Stress Axes — Zero Averaging Mask)

| Arm (`HELD_CONF64 [1300..1363]`) | In-Dist All-Met | Raw All-Met | Batch Ovr% | In-Dist AET (95% CI) | BLER20 | OLLA-Shock | Recov28% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` | 100.00% | 100.00% | 0.29% | 73.12% [72.25, 74.02] | 80.78% | 93.28% | 95.94% |
| `SlotAligned_v7_Adapt` | 100.00% | 100.00% | 0.29% | 73.04% [72.03, 73.98] | 81.88% | 92.97% | 95.62% |
| `NoVQ_v71_lam6.0_FullNoVQ` | 100.00% | 97.97% | 0.21% | 68.02% [66.33, 69.79] | 81.56% | 92.66% | 99.06% |
| `NoVQ_v71_lam8.0_FullNoVQ` | 100.00% | 99.06% | — | 66.20% [64.53, 67.99] | 82.50% | 93.44% | 98.91% |
| `Shield_v72_Strict10_Adapt` | 100.00% | 99.64% | 13.28% | 74.89% [73.40, 76.27] | 67.50% | 84.53% | 91.25% |
| `Lit_Zhang2024_LyapPPO` | 99.69% | N/A (No Shield) | — | 67.06% [64.98, 69.13] | 62.97% | 92.50% | 94.06% |
| `Lit_JointFlow2025_GateEDF` | 98.44% | N/A (No Shield) | — | 62.97% [62.18, 63.76] | 3.12% | 32.81% | 23.44% |
| `External_DeepMLP_10s_VQ` | 100.00% | 99.79% | — | 70.65% [68.97, 72.18] | 69.22% | 93.91% | 94.38% |
| `External_DeepMLP_10s_NoVQ60` | 100.00% | 98.02% | — | 62.56% [60.93, 64.15] | 80.16% | 96.88% | 91.72% |
| `FixedPLCPrio_LearnedRes` | 100.00% | N/A (No Shield) | — | 71.66% [70.68, 72.68] | 80.94% | 92.66% | 100.00% |
| `LinearIdx_v7_Adapt` | 100.00% | N/A (No Shield) | — | 70.97% [69.74, 72.21] | 71.09% | 83.44% | 93.91% |
| `CG_Type1_PF` | 100.00% | N/A (No Shield) | — | 51.22% [50.02, 52.45] | 71.88% | 73.44% | 93.75% |

## 3. Single-Slice Standalone C++17 3GPP-MAC/8-HARQ/Short-BSR + IEEE 802.1Qbv Stack (`HELD_CONF64 [1300..1363]`)

| Arm (`C++17 Stack [1300..1363]`) | Nom All-Met | Raw All-Met | Nom AET (95% CI) | OLLA-Shock | BLER20 | 32-UE Congested |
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

## 4. Native ISO C99 Hard Real-Time (`< 500 us`) vs CPython Soft Real-Time (`12,240` Batches)

| Execution Path | Scale | Mean (us) | P50 (us) | P99 (us) | P99.9 (us) | Max (us) | `> 500 us` Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `OARCv5_NativeC99_PureKernel` | 16 UE (51 PRB, G=4) | 0.81 | 0.70 | 1.80 | 5.20 | **163.10** | `0/12240` |
| `OARCv5_NativeC99_LiveInLoop` | 16 UE (51 PRB, G=4) | 1.42 | 1.30 | 3.00 | 12.70 | **170.20** | `0/12240` |
| `OARCv5_Python_FastInference_SoftRT` | 16 UE (51 PRB, G=4) | 116.38 | 115.10 | 223.60 | 418.30 | **1422.90** | `8/12240` |
| `OARCv5_NativeC99_PureKernel` | 32 UE (106 PRB, G=8) | 1.67 | 1.60 | 2.90 | 8.50 | **195.20** | `0/12240` |
| `OARCv5_NativeC99_LiveInLoop` | 32 UE (106 PRB, G=8) | 2.41 | 2.40 | 4.40 | 8.60 | **59.50** | `0/12240` |
| `OARCv5_Python_FastInference_SoftRT` | 32 UE (106 PRB, G=8) | 195.59 | 191.10 | 350.40 | 747.70 | **2414.10** | `24/12240` |

## 5. Unified Claim–Evidence–Result–Scope Matrix

| ID | Claim | Evidence Slices | Quantitative Result | Status & Scope |
| --- | --- | --- | --- | --- |
| `CLM-1 (Primary Thesis)` | Causal Hetero-VQ + Slot-Aligned Zero-Fallback Credit shifts the efficiency–autonomy–intervention frontier over same-collector NoVQ. | DEV64 [1016..1079]; IndepEESM [1200..1263] (H1); HeldConf64 [1300..1363] (C1); Standalone C++17 Stack [1300..1363] (C4). | HeldConf64 C1=True (ΔAET=+5.10 pp, Holm p=< 4.00e-04); C++17 Stack C4=True (ΔAET=+7.26 pp); IndepEESM H1=True (+4.33 pp AET, +40.00 pp Raw SLA). | **SUPPORTED (Frontiers shift, NOT unconditional dominance over conservative NoVQ8 on 3-Stress).** |
| `CLM-2 (Published Baselines)` | Proposed slot-aligned exact-credit VQ-RL outperforms published wireless-TSN & Lyapunov-RL schedulers at non-inferior SLA. | HeldConf64 [1300..1363] Python (C2, C3) & Standalone C++17 Stack [1300..1363]. | vs Zhang2024 LyapPPO (C2=True): ΔAET=+6.06 pp (Holm p=< 4.00e-04); vs JointFlow2025 Gate-EDF (C3=True): ΔAET=+10.14 pp (Holm p=< 4.00e-04). | **SUPPORTED under documented causal single-cell uplink 5G-TSN adaptations (THESIS_GOALS §2).** |
| `CLM-3 (Cross-Backbone Operating Points)` | VQ gains hold across both 225p (embedded hard-RT) and 909p DeepMLP (vRAN high-capacity) backbones. | DEV64, CERT16, IndepEESM [1200..1263], HeldConf64 [1300..1363], C++17 Stack. | DeepMLP 10-seed VQ − NoVQ60: +8.76 pp AET (DEV64), +7.52 pp AET (IndepEESM). Operating-Point Rule selects 225p VQ for Profile A (<=256p, 32-UE C99 Max=195.20 us) and 909p DeepMLP-VQ for Profile B (<=1024p, EESM-BLER20=74.69%). | **SUPPORTED (225p is a lightweight hard-RT Pareto point, NOT superior to 909p on severe continuous PHY).** |
| `CLM-4 (Real-Time Execution)` | Compiled ISO C99 gNB kernel meets < 500 us slot budget with zero exceedances; CPython meets soft-RT P99 < 500 us. | 12,240 batches across 16-UE (51 PRB, G=4) & 32-UE (106 PRB, G=8) with bit-exact SHA-256 verification. | 32-UE Native C99: Mean=1.67 us, P99=2.90 us, P99.9=8.50 us, Max=195.20 us (0/12240 >500us, <2KB static RAM); 32-UE CPython: P99=350.4 us, Max=2414.1 us (24/12240 >500us). | **SUPPORTED (Hard-RT claim strictly scoped to compiled C99 kernel; CPython explicitly labeled Soft-RT).** |
| `CLM-5 (Training-Time Shielding Boundary)` | Training-time shielding provides NO Raw SLA benefit while increasing deployment override rate and lowering stress margin. | CERT16 C09 (10-seed & Strict-6), IndepEESM H3 [1200..1263], HeldConf64 Strict-10 [1300..1363]. | IndepEESM H3=False (99.38% vs 99.22%, p=0.9368); CERT16 Strict-6 Raw +0.61 pp (p=0.0858, null); HeldConf64 Strict-10 Raw diff=+0.36 pp, Override=0.29% vs 13.28%. | **BOUNDARY / NEGATIVE RESULT ('Raw collapse' claim retracted; cost is strictly override & stress fragility).** |
| `CLM-6 (Severe BLER20 Physical Reliability Ceiling)` | Under exogenous 20% initial BLER / -3 dB multi-CB blockage, correlated channel outages bound achievable All-Met. | CERT16 BLER20 (83.59%, 6/7 common fails infeasible) & IndepEESM BLER20 [1200..1263] Oracle Audit. | CERT16 BLER20=83.59%; IndepEESM BLER20: 225p=69.06%, 909p DeepMLP-VQ=74.69%, Non-Causal Protected-Only Oracle Ceiling=96.88% (2/64 exogenous outage episodes). | **LIMITATION (Ultra-reliable >99% episode pass under 20% BLER requires multi-TRP / packet duplication beyond single-link scheduling).** |
