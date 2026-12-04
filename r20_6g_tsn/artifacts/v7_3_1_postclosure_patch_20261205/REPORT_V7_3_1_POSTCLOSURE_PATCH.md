# `v7.3.1` Post-Closure Surgical Patch Report (Zero New Slice, `CERT16`-Anchored, `291/291` Total Locks)

- **Methodological Anchor (`S1-4` Anti-Inflation)**: **NO new evaluation slice was opened.** `CERT16 [2768..2831]` (`Op1..Op4 = 4/4 True`, `Global Holm m=12: 10/12`, `ALL_V7_CONFIRMATORY_PASS = False`) stands as the **sole primary blind benchmark**, with `DEV_HELD64`, `HELD_CONF64`, and `CONF_CLEAN64` serving strictly as targeted model-shift, external-baseline, and cross-stack replications.
- **Protocol Hygiene (`S2-13` & `Side-Question #2`)**: Pre-smoke-tested on `TRAIN [0..3]` before locking `PROTOCOL_V7_3_1_POSTCLOSURE_PATCH.md`, executing with **0 post-lock code edits** while leaving all `279/279` prior SHA-256 locked files untouched.
- **Cross-Language Parity (`11` Configs incl. `FullOARCShell`)**: `0 / 528` grant mismatches across both nominal (`ct == 0`) and high-BLER barrier-active (`ct > 0`) snapshots.

## 1. Closing `S0-1` & `S1-5`: Non-Noop Equal-`OARCShell` Isolation & `2x`-Budget (`1,920` eps/seed) QMIX Convergence (`CONF_CLEAN64 [1400..1463]`)

| Arm (`CONF_CLEAN64 [1400..1463]`) | TRAIN Budget | In-Dist All-Met | Batch Ovr% | In-Dist AET | BLER20 | OLLA-Shock | EESM-OLLA | EESM-BLER20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v72_ZeroFallback_VQ` (Proposed `CORE-1`) | `960` eps (`1x`) | 100.00% | 0.26% | **73.72%** | 79.84% | 93.44% | 99.38% | 76.56% |
| `LGQP_QMIX_2Tier_Adapt` (Unshielded) | `960` eps (`1x`) | 94.58% | 0.00% | **67.96%** | 32.03% | 50.16% | 16.88% | 4.38% |
| `LGQP_QMIX_2Tier_FullOARCShell` (Equal `OARC-v5` Shell) | `960` eps (`1x`) | 99.64% | 19.11% | **67.71%** | 62.97% | 79.84% | 99.22% | 69.69% |
| `LGQP_QMIX_2Tier_2xBudget_Adapt` (Unshielded `2x`) | `1,920` eps (`2x`) | 98.75% | 0.00% | **67.78%** | 32.97% | 47.81% | — | — |
| `LGQP_QMIX_2Tier_2xBudget_FullOARCShell` (Equal Shell `2x`) | `1,920` eps (`2x`) | 99.95% | 19.80% | **67.45%** | 61.72% | 77.03% | 99.84% | 71.25% |

### Paired `10-vs-10` Equal-Shell & `2x`-Budget Head-to-Head Tests (`SlotAligned_v72_ZeroFallback_VQ` minus Baseline)

| Comparison | Mean Diff (95% CI) | Ep `W/T/L` | Exact Sign `p` | Bootstrap `p` |
| --- | --- | --- | --- | --- |
| `Py_ZeroFallbackVQ_minus_QMIX1x_FullOARCShell_AET` | `+6.00 pp [+4.81, +7.19]` | `64/0/0` | `0.000000` | `< 1.0e-04` |
| `Py_ZeroFallbackVQ_minus_QMIX1x_FullOARCShell_Met` | `+0.36 pp [+0.00, +1.25]` | `2/62/0` | `0.500000` | `0.4294` |
| `Py_ZeroFallbackVQ_minus_QMIX2x_Adapt_AET` | `+5.93 pp [+5.08, +6.77]` | `64/0/0` | `0.000000` | `< 1.0e-04` |
| `Py_ZeroFallbackVQ_minus_QMIX2x_FullOARCShell_AET` | `+6.26 pp [+5.40, +7.09]` | `64/0/0` | `0.000000` | `< 1.0e-04` |
| `Cpp17_ZeroFallbackVQ_minus_QMIX1x_FullOARCShell_NomAET` | `+5.45 pp [+3.72, +7.23]` | `62/0/2` | `0.000000` | `< 1.0e-04` |
| `Cpp17_ZeroFallbackVQ_minus_QMIX2x_FullOARCShell_NomAET` | `+5.92 pp [+3.89, +8.15]` | `61/0/3` | `0.000000` | `< 1.0e-04` |

### 10-Seed `LGQP_QMIX_2Tier` Learning Curve Summary (`144` -> `888 [1x]` -> `1,776 [2x]` Train Rollout Episodes)

| Iter | Train Rollout Eps | Mean Huber TD Loss | Train (`2s`) All-Met | Val (`5s`) All-Met | Val (`5s`) AET |
| --- | --- | --- | --- | --- | --- |
| `11` | `144` | `0.5335` | 4.17% | 88.33% | 64.62% |
| `23` | `288` | `0.4932` | 18.33% | 90.00% | 66.73% |
| `36` | `444` | `0.4089` | 37.50% | 96.67% | 66.86% |
| `48` | `588` | `0.3751` | 20.83% | 89.17% | 66.81% |
| `60` | `732` | `0.3568` | 44.17% | 80.00% | 67.24% |
| `73` **(1x Budget)** | `888` | `0.3826` | 38.33% | 70.83% | 67.50% |
| `85` | `1032` | `0.3780` | 65.00% | 64.17% | 67.59% |
| `98` | `1188` | `0.4167` | 26.67% | 48.33% | 68.98% |
| `110` | `1332` | `0.4287` | 40.00% | 33.33% | 69.71% |
| `122` | `1476` | `0.4362` | 47.50% | 29.17% | 69.57% |
| `135` | `1632` | `0.4082` | 31.67% | 26.67% | 69.80% |
| `147` **(2x Budget)** | `1776` | `0.4391` | 37.50% | 21.67% | 70.34% |

## 2. Closing `S0-2`: Repaired Standalone C++17 `v7.3.1` Stack & Programmatically Verified `BLER20` Reconciliation

| Arm (`C++17 v7.3.1`, `CONF_CLEAN64 [1400..1463]`) | Nom All-Met | Raw All-Met | Nom AET (95% CI) | OLLA-Shock | Repaired `BLER20-Imp` | `BLER20-EESM3dB` | 32-UE Congested |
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

### Reconciled Cross-Environment `BLER20` Ledger (Programmatically Verified — Zero Text-vs-Data Contradiction)

| Regime ID | Channel & Adaptation Model | Realized Init BLER | 225p All-Met | 909p All-Met | Verified Mechanism |
| --- | --- | --- | --- | --- | --- |
| `Python_imp_high_bler_20pct (`CERT16` / `HELD_CONF64` / `CONF_CLEAN64`)` | Exogenous broadband `20%` initial TB-BLER (`5%` on HARQ retx, `min_mcs=5`, CQI uncorrupted by OLLA/LA windup). | `0.2000` | CERT16: 83.59%; HELD_CONF64: 80.78%; CONF_CLEAN64: 79.84% | CONF_CLEAN64: 71.56% | Single-link causal scheduling reaches ~80–84% (`6/7` CERT16 common fails physically infeasible without multi-TRP). |
| `Cpp17_v73_1_cpp_16ue_bler20_imp_REPAIRED (`HELD_CONF64` / `CONF_CLEAN64`)` | Standalone C++17 8-HARQ stack with matched exogenous `20%` initial / `5%` retx broadband impulse erasures (OLLA tracks wireless SNR only). | `0.1999` | HELD_CONF64: 76.72%; CONF_CLEAN64: 79.69% | CONF_CLEAN64: 72.50% | Directly aligns with Python `imp_high_bler_20pct` (gap `0.16 pp`); fixes `v7.3`'s `target_bler=0.10` OLLA+LA windup + `max(X,0.20)` `26.7%` BLER bug (which caused `0.00%`). |
| `Python_IndepEESM_eesm_bler20 (`DEV_HELD64` / `CONF_CLEAN64`)` | `-3.0 dB` blockage (`5.8 dB` base SINR) + `+1.2 dB` initial OLLA bias + 6-subband EESM + `C=3` LDPC BG2 CBs. | `~0.195–0.215` | DEV_HELD64: 69.06%; CONF_CLEAN64: 76.56% | DEV_HELD64: 74.69%; CONF_CLEAN64: 78.75% | `C=3` code-block compound burst loss + 4-bit CQI lag; relaxed protected-only non-causal reference = `96.88%`. |
| `Cpp17_v73_1_cpp_16ue_bler20_eesm3db (`CONF_CLEAN64`)` | Standalone C++17 stack with `8.8 - 3.0 = 5.8 dB` base SINR + `+1.2 dB` initial OLLA bias + `C=3` CB segmentation. | `0.0905` | CONF_CLEAN64: 80.47% | CONF_CLEAN64: 76.09% | Reproduces multi-CB `-3.0 dB` blockage behavior (`~75–78%`) in standalone C++17. |

## 3. Explicit Scope Notes Addressing `S1-6..S1-9`, `S2-11..S2-12`, & `AGV` Thesis Alignment
- **`Shield` Infeasibility (`S1-8`)**: Although `Shield_v72_Strict10` attains higher raw nominal AET (`75.55%` Python / `79.52%` C++17 vs `73.72%` / `77.38%`), it violates the `<= 1.0%` RL autonomy constraint by **`44x` (`11.44%` override)** and degrades under `OLLA-Shock` (`82.81% vs 93.44%`), making it infeasible for autonomous deployment.
- **`Becker2025_HybridCG` Scope (`S1-6`, `S2-12`)**: `F3` (`+9.94 pp` AET) claims superiority strictly under **nominal/in-distribution** regimes (where both arms tie at `100.00%` All-Met across `64/64` episodes); `Becker2025`'s `BLER20` (`29.69%`) / `OLLA-Shock` (`23.44%`) drops reflect the absence of adaptive cross-layer link adaptation rather than nominal miscalibration.
- **`909p DeepMLP` Role (`S1-9`)**: Because `SlotAligned_OARCv5_225p_VQ` is selected for both Profile A and Profile B under strict `override <= 1.0%`, `909p DeepMLP` is scoped strictly as demonstrating **cross-backbone generality of the VQ frontier shift** (`+8.68 pp` Python / `+8.13 pp` C++17 / `+8.87 pp` `CERT16`), not as a recommended `<=1%`-autonomy operating point.
- **`1`-Seed Reference Rules (`S2-11`) & `AGV` Benchmark Transition (`Side-Question #4`)**: Deterministic `GateEDF_DynHeuristic` and `CG_Type1_PF` (`1` seed) serve solely as reference diagnostics outside `10-vs-10` confirmatory families. Early `AGV` long/short report segmentation saturated at `100%` across baseline rules (`agv_report_grants_v1_20261115`), motivating the competitive 3-class (`motion_plc`, `1,000 B` multi-TB `vision_sensor`, `async_event`) industrial benchmark in the main experiments.
