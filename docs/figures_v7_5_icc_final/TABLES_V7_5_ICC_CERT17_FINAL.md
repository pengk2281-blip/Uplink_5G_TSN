# 6-Page IEEE ICC/GLOBECOM Manuscript Tables (`v7.5` Virgin Blind Confirmation `cert[2832..2895]`)

> **Scope & Metric Definitions**: `Async Timely Rate (%)` is the **Asynchronous Event Timely Delivery Rate**
> (`200/400 B` safety/inspection/AGV packets delivered across the 802.1Qbv TSN egress within `15/20 ms`).
> Nominal `100%` simulation SLA is reported as an empirical operating result, **not** a formal industrial safety
> guarantee. `< 500 us` refers strictly to **pure C99 scheduling inference-kernel latency** (`8.29 us` P99 at `32 UE`).

## Table I: Virgin Blind `16 UE` Main Comparison (`cert[2832..2895]`, `10` Seeds x `64` Episodes)

| Role | Method | Nominal SLA (%) | Async Timely Rate (%) | InF BLER20 (%) | OLLA-Shock (%) | 3-Stress Mean (%) | Override (%) |
|---|---|---|---|---|---|---|---|
| Proposed (Deploy) | **225p VQ-RL + Stress Backstop (Recommended)** | `100.00% (0 slips; boot deg.)` | **`76.07% [74.44, 77.42]`** | `77.19% [67.19, 86.72]` | `96.56% [93.12, 99.06]` | `88.12% [82.92, 92.55]` | `0.21%` |
| Proposed (Pure RL) | **225p VQ-RL Unshielded Raw (0.00% Override)** | `100.00% (0 slips; boot deg.)` | **`76.10% [74.45, 77.46]`** | `72.81% [62.34, 83.28]` | `97.34% [94.22, 99.38]` | `86.41% [80.57, 91.30]` | `0.00%` |
| Internal Ablation | **Hard-PLC + Proposed 225p RL Residual (12/16 UEs)** | `100.00% (0 slips; boot deg.)` | **`75.63% [74.05, 76.84]`** | `77.19% [66.88, 87.03]` | `99.22% [97.81, 100.00]` | `90.05% [85.10, 94.38]` | `0.00%` |
| Same-Coll Ablation | **Matched 225p NoVQ-RL (lam=6.0, Equal Shell)** | `100.00% (0 slips; boot deg.)` | **`69.55% [68.23, 70.73]`** | `78.59% [68.44, 88.28]` | `95.16% [90.47, 98.75]` | `88.91% [84.06, 93.12]` | `0.03%` |
| MARL Baseline | **5s-Stabilized 2-Tier QMIX + Equal Shell** | `100.00% (0 slips; boot deg.)` | **`67.64% [66.51, 68.69]`** | `67.03% [56.09, 78.28]` | `78.28% [69.69, 86.56]` | `74.95% [67.76, 81.46]` | `12.08%` |
| MARL (Unshielded) | **5s-Stabilized 2-Tier QMIX (Unshielded)** | `97.24% [94.01, 99.53]` | **`67.86% [66.76, 68.89]`** | `37.97% [26.88, 49.38]` | `47.34% [36.56, 58.59]` | `48.02% [37.24, 58.85]` | `0.00%` |
| Linear RL Baseline | **40-Param CEM-RL Linear Policy + Equal Shell** | `100.00% (0 slips; boot deg.)` | **`72.27% [71.16, 73.41]`** | `74.22% [63.91, 84.53]` | `84.84% [77.50, 91.25]` | `81.93% [75.57, 87.60]` | `0.00%` |
| 0-RL Pure Rule | **True 0-RL-Param Hard-PLC + VQ-DPP Rule** | `100.00% (0 slips; boot deg.)` | **`62.52% [61.40, 63.70]`** | `75.00% [64.06, 85.94]` | `89.06% [81.25, 95.31]` | `85.94% [80.21, 91.15]` | `0.00%` |
| Combinatorial Solver | **Myopic Exact 1-Batch Branch-and-Bound** | `100.00% (0 slips; boot deg.)` | **`71.42% [70.69, 72.17]`** | `73.44% [62.50, 84.38]` | `96.88% [92.19, 100.00]` | `84.90% [78.65, 90.62]` | `0.00%` |
| Hybrid CG Baseline | **Two-Stage Static-CG + Dynamic Residual (10 Seeds)** | `99.84% [99.43, 100.00]` | **`64.17% [63.30, 65.06]`** | `29.06% [19.53, 39.22]` | `21.25% [11.09, 32.34]` | `44.06% [36.15, 51.67]` | `0.00%` |

### Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 5`: `5/5` Passed)
| ID | Comparison (`VQ-RL Backstop` vs. Competing Baseline) | Mean Diff (`95% CI`) | Clustered Boot `p_raw` | **Holm `p_adj`** | Episode W/T/L (`Exact Sign p`) |
|---|---|---|---|---|---|
| `C1_VQ_Gain_Backstop_vs_NoVQ6` | Nominal `Async Timely Rate` | **`+6.53 pp [+4.64, +8.19]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| `C2_PureRule_Gain_Backstop_vs_FixedPLC_PureVQDPP` | Nominal `Async Timely Rate` | **`+13.55 pp [+11.94, +14.90]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| `C3_LinearRL_Gain_Backstop_vs_LinearIdx40p` | Nominal `Async Timely Rate` | **`+3.80 pp [+2.01, +5.33]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| `C4_MARL_Gain_Backstop_vs_QMIX5s_FullShell` | Nominal `Async Timely Rate` | **`+8.43 pp [+6.62, +10.15]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| `C5_MyopicBnB_Gain_Backstop_vs_ExactBnBv2` | Nominal `Async Timely Rate` | **`+4.65 pp [+3.13, +5.79]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |

## Table II: Virgin Blind `cert[2832..2895]` Generalization & Applicability Boundaries (Both `Backstop` & `Raw` Shown)

| Regime | `VQ-RL Backstop` (SLA / Async) | `VQ-RL Raw` (SLA / Async) | `LinearIdx 40p` (SLA / Async) | `FixedPLC Pure Rule` (SLA / Async) | `Backstop - LinearIdx` Async (`boot_p`) |
|---|---|---|---|---|---|
| `fixed_res_20ue` | **`100.0% / 67.79%`** | `100.0% / 67.91%` | `100.0% / 61.56%` | `100.0% / 53.07%` | `+6.23 pp` (`< 2.5e-04`) |
| `congested_24ue` | **`100.0% / 86.50%`** | `100.0% / 86.54%` | `100.0% / 85.68%` | `100.0% / 79.50%` | `+0.83 pp` (`0.3080`) |
| `congested_32ue` | **`100.0% / 83.52%`** | `100.0% / 83.54%` | `100.0% / 82.07%` | `100.0% / 79.15%` | `+1.45 pp` (`0.0740`) |
| `scale_24ue` | **`100.0% / 91.65%`** | `100.0% / 91.65%` | `100.0% / 92.62%` | `100.0% / 87.36%` | `-0.97 pp` (`0.0190`) |
| `scale_32ue` | **`100.0% / 92.97%`** | `100.0% / 92.96%` | `100.0% / 94.91%` | `100.0% / 94.35%` | `-1.95 pp` (`< 2.5e-04`) |
| `multicell_ici_surge` | **`98.6% / 66.83%`** | `97.5% / 67.85%` | `94.8% / 63.58%` | `96.9% / 51.81%` | `+3.24 pp` (`< 2.5e-04`) |
| `unaligned_2hop_tsn` | **`100.0% / 59.95%`** | `100.0% / 60.00%` | `99.4% / 59.12%` | `100.0% / 54.17%` | `+0.83 pp` (`0.3625`) |
| `mix_plc_heavy` | **`99.7% / 74.12%`** | `99.1% / 74.41%` | `99.4% / 71.50%` | `92.2% / 55.19%` | `+2.62 pp` (`0.0160`) |
| `eesm_nom` | **`99.8% / 67.50%`** | `100.0% / 67.79%` | `99.8% / 63.87%` | `100.0% / 53.11%` | `+3.64 pp` (`< 2.5e-04`) |
| `eesm_olla` | **`98.0% / 47.55%`** | `98.9% / 48.13%` | `96.2% / 43.86%` | `96.9% / 28.13%` | `+3.69 pp` (`< 2.5e-04`) |
| `eesm_bler20` | **`76.6% / 31.75%`** | `80.0% / 32.40%` | `70.3% / 29.07%` | `73.4% / 21.70%` | `+2.68 pp` (`< 2.5e-04`) |

## Table III: Independent C++17 Protocol-Stack Directional & Snapshot Validation on `cert[2832..2895]`

> **Closed-Loop vs. Snapshot Scope**: `0 / 624` parity certifies exact single-batch grant identity on shared input snapshots across 13 policy families; closed-loop nominal Async differs by `+0.64 pp` (`76.72%` C++17 vs `76.07%` Python) due to independent PRNG streams, 8-HARQ asynchronous queues, and 5-bit Short-BSR quantization.

| Arm (`0 / 624` Snapshot Grant Mismatches) | `16UE Nom` (SLA / Async) | `16UE OLLA-Shock` | `16UE BLER20 Imp` | `16UE EESM-3dB` (Pre-LA -> Post-LA BLER) | `32UE Congested` (SLA / Async) |
|---|---|---|---|---|---|
| `HARQSlack_225p_VQ_Backstop` | `100.0% / 76.72%` | `99.5%` | `67.8%` | `72.7%` (`18.2% -> 8.7%`) | `100.0% / 85.94%` |
| `HARQSlack_225p_VQ_Raw` | `100.0% / 76.77%` | `99.4%` | `59.4%` | `69.1%` (`18.4% -> 8.6%`) | `100.0% / 85.93%` |
| `HARQSlack_225p_NoVQ_lam6.0_Backstop` | `99.5% / 70.07%` | `83.6%` | `61.1%` | `9.1%` (`18.7% -> 15.0%`) | `100.0% / 82.96%` |
| `LinearIdx_CEM_40p_Backstop` | `100.0% / 75.17%` | `98.9%` | `46.9%` | `64.4%` (`21.2% -> 7.7%`) | `100.0% / 88.98%` |
| `FixedPLCPrio_PureVQDPP` | `100.0% / 65.07%` | `100.0%` | `56.2%` | `67.2%` (`19.6% -> 9.7%`) | `100.0% / 84.61%` |
| `QMIX_2Tier_5s_Stab_FullOARCShell` | `100.0% / 72.05%` | `99.4%` | `29.8%` | `68.0%` (`20.1% -> 8.0%`) | `100.0% / 83.67%` |
