# 6-Page IEEE ICC/GLOBECOM Publication Tables (64 Held-Out Blind Episodes, 10 Seeds)

> **Metric & Footnote Definitions (`S2-C`, `S2-D`)**: `Async Timely Rate (%)` is the **Asynchronous Event Timely Delivery Rate**
> (`200/400 B` packets delivered across the IEEE 802.1Qbv TSN egress within `15/20 ms`).
> `100.0*` denotes `0 / 1,920` rollout SLA violations across `10` seeds (`0 / 192` for deterministic 1-seed rules; exact two-sided 95% Clopper-Pearson LB `= 99.81%`, reported as an empirical simulation outcome rather than a formal industrial safety guarantee).
> `< 500 us` refers strictly to **pure ISO C99 scheduling inference-kernel latency** (`8.29 us` P99 at `32 UE`).

## Table I: Held-Out Blind `16-UE` Main Comparison (`N = 64` Episodes x `10` Seeds)

| Role | Method | Nominal SLA (%) | Async Timely Rate (%) | InF BLER20 (%) | OLLA-Shock (%) | 3-Stress Mean (%) | Override (%) |
|---|---|---|---|---|---|---|---|
| Proposed (Pure RL) | **225p VQ-RL Unshielded Raw (0.00% Override)** | `100.0*` | **`76.10 [74.45, 77.46]`** | `72.81 [62.34, 83.28]` | `97.34 [94.22, 99.38]` | `86.41 [80.57, 91.30]` | `0.00%` |
| Proposed (Deploy) | **225p VQ-RL + Stress Backstop (0.21% Override)** | `100.0*` | **`76.07 [74.44, 77.42]`** | `77.19 [67.19, 86.72]` | `96.56 [93.12, 99.06]` | `88.12 [82.92, 92.55]` | `0.21%` |
| Credit Ablation | **Unconditional-U1 Credit 225p VQ-RL (Raw)** | `100.0*` | **`73.85 [72.93, 74.79]`** | `70.62 [59.84, 81.41]` | `95.31 [90.62, 98.75]` | `84.64 [78.96, 89.74]` | `0.00%` |
| Shield Ablation | **Shield-in-Loop Trained 225p VQ-RL (Raw)** | `99.95 [99.69, 100.00]` | **`76.68 [75.30, 77.89]`** | `64.38 [52.81, 75.94]` | `77.81 [69.22, 85.78]` | `75.47 [67.97, 82.14]` | `0.00%` |
| Hybrid Ablation | **Hard-PLC + Proposed 225p RL Residual (12/16 UEs)** | `100.0*` | **`75.63 [74.05, 76.84]`** | `77.19 [66.88, 87.03]` | `99.22 [97.81, 100.00]` | `90.05 [85.10, 94.38]` | `0.00%` |
| Same-Coll NoVQ | **Matched 225p NoVQ-RL (lam=6.0, Equal Shell)** | `100.0*` | **`69.55 [68.23, 70.73]`** | `78.59 [68.44, 88.28]` | `95.16 [90.47, 98.75]` | `88.91 [84.06, 93.12]` | `0.03%` |
| MARL Baseline | **5s-Stabilized 2-Tier QMIX + Equal Shell** | `100.0*` | **`67.64 [66.51, 68.69]`** | `67.03 [56.09, 78.28]` | `78.28 [69.69, 86.56]` | `74.95 [67.76, 81.46]` | `12.08%` |
| MARL (Unshielded) | **5s-Stabilized 2-Tier QMIX (Unshielded)** | `97.24 [94.01, 99.53]` | **`67.86 [66.76, 68.89]`** | `37.97 [26.88, 49.38]` | `47.34 [36.56, 58.59]` | `48.02 [37.24, 58.85]` | `0.00%` |
| Linear RL Baseline | **40-Param CEM-RL Linear Policy + Equal Shell** | `100.0*` | **`72.27 [71.16, 73.41]`** | `74.22 [63.91, 84.53]` | `84.84 [77.50, 91.25]` | `81.93 [75.57, 87.60]` | `0.00%` |
| 0-RL Pure Rule | **True 0-RL-Param Hard-PLC + VQ-DPP Rule** | `100.0*` | **`62.52 [61.40, 63.70]`** | `75.00 [64.06, 85.94]` | `89.06 [81.25, 95.31]` | `85.94 [80.21, 91.15]` | `0.00%` |
| Combinatorial Solver | **Myopic Exact 1-Batch Branch-and-Bound** | `100.0*` | **`71.42 [70.69, 72.17]`** | `73.44 [62.50, 84.38]` | `96.88 [92.19, 100.00]` | `84.90 [78.65, 90.62]` | `0.00%` |
| Hybrid CG Baseline | **Two-Stage Static-CG + Dynamic Residual (10 Seeds)** | `99.84 [99.43, 100.00]` | **`64.17 [63.30, 65.06]`** | `29.06 [19.53, 39.22]` | `21.25 [11.09, 32.34]` | `44.06 [36.15, 51.67]` | `0.00%` |

### Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 5`: `5/5` Passed; Unshielded `Raw vs Raw` Also `5/5` Passed)
| Hypothesis | Mean Diff (`95% CI`) | Clustered Boot `p_raw` | **Holm `p_adj`** | Episode W/T/L (`Exact Sign p`) |
|---|---|---|---|---|
| C1: Proposed vs. Matched NoVQ-RL (lam=6.0) | **`+6.53 pp [+4.64, +8.19]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| C2: Proposed vs. True 0-RL Hard-PLC + VQ-DPP | **`+13.55 pp [+11.94, +14.90]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| C3: Proposed vs. 40-Param Linear CEM-RL | **`+3.80 pp [+2.01, +5.33]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| C4: Proposed vs. 5s 2-Tier QMIX + Equal Shell | **`+8.43 pp [+6.62, +10.15]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |
| C5: Proposed vs. Myopic Exact 1-Batch B&B | **`+4.65 pp [+3.13, +5.79]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) |

## Table II: Held-Out Blind Generalization & Explicit Applicability Boundaries (Both `Raw` & `Backstop` Shown)

| Regime | `VQ-RL Raw` (SLA / Async) | `VQ-RL Backstop` (SLA / Async) | `40p Linear RL` (SLA / Async) | `Hard-PLC Rule` (SLA / Async) | `Backstop - Linear` Async (`boot_p`) |
|---|---|---|---|---|---|
| `fixed_res_20ue` | `100.0% / 67.91%` | **`100.0% / 67.79%`** | `100.0% / 61.56%` | `100.0% / 53.07%` | `+6.23 pp` (`< 2.5e-04`) |
| `congested_24ue` | `100.0% / 86.54%` | **`100.0% / 86.50%`** | `100.0% / 85.68%` | `100.0% / 79.50%` | `+0.83 pp` (`0.3080`) |
| `congested_32ue` | `100.0% / 83.54%` | **`100.0% / 83.52%`** | `100.0% / 82.07%` | `100.0% / 79.15%` | `+1.45 pp` (`0.0740`) |
| `scale_24ue` | `100.0% / 91.65%` | **`100.0% / 91.65%`** | `100.0% / 92.62%` | `100.0% / 87.36%` | `-0.97 pp` (`0.0190`) |
| `scale_32ue` | `100.0% / 92.96%` | **`100.0% / 92.97%`** | `100.0% / 94.91%` | `100.0% / 94.35%` | `-1.95 pp` (`< 2.5e-04`) |
| `multicell_ici_surge` | `97.5% / 67.85%` | **`98.6% / 66.83%`** | `94.8% / 63.58%` | `96.9% / 51.81%` | `+3.24 pp` (`< 2.5e-04`) |
| `unaligned_2hop_tsn` | `100.0% / 60.00%` | **`100.0% / 59.95%`** | `99.4% / 59.12%` | `100.0% / 54.17%` | `+0.83 pp` (`0.3625`) |
| `mix_plc_heavy` | `99.1% / 74.41%` | **`99.7% / 74.12%`** | `99.4% / 71.50%` | `92.2% / 55.19%` | `+2.62 pp` (`0.0160`) |
| `eesm_nom` | `100.0% / 67.79%` | **`99.8% / 67.50%`** | `99.8% / 63.87%` | `100.0% / 53.11%` | `+3.64 pp` (`< 2.5e-04`) |
| `eesm_olla` | `98.9% / 48.13%` | **`98.0% / 47.55%`** | `96.2% / 43.86%` | `96.9% / 28.13%` | `+3.69 pp` (`< 2.5e-04`) |
| `eesm_bler20` | `80.0% / 32.40%` | **`76.6% / 31.75%`** | `70.3% / 29.07%` | `73.4% / 21.70%` | `+2.68 pp` (`< 2.5e-04`) |

## Table III: Standalone C++17 Protocol-Stack Snapshot & Closed-Loop Validation

> **Cross-Stack Scope & `32UE` Boundary Note (`S1-B`)**: `0 / 624` parity certifies exact single-batch grant identity on shared input snapshots across 13 policy families. Closed-loop `16UE` nominal and channel-stress columns preserve all directional rankings (`76.72%` C++17 vs `76.07%` Python, `+0.64 pp`), whereas `32UE Congested` (`~64%` PRB utilization, `100.0%` SLA across all arms including `CG_Type1_PF`) enters the same periodic-slack-abundant regime as `scale_24ue / scale_32ue`, where aggressive 1-layer linear scoring (`88.98%`) slightly exceeds conservative 2-layer VQ-RL (`85.94%`).

| Policy (`0 / 624` Snapshot Mismatches) | `16UE Nom` (SLA / Async) | `16UE OLLA-Shock` | `16UE BLER20 Imp` | `16UE EESM-3dB` (Pre-LA -> Post-LA BLER) | `32UE Congested` (SLA / Async) |
|---|---|---|---|---|---|
| Proposed 225p VQ-RL (Raw) | `100.0% / 76.77%` | `99.4%` | `59.4%` | `69.1%` (`18.4% -> 8.6%`) | `100.0% / 85.93%` |
| Proposed 225p VQ-RL + Backstop | `100.0% / 76.72%` | `99.5%` | `67.8%` | `72.7%` (`18.2% -> 8.7%`) | `100.0% / 85.94%` |
| Matched 225p NoVQ-RL (lam=6.0) | `99.5% / 70.07%` | `83.6%` | `61.1%` | `9.1%` (`18.7% -> 15.0%`) | `100.0% / 82.96%` |
| 40-Param Linear CEM-RL | `100.0% / 75.17%` | `98.9%` | `46.9%` | `64.4%` (`21.2% -> 7.7%`) | `100.0% / 88.98%` |
| Hard-PLC + Pure VQ-DPP Rule | `100.0% / 65.07%` | `100.0%` | `56.2%` | `67.2%` (`19.6% -> 9.7%`) | `100.0% / 84.61%` |
| 5s 2-Tier QMIX + Equal Shell | `100.0% / 72.05%` | `99.4%` | `29.8%` | `68.0%` (`20.1% -> 8.0%`) | `100.0% / 83.67%` |
