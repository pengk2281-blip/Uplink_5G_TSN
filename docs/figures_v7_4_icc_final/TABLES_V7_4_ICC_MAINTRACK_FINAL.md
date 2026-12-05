# 6-Page IEEE ICC/GLOBECOM Manuscript Tables (`v7.4` Unified Closure)

> **Terminology Note**: `Async Timely Rate (%)` denotes the **Asynchronous Event Timely Delivery Rate**
> (fraction of safety/inspection/AGV aperiodic messages of `200/400 B` delivered across the NW-TT/IEEE 802.1Qbv
> TSN egress port within their `15/20 ms` end-to-end deadline). `< 500 us` refers strictly to **pure C99 scheduling
> inference-kernel latency** (`8.29 us` P99 at `32 UE`).

## Table I: Out-of-Sample `16 UE` Main Comparison (`CONF_CLEAN64 [1400..1463]`, `10` Seeds x `64` Episodes)

| Method & Runtime Decision Role | Nominal SLA (%) | Async Timely Rate (%) | BLER20 SLA (%) | OLLA-Shock SLA (%) | 3-Stress Mean (%) | Runtime Override (%) |
|---|---|---|---|---|---|---|
| **Proposed 225p VQ-RL (Unshielded Raw, 0% Override)** | `100.00% (0 slips; boot deg.)` | **`75.82% [74.23, 77.16]`** | `69.53% [58.91, 79.22]` | `93.28% [87.97, 97.50]` | `86.98% [82.19, 91.15]` | `0.00%` |
| **Proposed 225p VQ-RL (Optional Stress Backstop)** | `100.00% (0 slips; boot deg.)` | **`75.76% [74.20, 77.07]`** | `80.31% [70.16, 89.06]` | `93.59% [88.44, 97.34]` | `90.83% [87.14, 94.38]` | `0.23%` |
| **Matched Same-Collector 225p NoVQ-RL (lam=6.0, Raw)** | `99.69% [98.85, 100.00]` | **`69.36% [68.07, 70.52]`** | `72.97% [63.12, 81.88]` | `85.62% [75.78, 94.06]` | `85.62% [80.78, 90.21]` | `0.00%` |
| **2-Tier QMIX (5s Horizon-Matched, Primal-Dual Stabilized)** | `98.59% [96.93, 99.64]` | **`67.54% [66.41, 68.57]`** | `34.06% [23.59, 44.84]` | `39.06% [28.59, 50.47]` | `42.76% [32.40, 53.33]` | `0.00%` |
| **40-Param CEM-RL Linear Policy (Unshielded Raw)** | `100.00% (0 slips; boot deg.)` | **`72.42% [71.34, 73.52]`** | `59.53% [47.81, 70.94]` | `75.78% [65.94, 85.31]` | `76.15% [68.65, 82.55]` | `0.00%` |
| **Hybrid Hard-PLC + 225p RL Residual (12/16 UEs RL)** | `100.00% (0 slips; boot deg.)` | **`75.35% [73.85, 76.54]`** | `82.03% [71.88, 90.47]` | `97.81% [94.84, 99.69]` | `93.28% [90.16, 96.41]` | `0.00%` |
| **True 0-RL-Param Hard-PLC + VQ-DPP Rule** | `100.00% (0 slips; boot deg.)` | **`62.06% [60.87, 63.24]`** | `79.69% [68.75, 89.06]` | `85.94% [76.56, 93.75]` | `88.54% [83.85, 93.23]` | `0.00%` |
| **Myopic Exact 1-Batch Branch-and-Bound Solver** | `100.00% (0 slips; boot deg.)` | **`71.09% [70.28, 71.93]`** | `76.56% [65.62, 85.94]` | `87.50% [78.12, 95.31]` | `87.50% [82.81, 91.67]` | `0.00%` |
| **Two-Stage Hybrid Static-CG + Dynamic Residual (10 Seeds)** | `100.00% (0 slips; boot deg.)` | **`63.78% [63.00, 64.58]`** | `29.69% [20.00, 39.84]` | `23.44% [11.72, 36.41]` | `46.82% [39.22, 54.95]` | `0.00%` |

### Key Paired Head-to-Head Effect Sizes (`HARQSlack_225p_VQ_Raw` vs. Baselines)
- vs. **True `0`-RL-Param `FixedPLCPrio_PureVQDPP`**: **`+13.76 pp`** `[`+12.12, +15.10`]`, W/T/L = `[64, 0, 0]`, exact sign `p = 1.08e-19`.
- vs. **`40`-Param CEM-RL `LinearIdx_CEM_40p_Raw`**: **`+3.40 pp`** `[`+1.56, +4.92`]`, W/T/L = `[64, 0, 0]`, exact sign `p = 1.08e-19`.
- vs. **Matched Same-Collector `HARQSlack_225p_NoVQ_lam6.0_Raw`**: **`+6.45 pp`** `[`+4.51, +8.11`]`, exact sign `p = 1.08e-19`.
- vs. **Non-Divergent `5s` `QMIX_2Tier_5s_Stab` (`BestVal` / `FinalIter`)**: **`+8.27 pp`** / **`+7.77 pp`**, exact sign `p = 1.08e-19`.

## Table II: Multi-Scale (`20/24/32 UE`), Multi-Cell ICI, Tandem-TSN, & `IndepEESM` Generalization

| Regime | Proposed VQ-RL Raw (SLA / Async) | LinearIdx 40p Raw (SLA / Async) | FixedPLC Pure Rule (SLA / Async) | 5s-QMIX Stab (SLA / Async) |
|---|---|---|---|---|
| `fixed_res_20ue` | **`100.0% / 67.63%`** | `99.5% / 61.98%` | `100.0% / 52.56%` | `97.3% / 60.65%` |
| `congested_24ue` | **`100.0% / 86.50%`** | `100.0% / 85.81%` | `100.0% / 79.13%` | `98.4% / 82.83%` |
| `congested_32ue` | **`99.7% / 83.51%`** | `98.6% / 82.41%` | `100.0% / 79.33%` | `98.3% / 79.77%` |
| `scale_24ue` | **`100.0% / 91.65%`** | `100.0% / 92.71%` | `100.0% / 87.04%` | `98.8% / 89.89%` |
| `scale_32ue` | **`99.8% / 92.94%`** | `99.1% / 94.98%` | `100.0% / 94.51%` | `98.6% / 93.00%` |
| `multicell_ici_surge` | **`88.9% / 67.00%`** | `82.8% / 64.05%` | `95.3% / 52.43%` | `66.9% / 60.68%` |
| `unaligned_2hop_tsn` | **`100.0% / 59.40%`** | `100.0% / 58.92%` | `100.0% / 54.54%` | `93.6% / 57.31%` |
| `mix_plc_heavy` | **`99.8% / 74.12%`** | `98.4% / 72.02%` | `81.2% / 55.11%` | `89.8% / 66.69%` |
| `eesm_nom_raw` | **`100.0% / 67.16%`** | `99.2% / 63.55%` | `100.0% / 52.65%` | `88.6% / 59.31%` |
| `eesm_olla` | **`99.7% / 47.67%`** | `98.6% / 45.27%` | `100.0% / 27.50%` | `20.0% / 36.18%` |
| `eesm_bler20` | **`76.7% / 32.02%`** | `58.3% / 29.10%` | `70.3% / 21.20%` | `3.9% / 23.55%` |

## Table III: Independent C++17 3GPP-MAC/8-HARQ/802.1Qbv Directional & Snapshot Parity Validation

| Arm (`0 / 624` Snapshot Grant Mismatches) | `16UE Nom Raw` (SLA / Async) | `16UE OLLA-Shock` | `16UE BLER20 Imp` | `16UE EESM-3dB` (Pre-LA / Post-LA BLER) | `32UE Congested` (SLA / Async) |
|---|---|---|---|---|---|
| `HARQSlack_225p_VQ_Raw` | `100.0% / 78.73%` | `99.8%` | `65.8%` | `78.4%` (`18.3% -> 9.0%`) | `100.0% / 86.06%` |
| `HARQSlack_225p_VQ_Backstop` | `100.0% / 78.73%` | `100.0%` | `75.9%` | `79.1%` (`18.2% -> 9.2%`) | `100.0% / 86.08%` |
| `HARQSlack_225p_NoVQ_lam6.0_Raw` | `96.6% / 70.65%` | `63.9%` | `31.7%` | `8.0%` (`18.8% -> 15.2%`) | `100.0% / 82.90%` |
| `LinearIdx_CEM_40p_Raw` | `100.0% / 76.68%` | `99.8%` | `41.6%` | `64.2%` (`22.0% -> 7.4%`) | `100.0% / 89.27%` |
| `FixedPLCPrio_PureVQDPP` | `100.0% / 69.42%` | `100.0%` | `71.9%` | `75.0%` (`19.3% -> 10.1%`) | `100.0% / 84.81%` |
| `QMIX_2Tier_5s_Stab_Unshielded` | `93.8% / 66.16%` | `12.5%` | `12.2%` | `0.0%` (`22.9% -> 22.9%`) | `98.4% / 81.34%` |
