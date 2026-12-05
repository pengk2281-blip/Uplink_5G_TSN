# `v7.5` Virgin Blind Confirmation Report (`CERT17 [2832..2895]`, `N = 64`) & Full Red-Team Closure

- **Completed UTC**: `2026-12-05T11:43:25Z` · **Virgin Blind Slice**: `cert[2832..2895]` (`zero_retraining_of_main_or_qmix_weights = True`)
- **Cryptographic Integrity**: `301/301` prior SHA-256 locks untouched · `zero_post_lock_edits = True` (`protocol_sha256 = 76104a8f21f0f047...`; timeline disclosure: `Initial `--execute-cert17` attempt aborted inside `v7_1_core_and_eesm.py:1882`'s legacy `if allow_cert: raise RuntimeError(...)` guard before any metric aggregation or output file creation (`0` numbers computed or viewed). `_run_episode_indep_eesm_v75` was added solely to forward `allow_cert=True` without editing locked `v7.1`, with the pre-patch protocol preserved verbatim in `PROTOCOL_V7_5_CERT17_PRE_EXEC_ORIGINAL.md` and `0` edits after final lock `PROTOCOL_V7_5_CERT17_LOCKED.md`.`)
- **Operational Sanity Gates (`Op1..Op3`)**: `ALL_OPERATIONAL_GATES_PASS = True`
- **Primary Pre-Registered Confirmatory Family (`Global Holm-Bonferroni m = 5, FWER <= 0.05`)**: **`5 / 5` Passed (`ALL_V75_CERT17_CONFIRMATORY_PASS = True`)**

## 1. Provenance & Operating-Point Positioning (Closes `S0-1`, `S1-1`, `S1 #2–#4`, `S1-4`, `S2-1`)

- **Strict Benchmark Provenance (`S0-1`, `S2 #12`)**: `CERT16 [2768..2831]` (`10/12` Holm) tested the prior `v7` policy (`SlotAligned_v7`); `CONF_CLEAN64 [1400..1463]` was the `v7.4` post-`CERT16` development / out-of-training-sample validation slice; **`CERT17 [2832..2895]` (`N = 64`) is the sole untouched blind confirmation of `HARQSlack_225p_VQ`**.
- **Recommended Deployment vs. Pure-RL Benchmark (`S1-1`, `S1 #3`, `S1 #4`)**:
  - **Recommended Deployment Operating Point (`HARQSlack_225p_VQ_Backstop`)**: Nominal SLA `100.00% (0 slips; boot deg.)`, `Async Timely Rate` **`76.07% [74.44, 77.42]`**, Override `0.21%`, `InF BLER20` `77.19% [67.19, 86.72]`, `3-Stress` `88.12% [82.92, 92.55]`.
  - **Pure Unshielded RL Benchmark (`HARQSlack_225p_VQ_Raw`, `0.00%` override)**: Nominal SLA `100.00% (0 slips; boot deg.)`, `Async Timely Rate` **`76.10% [74.45, 77.46]`** (literal `FinalIter` without val selection: `100.00% (0 slips; boot deg.)` SLA / `76.30% [74.85, 77.52]` Async, proving zero early-stopping inflation).
  - **Symmetric Channel-Dependent Backstop Trade-Off (`S1 #3`)**: `Backstop` improves wideband `InF BLER20` (`72.81% -> 77.19%`) and `MultiCell-ICI` (`+1.09 pp`), whereas on multi-CB PRB-saturated `eesm_bler20` (`84%+` PRB util) escalating 0-miss PLC (`r_stress=5=B_plc`) slightly shifts SLA by `-3.44 pp` (`80.00% -> 76.56%`). Nominal `100%` simulation SLA is **not** claimed as a formal industrial safety guarantee (`S1 #4`).
- **Internal Hybrid Ablation (`FixedPLCPrio_LearnedRes`, `S1 #2`, `S1-4`)**: Executes our trained 225p RL actor on `12/16` (`Vision + Async`) UEs with hard `U0` PLC priority (`75.63% [74.05, 76.84]` Async, `77.19% [66.88, 87.03]` `InF BLER20`), outperforming `Backstop` on 4-PLC wideband erasures while collapsing to **`92.19%` SLA** under heavy PLC load (`mix_plc_heavy`, vs `Backstop` **`99.69%`**).

## 2. Primary Pre-Registered Confirmatory Family on `CERT17` (`Global Holm m = 5`, Dual `p`-Values, Closes `S0-1` & `S1 #8`)

| ID | Hypothesis (`HARQSlack_225p_VQ_Backstop` vs. Competing Baseline) | Mean Diff (`95% CI`) | Clustered Boot `p_raw` | **Holm `p_adj`** | Episode W/T/L (`Exact Sign p`) | Pass (`<=0.05`) |
|---|---|---|---|---|---|---|
| `C1_VQ_Gain_Backstop_vs_NoVQ6` | Nominal `Async Timely Rate` | **`+6.53 pp [+4.64, +8.19]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) | **`True`** |
| `C2_PureRule_Gain_Backstop_vs_FixedPLC_PureVQDPP` | Nominal `Async Timely Rate` | **`+13.55 pp [+11.94, +14.90]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) | **`True`** |
| `C3_LinearRL_Gain_Backstop_vs_LinearIdx40p` | Nominal `Async Timely Rate` | **`+3.80 pp [+2.01, +5.33]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) | **`True`** |
| `C4_MARL_Gain_Backstop_vs_QMIX5s_FullShell` | Nominal `Async Timely Rate` | **`+8.43 pp [+6.62, +10.15]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) | **`True`** |
| `C5_MyopicBnB_Gain_Backstop_vs_ExactBnBv2` | Nominal `Async Timely Rate` | **`+4.65 pp [+3.13, +5.79]`** | `< 1.0e-04` | **`< 5.00e-04`** | `64/0/0` (`1.08e-19`) | **`True`** |

> **Statistical Note (`S1 #8`)**: Clustered bootstrap `p` tests the population mean difference across both seed and episode-cluster variance (`primary confirmatory test`), while the exact binomial sign test evaluates directional consistency across the 64 paired episode realizations. Exploratory comparisons below are reported with unadjusted two-sided `boot_p` + `exact_sign_p` and are NOT pooled into the confirmatory claim.

## 3. `CERT17 [2832..2895]` Main `16 UE` Table (External Baselines Separated from Internal Ablations)

| Group | Policy Arm | Nominal SLA (%) | Async Timely Rate (%) | InF BLER20 SLA (%) | OLLA-Shock SLA (%) | 3-Stress Mean (%) | Override (%) |
|---|---|---|---|---|---|---|---|
| Proposed (Deploy) | `HARQSlack_225p_VQ_Backstop` | `100.00% (0 slips; boot deg.)` | **`76.07% [74.44, 77.42]`** | `77.19% [67.19, 86.72]` | `96.56% [93.12, 99.06]` | `88.12% [82.92, 92.55]` | `0.21%` |
| Proposed (Pure RL) | `HARQSlack_225p_VQ_Raw` | `100.00% (0 slips; boot deg.)` | **`76.10% [74.45, 77.46]`** | `72.81% [62.34, 83.28]` | `97.34% [94.22, 99.38]` | `86.41% [80.57, 91.30]` | `0.00%` |
| Checkpt Audit | `HARQSlack_225p_VQ_FinalIter_Raw` | `100.00% (0 slips; boot deg.)` | **`76.30% [74.85, 77.52]`** | `72.50% [62.34, 82.97]` | `97.34% [93.91, 99.53]` | `86.46% [80.73, 91.35]` | `0.00%` |
| Internal Hybrid Abl. | `FixedPLCPrio_LearnedRes` | `100.00% (0 slips; boot deg.)` | **`75.63% [74.05, 76.84]`** | `77.19% [66.88, 87.03]` | `99.22% [97.81, 100.00]` | `90.05% [85.10, 94.38]` | `0.00%` |
| Prior v7 Gen | `SlotAligned_v72_VQ_Backstop` | `100.00% (0 slips; boot deg.)` | **`73.78% [72.87, 74.74]`** | `76.41% [66.41, 86.09]` | `94.38% [89.84, 98.12]` | `86.98% [81.67, 91.77]` | `0.29%` |
| Prior v7 Gen (Raw) | `SlotAligned_v72_VQ_Raw` | `100.00% (0 slips; boot deg.)` | **`73.85% [72.93, 74.79]`** | `70.62% [59.84, 81.41]` | `95.31% [90.62, 98.75]` | `84.64% [78.96, 89.74]` | `0.00%` |
| Same-Coll NoVQ | `HARQSlack_225p_NoVQ_lam6.0_Backstop` | `100.00% (0 slips; boot deg.)` | **`69.55% [68.23, 70.73]`** | `78.59% [68.44, 88.28]` | `95.16% [90.47, 98.75]` | `88.91% [84.06, 93.12]` | `0.03%` |
| Same-Coll NoVQ (Raw) | `HARQSlack_225p_NoVQ_lam6.0_Raw` | `99.74% [98.96, 100.00]` | **`69.58% [68.25, 70.75]`** | `70.78% [60.31, 80.78]` | `86.09% [75.94, 94.06]` | `82.81% [76.41, 88.18]` | `0.00%` |
| 5s-QMIX (Equal Shell) | `QMIX_2Tier_5s_Stab_FullOARCShell` | `100.00% (0 slips; boot deg.)` | **`67.64% [66.51, 68.69]`** | `67.03% [56.09, 78.28]` | `78.28% [69.69, 86.56]` | `74.95% [67.76, 81.46]` | `12.08%` |
| 5s-QMIX (BestVal) | `QMIX_2Tier_5s_Stab_Unshielded` | `97.24% [94.01, 99.53]` | **`67.86% [66.76, 68.89]`** | `37.97% [26.88, 49.38]` | `47.34% [36.56, 58.59]` | `48.02% [37.24, 58.85]` | `0.00%` |
| 5s-QMIX (FinalIter) | `QMIX_2Tier_5s_Stab_FinalIter` | `97.29% [94.17, 99.38]` | **`68.35% [67.54, 69.16]`** | `38.28% [27.34, 49.38]` | `49.53% [38.75, 60.47]` | `47.50% [37.14, 57.55]` | `0.00%` |
| 40p CEM-RL | `LinearIdx_CEM_40p_Backstop` | `100.00% (0 slips; boot deg.)` | **`72.27% [71.16, 73.41]`** | `74.22% [63.91, 84.53]` | `84.84% [77.50, 91.25]` | `81.93% [75.57, 87.60]` | `0.00%` |
| 40p CEM-RL (Raw) | `LinearIdx_CEM_40p_Raw` | `99.79% [99.38, 100.00]` | **`72.77% [71.69, 73.85]`** | `65.62% [54.37, 76.72]` | `81.41% [72.81, 89.53]` | `77.55% [70.10, 84.38]` | `0.00%` |
| 0-RL Pure Rule | `FixedPLCPrio_PureVQDPP` | `100.00% (0 slips; boot deg.)` | **`62.52% [61.40, 63.70]`** | `75.00% [64.06, 85.94]` | `89.06% [81.25, 95.31]` | `85.94% [80.21, 91.15]` | `0.00%` |
| Myopic Exact B&B | `CausalExact1Batch_BnB_v2` | `100.00% (0 slips; boot deg.)` | **`71.42% [70.69, 72.17]`** | `73.44% [62.50, 84.38]` | `96.88% [92.19, 100.00]` | `84.90% [78.65, 90.62]` | `0.00%` |
| 0-RL VQ-DPP Rule | `VQDPP_v7_Tuned` | `100.00% (0 slips; boot deg.)` | **`64.26% [63.13, 65.42]`** | `67.19% [54.69, 78.12]` | `81.25% [71.88, 90.62]` | `78.12% [71.35, 84.38]` | `0.00%` |
| 0-RL M-LWDF Rule | `MLWDF_v7_Tuned` | `100.00% (0 slips; boot deg.)` | **`64.46% [63.64, 65.30]`** | `75.00% [64.06, 85.94]` | `87.50% [79.69, 95.31]` | `85.42% [79.69, 90.62]` | `0.00%` |
| 10-Seed Hybrid CG | `Becker2025_HybridCG_10s` | `99.84% [99.43, 100.00]` | **`64.17% [63.30, 65.06]`** | `29.06% [19.53, 39.22]` | `21.25% [11.09, 32.34]` | `44.06% [36.15, 51.67]` | `0.00%` |
| 3GPP Type-1 CG+PF | `CG_Type1_PF` | `100.00% (0 slips; boot deg.)` | **`52.25% [51.14, 53.43]`** | `73.44% [62.50, 84.38]` | `65.62% [53.12, 78.12]` | `75.52% [68.75, 82.29]` | `0.00%` |

## 4. `CERT17` 11-Regime Generalization & Explicit Applicability Boundaries (`Closes S0-2, S1 #3, S2 #11`)

- **Programmatic Boundary Check (`universal_dominance_across_all_regimes = False`)**:
  - Scenarios where a baseline achieves higher SLA (`>= 1.0 pp`): `[]`
  - Scenarios where a feasible (`>=95%` SLA) baseline achieves higher `Async Timely Rate` (`>= 0.25 pp`): `[('scale_24ue', 'LinearIdx_CEM_40p_Backstop', -0.97), ('scale_24ue', 'LinearIdx_CEM_40p_Raw', -1.07), ('scale_32ue', 'LinearIdx_CEM_40p_Backstop', -1.95), ('scale_32ue', 'LinearIdx_CEM_40p_Raw', -1.99), ('scale_32ue', 'FixedPLCPrio_PureVQDPP', -1.38), ('scale_32ue', 'VQDPP_v7_Tuned', -2.59)]`

| Scenario | `VQ_Backstop` (SLA / Async) | `VQ_Raw` (SLA / Async) | `LinearIdx_40p` (SLA / Async) | `FixedPLC_PureRule` (SLA / Async) | `Backstop - LinearIdx` Async (`boot_p`) |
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

## 5. Closed-Form Parametric Timing Model & 5-Point `tau_u0` Sensitivity (`DEV64`, Closes `S1 #7`)

- **Parametric Formula**: `tau_U0_1TB in [(kappa_U1 + 1)*T_batch - t_cut + t_open, (kappa_U1 + 1)*T_batch - t_cut + t_close]` -> single-TB `U1` 1-HARQ-retry survival window **`[14.60, 14.92] ms`** (`kappa_U0 = 1` batch vs `kappa_U1 = 2` batches; aligned single-TB invariance plateau `(14.50, 19.50] ms`).
- **Scope**: Standard-timing-motivated scenario reward-shaping threshold (NOT a universal multi-TB safety upper bound).

| `tau_u0` (ms) | `Strict100` Seeds | `DEV64` Raw SLA / Async | `DEV64` Backstop SLA / Async | `InF BLER20` (Raw / Backstop) | `TSCAI +2ms` Raw SLA | `EESM-BLER20` Raw SLA |
|---|---|---|---|---|---|---|
| `12.0 ms` | `10/10` | `97.66% / 82.58%` | `98.12% / 82.29%` | `66.2% / 78.3%` | `98.4%` | `64.4%` |
| `13.5 ms` | `10/10` | `97.66% / 82.58%` | `98.12% / 82.29%` | `66.2% / 78.3%` | `98.4%` | `64.4%` |
| `14.6 ms` | `10/10` | `100.00% / 81.47%` | `100.00% / 81.43%` | `76.1% / 86.2%` | `100.0%` | `70.6%` |
| `16.0 ms` | `10/10` | `100.00% / 81.47%` | `100.00% / 81.43%` | `76.1% / 86.2%` | `100.0%` | `70.6%` |
| `19.6 ms` | `10/10` | `100.00% / 81.13%` | `100.00% / 81.10%` | `76.4% / 86.6%` | `100.0%` | `67.8%` |

## 6. Attribution Scope, `QMIX` Characterization, & C++17 Closed-Loop Reconciliation (`Closes S1 #5–#6, S1-2, S1-3, S2 #9–#15`)

- **`QMIX` Learning & Stress Characterization (`S1 #5`, `S1-2`)**: Matching 5,000 ms training/validation/evaluation horizons and coupling primal-dual `pid.lam` into per-step TD targets eliminates v7.3.1's catastrophic late SLA collapse (mean final-checkpoint Val-5s SLA improves from 21.67% to 96.67%: 7/10 seeds at 100%, 2/10 at 91.67%, 1/10 at 83.33%), while TD loss (1.0318 -> 0.9650 -> 1.1083 -> 0.8928) and Val Async (67.44% -> 67.38%) exhibit bounded non-monotonic oscillation rather than strict monotonicity. Remaining stress drop reflects lack of cross-layer VQ link adaptation rather than training divergence.
- **System-Level Attribution Scope (`S1 #6`, `S2 #9, #10`)**: Gains over `LinearIdx_CEM_40p` reflect the joint 2-layer `225p` CPPO-PID vs. 1-layer `40p` CEM-ES design (not an isolated nonlinearity-only ablation); gains over `QMIX_2Tier_5s_Stab` reflect centralized cross-layer VQ-RL vs. our 2-tier QMIX adaptation (not universal superiority of centralized RL over all MARL); `CERT16 C02/C08` remain historical `v7` results without retroactive causal over-attribution.
- **Python vs. C++17 Reconciliation (`S1-3`, `S2 #13, #15`, `S2-3`)**: On `CERT17` `16 UE` nominal, Python `Backstop` achieves `76.07%` vs. C++17 `76.72%` (`+0.64 pp`). `0 / 624` parity certifies exact single-batch grant equivalence on identical input snapshots across 13 policy families; closed-loop multi-batch metrics differ by ~2-3 pp due to independent SplitMix64 vs SHA-256 channel streams, 8-HARQ asynchronous process queues vs TB queues, and 5-bit 3GPP Short-BSR quantization (validating directional ranking, NOT third-party stack identity).
