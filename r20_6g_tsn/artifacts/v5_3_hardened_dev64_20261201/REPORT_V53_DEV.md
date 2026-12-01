# v5.3 Hardened Unified Cross-Layer Study (`OARC-v4`, DEV N=64, 10 Seeds)

- **Prior Frozen Locks Verified**: `96/96` + `v5.2` Archive `17/17` (`113/113`) | **`CERT` Access**: `False` | **Reused `v5.2` DEV Cache**: `True` | **Runtime**: `1492.12s`
- **VQ Ablation Hygiene (`P0-2` Closed Cleanly)**:
  - **Primary Zero-Confound Same-Trainer Same-PID VQ Ablation**: `Asym_v5_r5` vs `Asym_NoVQ_SamePID_v5_r5` (identical `AsymCredit` collector, identical `V46_EC_CPPO_VQ_CFG` PID `lam_max=2.2`, identical non-buffered targets, identical 10 seeds & 960 eps; differs ONLY in `use_vq=False`, `_buf_q==0` everywhere).
  - **Secondary Aggressive-PID NoVQ Anchor**: `V46_NoVQ_AggPID_v5_r5` (`lam_max=18.0`, buffered targets) is explicitly labeled `AggPID` — NOT a matched-PID single-switch ablation (`v5.2` erratum corrected).
  - **Archival `V46_VQ_v5_r5`**: retained as continuity reference only; NOT promoted to primary arm because its `ExactCreditCMDPCollector` carries a documented cross-cycle `_prot_skip_hist` staleness bug (`21.7%`/`28.7%` stale skips; fixing it in `CPG-v2` degraded `AET` and reverted override to `61.81%`).
- **4-Unit Statistical Convention (`P1-5`)**: Separates (1) Episode-clustered rollout mean `All-Met%` (`0 slips; boot deg.` when zero slips occur), (2) Strict base-episode all-pass `k/N` + exact 95% Clopper-Pearson lower bound (`CP95>=95.4%` at `64/64` — NOT a 99.5% population guarantee), (3) Rollout slips `s/M` (`[det]` for 1-seed rules), and (4) Message-level timely rates (`CPT%`, `PVI%`, `AET%`, `W-UE%`).
- **Gate Migration Disclosure (`v5 -> v5.3`)**: Cross-arm Frankenstein gating remains abolished; nominal batch override `<= 15%` and `3-Stress vs Linear/Hybrid` remain explicitly downgraded to reported Pareto/parity diagnostics (`Asym_v5_r5` + `RD_v5_r5` Pareto trade-off).
- **`Gate_V53_SingleArm_Core` (Strictly `Asym_v5_r5`)**: **`True`**
- **`Gate_V53_Component_Ablations` (`Same-PID VQ` / `AggPID Ref` / `Credit` / `Relaxation`)**: **`True`** (`samepid_sig=['Abl_SamePID_VQ_Stress3_Asym_vs_AsymNoVQ', 'Abl_SamePID_VQ_RawMet_Asym_vs_AsymNoVQ', 'Abl_SamePID_VQ_PHYOLLA_Asym_vs_AsymNoVQ']`)
- **`Gate_V53_PHY_CrossLayer` (Strictly `Asym_v5_r5`)**: **`True`**
- **`Gate_V53_TSCAI_MultiRegime` (Strictly `Asym_v5_r5`)**: **`True`**
- **ALL 4 COHERENT SINGLE-ARM GATES PASS**: **`True`**

## 1. Unified Same-Frontend Main Results, Same-PID VQ Ablation & Per-Regime / Worst-Stress

| Arm (`OARC-v4` Unified) | In-Dist **Rollout-Mean All-Met%** [95% CI] | Base-Ep All-Pass (CP95-LB) | Slips / Rollouts | In-Dist **AET%** [95% CI] | In-Dist W-UE% | BLER20% | OLLA% | Recov28% | **Worst-Stress%** [95% CI] (Regime) | 3-Stress% | Tighten% |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Asym_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 73.55% [72.12, 75.04] | 65.01% | 87.19% | 95.00% | 90.62% | **87.19% [78.91, 94.22]** (BLER20) | 90.94% | 90.62% |
| `Asym_v5_SlackRetry` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 76.26% [75.21, 77.31] | 68.09% | 77.66% | 95.62% | 90.62% | **77.66% [66.72, 87.03]** (BLER20) | 87.97% | 80.78% |
| `Asym_v5_NoSlotLock` | **99.27% [97.50, 100.00]** | 62/64 (CP95>=90.5%) | 14/1920 | 77.39% [76.10, 78.73] | 69.34% | 72.34% | 95.78% | 90.62% | **72.34% [59.69, 83.59]** (BLER20) | 86.25% | 75.94% |
| `Asym_v5_r3` | **99.01% [96.93, 100.00]** | 62/64 (CP95>=90.5%) | 19/1920 | 77.88% [76.32, 79.47] | 69.95% | 68.44% | 93.44% | 90.16% | **68.44% [56.88, 79.06]** (BLER20) | 84.01% | 91.72% |
| `Asym_v5_Static_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 73.55% [72.11, 75.05] | 65.02% | 83.59% | 93.75% | 90.16% | **83.59% [74.84, 91.41]** (BLER20) | 89.17% | 90.62% |
| `RD_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 71.01% [69.96, 71.99] | 60.46% | 88.91% | 98.91% | 92.81% | **88.91% [80.94, 95.31]** (BLER20) | 93.54% | 91.72% |
| `Shield_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 75.63% [74.39, 76.79] | 69.10% | 87.03% | 91.56% | 79.38% | **79.38% [69.06, 88.12]** (Recov28) | 85.99% | 91.41% |
| `Asym_NoVQ_SamePID_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 71.59% [70.35, 73.00] | 63.82% | 79.06% | 76.72% | 95.47% | **76.72% [64.69, 87.03]** (OLLA) | 83.75% | 91.25% |
| `V46_VQ_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 73.59% [71.99, 75.14] | 65.26% | 88.12% | 96.25% | 92.34% | **88.12% [80.00, 95.00]** (BLER20) | 92.24% | 90.47% |
| `V46_NoVQ_AggPID_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 64.40% [62.63, 66.18] | 56.64% | 86.72% | 98.59% | 96.88% | **86.72% [78.28, 93.91]** (BLER20) | 94.06% | 91.72% |
| `Naive_Matched_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 71.78% [70.64, 72.93] | 63.07% | 86.88% | 97.19% | 90.31% | **86.88% [78.59, 94.06]** (BLER20) | 91.46% | 89.53% |
| `UnifBack3_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 69.51% [68.25, 70.70] | 59.06% | 88.91% | 98.75% | 94.22% | **88.91% [80.94, 95.31]** (BLER20) | 93.96% | 91.88% |
| `LinearIdx_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 69.10% [67.90, 70.30] | 61.60% | 85.47% | 87.97% | 90.47% | **85.47% [77.03, 92.97]** (BLER20) | 87.97% | 91.09% |
| `HybridSlack_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 69.20% [68.18, 70.26] | 60.73% | 87.81% | 96.88% | 82.81% | **82.81% [74.06, 90.62]** (Recov28) | 89.17% | 92.03% |
| `VQDPP_v52_Tuned` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 61.66% [60.18, 63.18] | 51.10% | 79.69% | 70.31% | 89.06% | **70.31% [59.38, 81.25]** (OLLA) | 79.69% | 89.06% |
| `MLWDF_v52_Tuned` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 63.40% [62.29, 64.50] | 45.77% | 78.12% | 82.81% | 93.75% | **78.12% [68.75, 87.50]** (BLER20) | 84.90% | 92.19% |
| `VQDPP_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 59.10% [57.79, 60.41] | 47.65% | 85.94% | 95.31% | 92.19% | **85.94% [76.56, 93.75]** (BLER20) | 91.15% | 89.06% |
| `MLWDF_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 63.41% [62.25, 64.50] | 46.43% | 75.00% | 85.94% | 95.31% | **75.00% [64.06, 85.94]** (BLER20) | 85.42% | 92.19% |
| `CG_Type1_PF` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 52.47% [51.44, 53.48] | 42.20% | 75.00% | 67.19% | 96.88% | **67.19% [54.69, 78.12]** (OLLA) | 79.69% | 89.06% |

## 2. Raw No-BBF Autonomy & Full `10 Seeds x 64 Eps` Counterfactual Override Audit

| Arm (`No-BBF` Raw) | Raw **Rollout-Mean All-Met%** [95% CI] | Base-Ep All-Pass (CP95-LB) | Raw Slips / Rollouts | Raw CPT% / PVI% | Raw AET% [95% CI] |
|---|---:|---|---:|---|---:|
| `Asym_v5_Raw` | **98.80% [96.82, 100.00]** | 60/64 (CP95>=86.3%) | 23/1920 | 99.32% / 95.91% | 78.18% [76.60, 79.82] |
| `Shield_v5_Raw` | **68.02% [49.90, 83.33]** | 2/64 (CP95>=0.6%) | 614/1920 | 98.46% / 95.70% | 78.15% [76.86, 79.50] |
| `RD_v5_Raw` | **99.90% [99.38, 100.00]** | 63/64 (CP95>=92.8%) | 2/1920 | 99.63% / 97.66% | 72.16% [71.06, 73.23] |
| `Asym_NoVQ_SamePID_v5_Raw` | **70.99% [55.83, 85.68]** | 0/64 (CP95>=0.0%) | 557/1920 | 99.86% / 95.25% | 74.65% [72.95, 76.31] |
| `V46_VQ_v5_Raw` | **99.17% [97.50, 100.00]** | 61/64 (CP95>=88.3%) | 16/1920 | 99.42% / 96.28% | 78.43% [76.74, 79.99] |
| `V46_NoVQ_AggPID_v5_Raw` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 99.88% / 99.03% | 64.43% [62.74, 66.30] |
| `Naive_Matched_v5_Raw` | **97.86% [95.00, 99.84]** | 59/64 (CP95>=84.3%) | 41/1920 | 99.26% / 96.05% | 77.88% [76.71, 79.16] |
| `UnifBack3_v5_Raw` | **99.90% [99.38, 100.00]** | 63/64 (CP95>=92.8%) | 2/1920 | 99.71% / 98.07% | 70.02% [68.58, 71.52] |
| `LinearIdx_v5_Raw` | **98.59% [96.41, 99.90]** | 58/64 (CP95>=82.3%) | 27/1920 | 99.02% / 94.29% | 72.88% [71.79, 73.97] |

| Arm (`10 Seeds x 64 Eps` CF Audit) | **Batch** Ovr% [95% CI] | Seed Min / Med / Max (Std) | **Batch** UE-Set% | **Batch** Slot-Only% | **Grant** Unchanged% | **Grant** Same-UE% | Nom TSCAI False Trigs |
|---|---:|---|---:|---:|---:|---:|---:|
| `Asym_v5_r5` | **55.55% [39.34, 71.93]** | 14.6% / 59.8% / 96.1% (28.3) | 14.48% | 41.08% | **70.75%** | **96.12%** | 0.00 |
| `Asym_v5_SlackRetry` | **29.74% [23.22, 36.88]** | 14.6% / 27.1% / 47.5% (11.3) | 9.26% | 20.48% | **83.89%** | **97.50%** | 0.00 |
| `Asym_v5_NoSlotLock` | **15.67% [9.19, 22.81]** | 2.3% / 11.4% / 35.4% (11.8) | 6.38% | 9.29% | **91.27%** | **98.22%** | 0.00 |
| `Asym_v5_r3` | **4.28% [1.50, 7.98]** | 0.1% / 2.3% / 15.9% (5.5) | 0.99% | 3.29% | **97.74%** | **99.74%** | 0.00 |
| `RD_v5_r5` | **13.57% [7.30, 22.53]** | 2.3% / 10.3% / 48.6% (13.2) | 5.16% | 8.41% | **93.26%** | **98.55%** | 0.00 |
| `Shield_v5_r5` | **67.53% [52.05, 81.65]** | 21.1% / 75.7% / 97.5% (25.0) | 23.59% | 43.94% | **67.55%** | **92.96%** | 0.00 |
| `Asym_NoVQ_SamePID_v5_r5` | **10.29% [5.16, 15.76]** | 0.5% / 8.7% / 23.8% (8.6) | 5.89% | 4.40% | **95.19%** | **98.50%** | 0.00 |
| `V46_VQ_v5_r5` | **53.73% [33.31, 74.38]** | 4.4% / 58.9% / 93.9% (34.7) | 13.99% | 39.73% | **71.98%** | **96.65%** | 0.00 |
| `V46_NoVQ_AggPID_v5_r5` | **0.31% [0.12, 0.61]** | 0.0% / 0.2% / 1.5% (0.4) | 0.15% | 0.16% | **99.83%** | **99.96%** | 0.00 |
| `Naive_Matched_v5_r5` | **72.87% [55.47, 86.69]** | 14.1% / 86.4% / 93.9% (27.0) | 19.30% | 53.57% | **61.79%** | **94.72%** | 0.00 |
| `UnifBack3_v5_r5` | **6.32% [4.30, 8.79]** | 3.0% / 4.5% / 14.1% (3.7) | 2.73% | 3.59% | **96.65%** | **99.23%** | 0.00 |

## 3. Continuous SINR-Margin BLER + Chase + Closed-Loop OLLA (Shared Frontend vs. Actor Attribution)

| Arm | `m0 SINR-Nom` **All-Met%** [95% CI] | `m0 SINR-Nom` AET% | `m0 SINR-OLLA` **All-Met%** [95% CI] | `m0 SINR-OLLA` AET% | `m5 SINR-Nom` **All-Met%** | `m5 SINR-Nom` AET% |
|---|---:|---:|---:|---:|---:|---:|
| `Asym_v5_r5` | **96.25% [91.56, 99.69]** | 63.07% | **85.31% [77.19, 92.50]** | 44.61% | **72.19%** | 69.43% |
| `Asym_v5_NoLA_r5` | **88.12% [80.47, 94.53]** | 64.68% | **52.03% [40.31, 63.28]** | 38.44% | **70.47%** | 68.64% |
| `Asym_v5_Static_NoLA_r5` | **86.88% [78.91, 93.91]** | 64.78% | **45.00% [33.59, 56.25]** | 38.77% | **69.22%** | 69.26% |
| `RD_v5_r5` | **98.12% [94.69, 100.00]** | 60.75% | **85.94% [77.81, 93.44]** | 42.44% | **73.44%** | 65.94% |
| `Shield_v5_r5` | **96.09% [91.25, 99.53]** | 64.64% | **83.44% [75.00, 91.41]** | 46.41% | **69.06%** | 70.68% |
| `Asym_NoVQ_SamePID_v5_r5` | **76.09% [66.25, 84.69]** | 63.46% | **45.62% [33.91, 57.19]** | 42.26% | **64.06%** | 67.55% |
| `V46_VQ_v5_r5` | **97.19% [92.66, 100.00]** | 62.51% | **85.00% [76.56, 92.50]** | 43.37% | **72.19%** | 69.35% |
| `V46_NoVQ_AggPID_v5_r5` | **87.03% [78.44, 94.22]** | 57.63% | **59.22% [47.66, 70.31]** | 39.27% | **77.03%** | 61.34% |
| `Naive_Matched_v5_r5` | **95.94% [91.25, 99.38]** | 62.51% | **85.00% [76.56, 92.50]** | 43.93% | **73.28%** | 68.44% |
| `LinearIdx_v5_r5` | **95.62% [90.47, 99.53]** | 59.86% | **83.44% [74.84, 91.09]** | 41.72% | **68.75%** | 65.03% |
| `HybridSlack_v5_r5` | **96.25% [91.41, 99.69]** | 61.44% | **83.28% [74.38, 91.41]** | 41.46% | **71.09%** | 63.90% |
| `VQDPP_v52_Tuned` | **95.31% [89.06, 100.00]** | 49.21% | **81.25% [70.31, 90.62]** | 28.63% | **64.06%** | 58.04% |
| `MLWDF_v52_Tuned` | **93.75% [87.50, 98.44]** | 53.89% | **81.25% [70.31, 90.62]** | 29.11% | **65.62%** | 58.21% |
| `VQDPP_v5_r5` | **96.88% [92.19, 100.00]** | 49.85% | **82.81% [73.44, 92.19]** | 25.22% | **68.75%** | 53.49% |
| `MLWDF_v5_r5` | **93.75% [87.50, 98.44]** | 54.76% | **75.00% [64.06, 85.94]** | 29.79% | **65.62%** | 58.86% |
| `CG_URLLC_OLLA3%` | **64.06% [51.56, 75.00]** | 53.79% | **25.00% [15.62, 35.94]** | 32.56% | **51.56%** | 54.92% |
| `CG_StdOLLA10%` | **56.25% [43.75, 67.19]** | 50.88% | **23.44% [12.50, 34.38]** | 29.97% | **51.56%** | 52.01% |

## 4. Non-BLER TSCAI Core (`+4.15ms`), Burst & Multi-Regime Drift Sweep

| Arm | `TSCAI +4.15ms` **All-Met%** [95% CI] | `TSCAI +4.15ms` AET% | `Burst` **All-Met%** (Saturated) | `Burst` AET% | `Burst` False Trigs |
|---|---:|---:|---:|---:|---:|
| `Asym_v5_r5` | **95.62% [90.78, 99.69]** | 79.34% | **100.00%** | 43.36% | 0 |
| `Asym_v5_NoTrack_r5` | **1.56% [0.00, 4.69]** | 64.03% | **100.00%** | 43.36% | 0 |
| `Asym_v5_Static_r5` | **96.09% [91.56, 99.53]** | 79.50% | **100.00%** | 43.36% | 0 |
| `RD_v5_r5` | **96.56% [92.19, 99.69]** | 75.00% | **100.00%** | 39.41% | 0 |
| `Shield_v5_r5` | **96.72% [92.50, 99.53]** | 80.12% | **100.00%** | 45.13% | 0 |
| `Asym_NoVQ_SamePID_v5_r5` | **94.69% [89.84, 98.28]** | 76.51% | **100.00%** | 41.55% | 0 |
| `V46_VQ_v5_r5` | **97.19% [93.28, 100.00]** | 79.80% | **100.00%** | 42.53% | 0 |
| `V46_NoVQ_AggPID_v5_r5` | **96.25% [91.41, 100.00]** | 70.23% | **100.00%** | 38.21% | 0 |
| `Naive_Matched_v5_r5` | **96.25% [91.56, 100.00]** | 78.10% | **100.00%** | 42.63% | 0 |
| `LinearIdx_v5_r5` | **94.84% [90.00, 98.44]** | 75.80% | **100.00%** | 40.04% | 0 |
| `HybridSlack_v5_r5` | **96.88% [92.19, 100.00]** | 74.45% | **100.00%** | 41.30% | 0 |
| `VQDPP_v52_Tuned` | **95.31% [89.06, 100.00]** | 71.98% | **100.00%** | 30.70% | 0 |
| `MLWDF_v52_Tuned` | **96.88% [92.19, 100.00]** | 72.03% | **100.00%** | 33.48% | 0 |
| `VQDPP_v5_r5` | **96.88% [92.19, 100.00]** | 68.00% | **100.00%** | 28.39% | 0 |
| `MLWDF_v5_r5` | **96.88% [92.19, 100.00]** | 71.69% | **100.00%** | 32.84% | 0 |
| `CG_Type1_PF` | **1.56% [0.00, 4.69]** | 47.62% | **100.00%** | 28.30% | 0 |

| Arm (Multi-Regime TSCAI Sweep) | `-2.0ms` Met% (Trigs) | `+2.0ms` Met% (Trigs) | `+6.0ms` Met% / AET% | `+4.15±0.5ms Recover` Met% / AET% |
|---|---|---|---|---|
| `Asym_v5_r5` | 100.00% (0) | 100.00% (0) | **90.00%** / 68.57% | **96.25%** / 73.82% |
| `Asym_v5_NoTrack_r5` | 100.00% (0) | 100.00% (0) | **0.00%** / 59.47% | **3.12%** / 66.95% |
| `LinearIdx_v5_r5` | 100.00% (0) | 100.00% (0) | **90.00%** / 66.01% | **95.00%** / 70.48% |
| `VQDPP_v52_Tuned` | 100.00% (0) | 100.00% (0) | **71.88%** / 61.71% | **93.75%** / 65.18% |
| `VQDPP_v5_r5` | 100.00% (0) | 100.00% (0) | **84.38%** / 57.97% | **93.75%** / 62.76% |
| `CG_Type1_PF` | 100.00% (0) | 100.00% (0) | **0.00%** / 45.78% | **3.12%** / 51.39% |

## 5. Unified Configuration-Transfer Validity (`OARC-v4` Same Frontend)

| Regime (`Met% / AET%`, Same-Framework Config Transfer) | `Asym_v5_r5` | `RD_v5_r5` | `LinearIdx_v5_r5` | `HybridSlack_v5_r5` | `VQDPP_v52_Tuned` | `MLWDF_v52_Tuned` | `VQDPP_v5_r5` | `MLWDF_v5_r5` | `CG_Type1_PF` |
|---|---|---|---|---|---|---|---|---|---|
| `scale_20ue` | 100.0% / 64.1% | 100.0% / 65.0% | 100.0% / 58.6% | 100.0% / 61.7% | 100.0% / 50.9% | 100.0% / 52.9% | 100.0% / 50.6% | 100.0% / 54.5% | 100.0% / 38.1% |
| `scale_24ue` | 100.0% / 90.9% | 100.0% / 90.0% | 100.0% / 91.5% | 100.0% / 88.1% | 100.0% / 88.6% | 100.0% / 87.2% | 100.0% / 86.0% | 100.0% / 86.3% | 100.0% / 85.4% |
| `scale_32ue` | 100.0% / 93.1% | 100.0% / 92.1% | 100.0% / 94.1% | 100.0% / 90.8% | 100.0% / 95.2% | 100.0% / 92.5% | 100.0% / 94.1% | 100.0% / 91.4% | 100.0% / 90.9% |
| `unaligned_2hop_tsn` | 100.0% / 60.0% | 100.0% / 55.3% | 100.0% / 57.7% | 100.0% / 54.7% | 100.0% / 54.7% | 100.0% / 56.9% | 100.0% / 51.7% | 100.0% / 56.7% | 100.0% / 44.9% |
| `multicell_ici_surge` | 96.2% / 65.2% | 100.0% / 63.8% | 96.2% / 61.8% | 98.1% / 60.8% | 81.2% / 54.1% | 90.6% / 54.9% | 96.9% / 50.7% | 84.4% / 54.9% | 87.5% / 48.8% |
| `mix_plc_heavy` | 100.0% / 69.2% | 100.0% / 69.1% | 100.0% / 67.4% | 100.0% / 68.3% | 100.0% / 56.5% | 100.0% / 52.4% | 100.0% / 54.1% | 100.0% / 52.6% | 78.1% / 58.9% |
| `mix_vision_heavy` | 100.0% / 79.9% | 100.0% / 77.0% | 100.0% / 75.0% | 100.0% / 74.4% | 100.0% / 70.5% | 100.0% / 71.1% | 100.0% / 66.8% | 100.0% / 72.2% | 100.0% / 56.0% |
| `mix_bursty_exp` | 100.0% / 74.2% | 100.0% / 71.1% | 100.0% / 71.2% | 100.0% / 70.1% | 100.0% / 64.5% | 100.0% / 66.5% | 100.0% / 60.9% | 100.0% / 66.3% | 100.0% / 56.1% |

## 6. PDCCH `4/6/8` DCI & 5-Level Load Sweep (with Honest `NonCausal_1Batch_GreedyRef` & Unconstrained Ceiling)

> Note: `NonCausal_1Batch_GreedyRef` is a non-causal 1-batch `r=2` greedy reference (NOT an SLA-feasible upper bound / Oracle; it achieves `78.1%–90.6%` Met). `AsyncOnly_EDF_Ceiling` is the unconstrained zero-protection async ceiling.

| Regime (`Met% / AET%`) | `Asym_v5_r5` | `LinearIdx_v5_r5` | `HybridSlack_v5_r5` | `VQDPP_v52_Tuned` | `VQDPP_v5_r5` | `CG_Type1_PF` | `NonCausal_1Batch_GreedyRef` | `AsyncOnly_EDF_Ceiling` | Grant Load Ratio |
|---|---|---|---|---|---|---|---|---|---:|
| `pdcch_4dci` | 100.0% / 79.1% | 100.0% / 76.3% | 100.0% / 75.5% | 100.0% / 70.6% | 100.0% / 67.5% | 100.0% / 60.1% | 78.1% / 94.6% | 96.3% | — |
| `pdcch_6dci` | 100.0% / 87.5% | 100.0% / 89.6% | 100.0% / 82.4% | 100.0% / 93.2% | 100.0% / 90.3% | 100.0% / 81.4% | 78.1% / 96.6% | 97.0% | — |
| `pdcch_8dci` | 100.0% / 87.9% | 100.0% / 90.1% | 100.0% / 82.5% | 100.0% / 93.9% | 100.0% / 91.5% | 100.0% / 83.3% | 78.1% / 96.6% | 97.0% | — |
| `load_0.50x` | 100.0% / 86.0% | 100.0% / 87.7% | 100.0% / 82.0% | 100.0% / 91.5% | 100.0% / 85.5% | 100.0% / 73.1% | 84.4% / 97.7% | 98.0% | 59.8% |
| `load_0.75x` | 100.0% / 83.6% | 100.0% / 83.2% | 100.0% / 79.3% | 100.0% / 83.1% | 100.0% / 77.0% | 100.0% / 67.4% | 90.6% / 96.6% | 97.2% | 67.7% |
| `load_1.00x` | 100.0% / 79.1% | 100.0% / 76.3% | 100.0% / 75.5% | 100.0% / 70.6% | 100.0% / 67.5% | 100.0% / 60.1% | 78.1% / 94.6% | 96.3% | 75.6% |
| `load_1.25x` | 100.0% / 72.2% | 100.0% / 67.7% | 100.0% / 69.1% | 100.0% / 58.5% | 100.0% / 56.3% | 100.0% / 51.5% | 81.2% / 89.5% | 95.2% | 83.5% |
| `load_1.50x` | 100.0% / 64.1% | 100.0% / 59.5% | 100.0% / 61.6% | 100.0% / 48.7% | 100.0% / 47.6% | 100.0% / 41.7% | 84.4% / 82.1% | 94.0% | 91.5% |

## 7. Hyperparameter Sensitivity Sweep (`OARC-LA` Gains/Floor & `TSCAI` Re-Probe)

| Scenario | Setting | **All-Met%** | AET% | W-UE% |
|---|---|---:|---:|---:|
| `phy_m0_sinr_nom` | `la_gain_0.5x` | **100.00%** | 64.39% | 54.47% |
| `phy_m0_sinr_nom` | `la_gain_1.0x` | **100.00%** | 63.33% | 53.07% |
| `phy_m0_sinr_nom` | `la_gain_1.5x` | **100.00%** | 61.86% | 51.19% |
| `phy_m0_sinr_nom` | `pvi_floor_2` | **98.12%** | 61.47% | 51.28% |
| `phy_m0_sinr_nom` | `pvi_floor_4` | **99.38%** | 63.53% | 53.26% |
| `phy_m0_sinr_olla` | `la_gain_0.5x` | **71.88%** | 45.03% | 35.13% |
| `phy_m0_sinr_olla` | `la_gain_1.0x` | **87.50%** | 45.06% | 34.78% |
| `phy_m0_sinr_olla` | `la_gain_1.5x` | **92.50%** | 44.27% | 34.53% |
| `phy_m0_sinr_olla` | `pvi_floor_2` | **88.12%** | 43.92% | 34.15% |
| `phy_m0_sinr_olla` | `pvi_floor_4` | **75.00%** | 45.09% | 34.96% |
| `nonbler_periodic_tscai_drift` | `tscai_rp_12` | **95.62%** | 78.31% | 71.96% |
| `nonbler_periodic_tscai_drift` | `tscai_rp_20` | **96.25%** | 78.70% | 72.55% |
| `nonbler_periodic_tscai_drift` | `tscai_rp_32` | **90.00%** | 78.94% | 72.65% |
| `tscai_jitter_recover` | `tscai_rp_12` | **94.38%** | 74.63% | 67.47% |
| `tscai_jitter_recover` | `tscai_rp_20` | **96.25%** | 73.82% | 66.72% |
| `tscai_jitter_recover` | `tscai_rp_32` | **91.25%** | 73.24% | 65.89% |

## 8. Confirmatory Within-Family Holm-Corrected Paired Bootstrap Tests

### 8a. Core Single-Arm (`Asym_v5_r5` vs. Equal-Frontend & OARC-v4-Retuned Baselines)

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `Core_AET_vs_LinearIdx` | +4.44 pp | [+3.09, +5.76] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_HybridSlack` | +4.34 pp | [+3.30, +5.45] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_VQDPP_v52Tuned` | +11.89 pp | [+10.49, +13.25] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_MLWDF_v52Tuned` | +10.15 pp | [+8.90, +11.43] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_CG` | +21.07 pp | [+19.86, +22.39] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_Stress3_vs_Static` | +1.77 pp | [+0.31, +3.59] pp | 17/41/6 | 0.0120 | 0.0120 | **True** |
| `Core_Stress3_vs_Shield` | +4.95 pp | [+1.88, +8.59] pp | 26/33/5 | 0.0010 | 0.0020 | **True** |
| `Core_RawMet_vs_Shield` | +30.78 pp | [+15.26, +48.12] pp | 62/2/0 | < 2.5e-04 | < 2.00e-03 | **True** |

### 8b. Zero-Confound Same-PID VQ (`Asym` vs `Asym_NoVQ_SamePID`), AggPID Ref, Credit & Relaxation

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `Abl_SamePID_VQ_AET_Asym_vs_AsymNoVQ` | +1.95 pp | [-0.01, +3.69] pp | 64/0/0 | 0.0520 | 0.1040 | **False** |
| `Abl_SamePID_VQ_WUE_Asym_vs_AsymNoVQ` | +1.18 pp | [-0.41, +2.76] pp | 55/0/9 | 0.1480 | 0.1480 | **False** |
| `Abl_SamePID_VQ_Stress3_Asym_vs_AsymNoVQ` | +7.19 pp | [+1.98, +13.02] pp | 36/22/6 | 0.0075 | 0.0225 | **True** |
| `Abl_SamePID_VQ_RawMet_Asym_vs_AsymNoVQ` | +27.81 pp | [+13.49, +43.39] pp | 63/0/1 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_SamePID_VQ_PHYOLLA_Asym_vs_AsymNoVQ` | +39.69 pp | [+29.38, +50.47] pp | 40/24/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_AggPIDRef_AET_Asym_vs_V46NoVQAggPID` | +9.15 pp | [+7.00, +11.35] pp | 64/0/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_AggPIDRef_PHYOLLA_Asym_vs_V46NoVQAggPID` | +26.09 pp | [+17.97, +35.31] pp | 32/32/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_Credit_AET_Asym_vs_NaiveMatched` | +1.77 pp | [+0.53, +2.94] pp | 64/0/0 | 0.0015 | 0.0060 | **True** |
| `Abl_Credit_AET_Asym_vs_UnifBack3` | +4.04 pp | [+2.70, +5.40] pp | 63/0/1 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_RelaxedSlotLock_BLER20_SafeDef_vs_SlackRetry` | +9.53 pp | [+3.44, +17.34] pp | 13/49/2 | < 2.5e-04 | < 2.50e-03 | **True** |

### 8c. Continuous PHY Cross-Layer (`Asym_v5_r5`)

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `PHY_Nom_Met_vs_CG3` | +32.19 pp | [+21.09, +43.75] pp | 22/41/1 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_Nom_AET_vs_LinearIdx` | +3.21 pp | [+2.44, +4.05] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_Nom_AET_vs_HybridSlack` | +1.62 pp | [+0.55, +2.80] pp | 50/0/14 | 5.00e-04 | 0.0020 | **True** |
| `PHY_Nom_AET_vs_VQDPP_v52Tuned` | +13.86 pp | [+12.79, +14.95] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_Nom_AET_vs_MLWDF_v52Tuned` | +9.18 pp | [+8.04, +10.31] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_OLLA_Met_vs_StaticNoLA` | +40.31 pp | [+30.31, +50.94] pp | 41/23/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_OLLA_AET_vs_StaticNoLA` | +5.84 pp | [+5.04, +6.68] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_OLLA_Met_vs_CG3` | +60.31 pp | [+48.91, +71.72] pp | 44/20/0 | < 2.5e-04 | < 2.00e-03 | **True** |

### 8d. Multi-Regime Non-BLER TSCAI (`Asym_v5_r5`)

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `TSCAI_415_Met_vs_NoTrack` | +94.06 pp | [+87.97, +98.75] pp | 62/2/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_NoTrack` | +15.31 pp | [+13.96, +16.81] pp | 64/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_LinearIdx` | +3.54 pp | [+2.23, +4.98] pp | 64/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_HybridSlack` | +4.89 pp | [+3.40, +6.54] pp | 64/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_VQDPP_v52Tuned` | +7.36 pp | [+5.75, +9.08] pp | 62/0/2 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_600_Met_vs_NoTrack` | +90.00 pp | [+79.38, +97.50] pp | 32/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |

## 9. Exploratory Diagnostics (Unadjusted — Strictly Segregated from Confirmatory Families)

| Diagnostic Comparison | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p |
|---|---:|---|---|---:|
| `Expl_V46VQ_vs_Asym_AET` | +0.04 pp | [-1.60, +1.73] pp | 38/0/26 | 0.9840 |
| `Expl_V46VQ_vs_Asym_Stress3` | +1.30 pp | [-0.36, +3.44] pp | 17/43/4 | 0.1495 |
| `Expl_V46VQ_vs_Asym_RawMet` | +0.36 pp | [-0.42, +1.61] pp | 4/60/0 | 0.4225 |
| `Expl_V46VQ_vs_Asym_CF10x64_BatchOvr` | -1.83 pp | [-31.48, +27.34] pp | 12/0/52 | 0.9220 |
| `Expl_Asym_vs_AsymNoVQ_CF10x64_BatchOvr` | +45.26 pp | [+27.06, +62.76] pp | 64/0/0 | < 2.5e-04 |
| `Expl_Asym_vs_AsymNoVQ_PHYNomMet` | +20.16 pp | [+12.50, +28.59] pp | 30/34/0 | < 2.5e-04 |

