# v5.3 Hardened Unified Cross-Layer Study (`OARC-v4`, CERT N=64, 10 Seeds)

- **Prior Frozen Locks Verified**: `96/96` + `v5.2` Archive `17/17` (`113/113`) | **`CERT` Access**: `True` | **Reused `v5.2` DEV Cache**: `False` | **Runtime**: `19124.23s`
- **VQ Ablation Hygiene (`P0-2` Closed Cleanly)**:
  - **Primary Zero-Confound Same-Trainer Same-PID VQ Ablation**: `Asym_v5_r5` vs `Asym_NoVQ_SamePID_v5_r5` (identical `AsymCredit` collector, identical `V46_EC_CPPO_VQ_CFG` PID `lam_max=2.2`, identical non-buffered targets, identical 10 seeds & 960 eps; differs ONLY in `use_vq=False`, `_buf_q==0` everywhere).
  - **Secondary Aggressive-PID NoVQ Anchor**: `V46_NoVQ_AggPID_v5_r5` (`lam_max=18.0`, buffered targets) is explicitly labeled `AggPID` — NOT a matched-PID single-switch ablation (`v5.2` erratum corrected).
  - **Archival `V46_VQ_v5_r5`**: retained as continuity reference only; NOT promoted to primary arm because its `ExactCreditCMDPCollector` carries a documented cross-cycle `_prot_skip_hist` staleness bug (`21.7%`/`28.7%` stale skips; fixing it in `CPG-v2` degraded `AET` and reverted override to `61.81%`).
- **4-Unit Statistical Convention (`P1-5`)**: Separates (1) Episode-clustered rollout mean `All-Met%` (`0 slips; boot deg.` when zero slips occur), (2) Strict base-episode all-pass `k/N` + exact 95% Clopper-Pearson lower bound (`CP95>=95.4%` at `64/64` — NOT a 99.5% population guarantee), (3) Rollout slips `s/M` (`[det]` for 1-seed rules), and (4) Message-level timely rates (`CPT%`, `PVI%`, `AET%`, `W-UE%`).
- **Gate Migration Disclosure (`v5 -> v5.3`)**: Cross-arm Frankenstein gating remains abolished; nominal batch override `<= 15%` and `3-Stress vs Linear/Hybrid` remain explicitly downgraded to reported Pareto/parity diagnostics (`Asym_v5_r5` + `RD_v5_r5` Pareto trade-off).
- **`Gate_V53_SingleArm_Core` (Strictly `Asym_v5_r5`)**: **`False`**
- **`Gate_V53_Component_Ablations` (`Same-PID VQ` / `AggPID Ref` / `Credit` / `Relaxation`)**: **`True`** (`samepid_sig=['Abl_SamePID_VQ_Stress3_Asym_vs_AsymNoVQ', 'Abl_SamePID_VQ_RawMet_Asym_vs_AsymNoVQ', 'Abl_SamePID_VQ_PHYOLLA_Asym_vs_AsymNoVQ']`)
- **`Gate_V53_PHY_CrossLayer` (Strictly `Asym_v5_r5`)**: **`True`**
- **`Gate_V53_TSCAI_MultiRegime` (Strictly `Asym_v5_r5`)**: **`False`**
- **ALL 4 COHERENT SINGLE-ARM GATES PASS**: **`False`**

## 1. Unified Same-Frontend Main Results, Same-PID VQ Ablation & Per-Regime / Worst-Stress

| Arm (`OARC-v4` Unified) | In-Dist **Rollout-Mean All-Met%** [95% CI] | Base-Ep All-Pass (CP95-LB) | Slips / Rollouts | In-Dist **AET%** [95% CI] | In-Dist W-UE% | BLER20% | OLLA% | Recov28% | **Worst-Stress%** [95% CI] (Regime) | 3-Stress% | Tighten% |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Asym_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 72.72% [71.33, 74.24] | 64.16% | 82.34% | 94.53% | 95.78% | **82.34% [72.81, 91.41]** (BLER20) | 90.89% | 91.72% |
| `Asym_v5_SlackRetry` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 75.45% [74.39, 76.50] | 67.32% | 77.50% | 93.12% | 95.78% | **77.50% [67.19, 87.19]** (BLER20) | 88.80% | 81.56% |
| `Asym_v5_NoSlotLock` | **99.43% [98.12, 100.00]** | 62/64 (CP95>=90.5%) | 11/1920 | 76.68% [75.37, 77.99] | 68.58% | 65.62% | 91.25% | 95.78% | **65.62% [52.97, 77.97]** (BLER20) | 84.22% | 73.44% |
| `Asym_v5_r3` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 77.12% [75.56, 78.79] | 68.97% | 62.50% | 94.84% | 94.84% | **62.50% [51.09, 73.91]** (BLER20) | 84.06% | 93.44% |
| `Asym_v5_Static_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 72.73% [71.35, 74.26] | 64.16% | 79.06% | 92.66% | 94.38% | **79.06% [69.06, 88.28]** (BLER20) | 88.70% | 91.72% |
| `RD_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 70.54% [69.58, 71.57] | 59.80% | 82.66% | 98.91% | 97.19% | **82.66% [73.28, 91.88]** (BLER20) | 92.92% | 92.97% |
| `Shield_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 74.84% [73.59, 76.05] | 68.11% | 81.72% | 91.41% | 76.72% | **76.72% [65.78, 86.72]** (Recov28) | 83.28% | 92.03% |
| `Asym_NoVQ_SamePID_v5_r5` | **99.95% [99.69, 100.00]** | 63/64 (CP95>=92.8%) | 1/1920 | 70.81% [69.53, 72.26] | 62.84% | 75.31% | 79.22% | 98.91% | **75.31% [65.00, 85.00]** (BLER20) | 84.48% | 93.75% |
| `V46_VQ_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 72.75% [71.28, 74.24] | 64.28% | 82.19% | 95.16% | 96.25% | **82.19% [72.66, 91.09]** (BLER20) | 91.20% | 92.50% |
| `V46_NoVQ_AggPID_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 63.53% [61.76, 65.38] | 55.68% | 79.84% | 98.91% | 99.53% | **79.84% [69.69, 89.22]** (BLER20) | 92.76% | 93.75% |
| `Naive_Matched_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 70.98% [69.91, 72.15] | 62.05% | 82.34% | 95.16% | 94.22% | **82.34% [72.81, 91.41]** (BLER20) | 90.57% | 90.94% |
| `UnifBack3_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 69.10% [67.85, 70.33] | 58.34% | 82.34% | 99.22% | 98.12% | **82.34% [72.81, 91.41]** (BLER20) | 93.23% | 93.28% |
| `LinearIdx_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 68.19% [66.98, 69.41] | 60.51% | 81.09% | 89.69% | 95.94% | **81.09% [71.41, 90.00]** (BLER20) | 88.91% | 91.88% |
| `HybridSlack_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/1920 | 68.65% [67.56, 69.75] | 59.99% | 78.75% | 96.41% | 82.97% | **78.75% [68.44, 88.28]** (BLER20) | 86.04% | 93.75% |
| `VQDPP_v52_Tuned` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 60.57% [59.21, 61.98] | 48.88% | 78.12% | 70.31% | 93.75% | **70.31% [59.38, 81.25]** (OLLA) | 80.73% | 92.19% |
| `MLWDF_v52_Tuned` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 61.97% [60.61, 63.34] | 43.20% | 76.56% | 75.00% | 100.00% | **75.00% [64.06, 84.38]** (OLLA) | 83.85% | 93.75% |
| `VQDPP_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 58.05% [56.82, 59.32] | 46.23% | 82.81% | 93.75% | 100.00% | **82.81% [73.44, 92.19]** (BLER20) | 92.19% | 92.19% |
| `MLWDF_v5_r5` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 62.59% [61.42, 63.81] | 43.76% | 73.44% | 78.12% | 100.00% | **73.44% [62.50, 84.38]** (BLER20) | 83.85% | 93.75% |
| `CG_Type1_PF` | **100.00% (0 slips; boot deg.)** | 64/64 (CP95>=95.4%) | 0/192 [det] | 51.57% [50.51, 52.70] | 40.71% | 60.94% | 67.19% | 92.19% | **60.94% [48.44, 71.88]** (BLER20) | 73.44% | 92.19% |

## 2. Raw No-BBF Autonomy & Full `10 Seeds x 64 Eps` Counterfactual Override Audit

| Arm (`No-BBF` Raw) | Raw **Rollout-Mean All-Met%** [95% CI] | Base-Ep All-Pass (CP95-LB) | Raw Slips / Rollouts | Raw CPT% / PVI% | Raw AET% [95% CI] |
|---|---:|---|---:|---|---:|
| `Asym_v5_Raw` | **99.22% [97.34, 100.00]** | 62/64 (CP95>=90.5%) | 15/1920 | 99.31% / 95.77% | 77.49% [75.92, 79.12] |
| `Shield_v5_Raw` | **68.65% [49.79, 85.21]** | 3/64 (CP95>=1.3%) | 602/1920 | 98.43% / 95.53% | 77.26% [75.86, 78.73] |
| `RD_v5_Raw` | **99.84% [99.38, 100.00]** | 63/64 (CP95>=92.8%) | 3/1920 | 99.63% / 97.61% | 71.73% [70.64, 72.83] |
| `Asym_NoVQ_SamePID_v5_Raw` | **68.07% [51.41, 83.75]** | 1/64 (CP95>=0.1%) | 613/1920 | 99.86% / 95.10% | 73.96% [72.34, 75.61] |
| `V46_VQ_v5_Raw` | **99.38% [97.81, 100.00]** | 62/64 (CP95>=90.5%) | 12/1920 | 99.41% / 96.18% | 77.70% [75.98, 79.20] |
| `V46_NoVQ_AggPID_v5_Raw` | **99.95% [99.69, 100.00]** | 63/64 (CP95>=92.8%) | 1/1920 | 99.89% / 98.98% | 63.59% [61.80, 65.53] |
| `Naive_Matched_v5_Raw` | **99.01% [97.03, 100.00]** | 61/64 (CP95>=88.3%) | 19/1920 | 99.24% / 95.89% | 76.99% [75.79, 78.25] |
| `UnifBack3_v5_Raw` | **99.84% [99.22, 100.00]** | 63/64 (CP95>=92.8%) | 3/1920 | 99.72% / 98.05% | 69.63% [68.18, 71.09] |
| `LinearIdx_v5_Raw` | **99.32% [97.50, 100.00]** | 63/64 (CP95>=92.8%) | 13/1920 | 99.00% / 94.11% | 71.85% [70.70, 73.03] |

| Arm (`10 Seeds x 64 Eps` CF Audit) | **Batch** Ovr% [95% CI] | Seed Min / Med / Max (Std) | **Batch** UE-Set% | **Batch** Slot-Only% | **Grant** Unchanged% | **Grant** Same-UE% | Nom TSCAI False Trigs |
|---|---:|---|---:|---:|---:|---:|---:|
| `Asym_v5_r5` | **57.07% [40.92, 73.16]** | 14.4% / 62.8% / 95.6% (27.9) | 15.50% | 41.58% | **69.99%** | **95.88%** | 0.00 |
| `Asym_v5_SlackRetry` | **31.63% [24.84, 38.95]** | 14.4% / 29.0% / 48.4% (11.5) | 10.08% | 21.56% | **82.96%** | **97.30%** | 0.00 |
| `Asym_v5_NoSlotLock` | **16.54% [9.82, 24.34]** | 2.7% / 11.6% / 38.7% (12.6) | 6.94% | 9.60% | **90.86%** | **98.08%** | 0.00 |
| `Asym_v5_r3` | **4.52% [1.50, 8.57]** | 0.2% / 2.2% / 17.3% (5.9) | 1.12% | 3.40% | **97.62%** | **99.72%** | 0.00 |
| `RD_v5_r5` | **14.07% [7.54, 23.13]** | 2.5% / 10.2% / 50.5% (13.8) | 5.41% | 8.67% | **93.04%** | **98.49%** | 0.00 |
| `Shield_v5_r5` | **68.78% [53.42, 82.42]** | 22.7% / 76.7% / 97.5% (24.5) | 24.74% | 44.04% | **67.00%** | **92.66%** | 0.00 |
| `Asym_NoVQ_SamePID_v5_r5` | **11.09% [5.57, 16.75]** | 0.7% / 10.4% / 24.1% (9.1) | 6.45% | 4.64% | **94.84%** | **98.37%** | 0.00 |
| `V46_VQ_v5_r5` | **54.73% [34.24, 75.00]** | 4.6% / 60.8% / 94.5% (34.8) | 14.90% | 39.84% | **71.55%** | **96.50%** | 0.00 |
| `V46_NoVQ_AggPID_v5_r5` | **0.33% [0.12, 0.65]** | 0.0% / 0.2% / 1.7% (0.5) | 0.16% | 0.17% | **99.82%** | **99.96%** | 0.00 |
| `Naive_Matched_v5_r5` | **73.32% [56.02, 87.11]** | 14.7% / 86.6% / 93.9% (26.8) | 20.37% | 52.95% | **61.76%** | **94.49%** | 0.00 |
| `UnifBack3_v5_r5` | **6.57% [4.45, 9.24]** | 3.3% / 4.7% / 15.2% (3.9) | 2.94% | 3.63% | **96.52%** | **99.17%** | 0.00 |

## 3. Continuous SINR-Margin BLER + Chase + Closed-Loop OLLA (Shared Frontend vs. Actor Attribution)

| Arm | `m0 SINR-Nom` **All-Met%** [95% CI] | `m0 SINR-Nom` AET% | `m0 SINR-OLLA` **All-Met%** [95% CI] | `m0 SINR-OLLA` AET% | `m5 SINR-Nom` **All-Met%** | `m5 SINR-Nom` AET% |
|---|---:|---:|---:|---:|---:|---:|
| `Asym_v5_r5` | **96.88% [92.97, 99.69]** | 61.31% | **87.81% [80.16, 94.38]** | 42.92% | **80.00%** | 68.39% |
| `Asym_v5_NoLA_r5` | **87.81% [80.62, 94.06]** | 63.62% | **48.59% [36.88, 60.31]** | 36.98% | **78.75%** | 67.51% |
| `Asym_v5_Static_NoLA_r5` | **86.88% [79.53, 93.28]** | 63.60% | **43.12% [32.03, 54.53]** | 37.14% | **79.06%** | 67.93% |
| `RD_v5_r5` | **96.88% [92.50, 99.84]** | 59.65% | **87.34% [79.38, 94.06]** | 40.98% | **79.84%** | 65.20% |
| `Shield_v5_r5` | **94.84% [89.38, 98.91]** | 62.72% | **85.31% [77.34, 92.34]** | 44.81% | **74.84%** | 69.57% |
| `Asym_NoVQ_SamePID_v5_r5` | **72.97% [62.81, 82.34]** | 62.33% | **45.31% [33.75, 57.03]** | 40.77% | **66.72%** | 66.53% |
| `V46_VQ_v5_r5` | **95.78% [91.09, 99.38]** | 60.80% | **87.19% [79.53, 94.06]** | 41.72% | **80.47%** | 68.35% |
| `V46_NoVQ_AggPID_v5_r5` | **87.03% [78.75, 93.75]** | 56.67% | **56.56% [45.47, 67.34]** | 38.02% | **82.81%** | 60.35% |
| `Naive_Matched_v5_r5` | **96.25% [91.72, 99.53]** | 60.81% | **87.66% [79.84, 94.53]** | 42.11% | **81.25%** | 67.28% |
| `LinearIdx_v5_r5` | **94.06% [88.28, 98.44]** | 57.97% | **82.34% [73.75, 90.16]** | 40.15% | **75.47%** | 63.55% |
| `HybridSlack_v5_r5` | **96.56% [92.03, 99.69]** | 59.86% | **84.22% [75.78, 91.72]** | 39.77% | **78.28%** | 63.23% |
| `VQDPP_v52_Tuned` | **93.75% [87.50, 98.44]** | 48.03% | **73.44% [62.50, 84.38]** | 27.63% | **71.88%** | 56.40% |
| `MLWDF_v52_Tuned` | **89.06% [81.25, 95.31]** | 52.72% | **73.44% [62.50, 84.38]** | 28.25% | **67.19%** | 57.25% |
| `VQDPP_v5_r5` | **96.88% [92.19, 100.00]** | 48.33% | **82.81% [73.44, 92.19]** | 23.99% | **76.56%** | 52.40% |
| `MLWDF_v5_r5` | **89.06% [81.25, 96.88]** | 53.48% | **73.44% [62.50, 84.38]** | 28.33% | **68.75%** | 58.19% |
| `CG_URLLC_OLLA3%` | **56.25% [43.75, 68.75]** | 52.65% | **20.31% [10.94, 31.25]** | 31.13% | **50.00%** | 54.40% |
| `CG_StdOLLA10%` | **51.56% [39.06, 62.50]** | 49.73% | **15.62% [7.81, 25.00]** | 28.88% | **48.44%** | 50.96% |

## 4. Non-BLER TSCAI Core (`+4.15ms`), Burst & Multi-Regime Drift Sweep

| Arm | `TSCAI +4.15ms` **All-Met%** [95% CI] | `TSCAI +4.15ms` AET% | `Burst` **All-Met%** (Saturated) | `Burst` AET% | `Burst` False Trigs |
|---|---:|---:|---:|---:|---:|
| `Asym_v5_r5` | **99.06% [97.03, 100.00]** | 78.74% | **100.00%** | 42.86% | 0 |
| `Asym_v5_NoTrack_r5` | **0.00% [0.00, 0.00]** | 63.64% | **100.00%** | 42.86% | 0 |
| `Asym_v5_Static_r5` | **99.38% [97.81, 100.00]** | 78.82% | **100.00%** | 42.87% | 0 |
| `RD_v5_r5` | **98.28% [95.31, 100.00]** | 74.56% | **100.00%** | 39.06% | 0 |
| `Shield_v5_r5` | **97.50% [93.75, 100.00]** | 79.33% | **100.00%** | 44.61% | 0 |
| `Asym_NoVQ_SamePID_v5_r5` | **99.06% [97.34, 100.00]** | 75.88% | **100.00%** | 40.95% | 0 |
| `V46_VQ_v5_r5` | **98.12% [95.16, 100.00]** | 79.05% | **100.00%** | 41.89% | 0 |
| `V46_NoVQ_AggPID_v5_r5` | **100.00% (0 slips; boot deg.)** | 69.33% | **100.00%** | 37.68% | 0 |
| `Naive_Matched_v5_r5` | **99.06% [97.19, 100.00]** | 77.61% | **100.00%** | 41.93% | 0 |
| `LinearIdx_v5_r5` | **99.38% [98.12, 100.00]** | 74.88% | **100.00%** | 39.49% | 0 |
| `HybridSlack_v5_r5` | **96.72% [91.88, 100.00]** | 73.80% | **100.00%** | 40.69% | 0 |
| `VQDPP_v52_Tuned` | **95.31% [89.06, 100.00]** | 70.63% | **100.00%** | 29.66% | 0 |
| `MLWDF_v52_Tuned` | **95.31% [89.06, 100.00]** | 70.75% | **100.00%** | 33.13% | 0 |
| `VQDPP_v5_r5` | **96.88% [92.19, 100.00]** | 67.16% | **100.00%** | 28.02% | 0 |
| `MLWDF_v5_r5` | **96.88% [92.19, 100.00]** | 70.78% | **100.00%** | 32.97% | 0 |
| `CG_Type1_PF` | **0.00% [0.00, 0.00]** | 46.75% | **100.00%** | 27.85% | 0 |

| Arm (Multi-Regime TSCAI Sweep) | `-2.0ms` Met% (Trigs) | `+2.0ms` Met% (Trigs) | `+6.0ms` Met% / AET% | `+4.15±0.5ms Recover` Met% / AET% |
|---|---|---|---|---|
| `Asym_v5_r5` | 100.00% (0) | 100.00% (0) | **89.38%** / 67.42% | **93.75%** / 72.80% |
| `Asym_v5_NoTrack_r5` | 100.00% (0) | 100.00% (0) | **0.00%** / 57.89% | **6.25%** / 65.68% |
| `LinearIdx_v5_r5` | 100.00% (0) | 100.00% (0) | **85.62%** / 64.49% | **94.38%** / 69.08% |
| `VQDPP_v52_Tuned` | 100.00% (0) | 100.00% (0) | **71.88%** / 59.08% | **96.88%** / 62.77% |
| `VQDPP_v5_r5` | 100.00% (0) | 100.00% (0) | **81.25%** / 55.87% | **96.88%** / 59.78% |
| `CG_Type1_PF` | 100.00% (0) | 100.00% (0) | **0.00%** / 44.41% | **6.25%** / 49.79% |

## 5. Unified Configuration-Transfer Validity (`OARC-v4` Same Frontend)

| Regime (`Met% / AET%`, Same-Framework Config Transfer) | `Asym_v5_r5` | `RD_v5_r5` | `LinearIdx_v5_r5` | `HybridSlack_v5_r5` | `VQDPP_v52_Tuned` | `MLWDF_v52_Tuned` | `VQDPP_v5_r5` | `MLWDF_v5_r5` | `CG_Type1_PF` |
|---|---|---|---|---|---|---|---|---|---|
| `scale_20ue` | 100.0% / 62.7% | 100.0% / 63.8% | 100.0% / 57.0% | 100.0% / 60.2% | 100.0% / 48.8% | 100.0% / 51.2% | 100.0% / 48.5% | 100.0% / 52.5% | 100.0% / 36.7% |
| `scale_24ue` | 100.0% / 90.9% | 100.0% / 90.0% | 100.0% / 91.3% | 100.0% / 87.8% | 100.0% / 87.0% | 100.0% / 85.9% | 100.0% / 85.3% | 100.0% / 85.7% | 100.0% / 84.6% |
| `scale_32ue` | 100.0% / 93.3% | 100.0% / 92.3% | 100.0% / 94.1% | 100.0% / 90.9% | 100.0% / 95.4% | 100.0% / 92.3% | 100.0% / 93.6% | 100.0% / 91.4% | 100.0% / 91.2% |
| `unaligned_2hop_tsn` | 100.0% / 59.0% | 100.0% / 54.6% | 100.0% / 56.1% | 100.0% / 53.7% | 100.0% / 52.3% | 100.0% / 54.3% | 100.0% / 49.9% | 100.0% / 54.3% | 100.0% / 43.6% |
| `multicell_ici_surge` | 97.5% / 63.3% | 100.0% / 62.4% | 94.4% / 59.7% | 98.1% / 58.5% | 81.2% / 51.6% | 71.9% / 52.7% | 96.9% / 49.6% | 93.8% / 53.2% | 78.1% / 46.5% |
| `mix_plc_heavy` | 100.0% / 68.4% | 100.0% / 68.5% | 100.0% / 66.3% | 100.0% / 67.2% | 100.0% / 55.7% | 100.0% / 53.5% | 100.0% / 52.6% | 100.0% / 53.2% | 87.5% / 57.2% |
| `mix_vision_heavy` | 100.0% / 78.3% | 100.0% / 75.4% | 100.0% / 73.3% | 100.0% / 73.2% | 100.0% / 68.0% | 100.0% / 69.9% | 100.0% / 65.0% | 100.0% / 70.8% | 100.0% / 54.2% |
| `mix_bursty_exp` | 100.0% / 73.5% | 100.0% / 70.4% | 100.0% / 69.4% | 100.0% / 68.9% | 100.0% / 62.7% | 100.0% / 65.0% | 100.0% / 60.0% | 100.0% / 64.9% | 100.0% / 54.7% |

## 6. PDCCH `4/6/8` DCI & 5-Level Load Sweep (with Honest `NonCausal_1Batch_GreedyRef` & Unconstrained Ceiling)

> Note: `NonCausal_1Batch_GreedyRef` is a non-causal 1-batch `r=2` greedy reference (NOT an SLA-feasible upper bound / Oracle; it achieves `78.1%–90.6%` Met). `AsyncOnly_EDF_Ceiling` is the unconstrained zero-protection async ceiling.

| Regime (`Met% / AET%`) | `Asym_v5_r5` | `LinearIdx_v5_r5` | `HybridSlack_v5_r5` | `VQDPP_v52_Tuned` | `VQDPP_v5_r5` | `CG_Type1_PF` | `NonCausal_1Batch_GreedyRef` | `AsyncOnly_EDF_Ceiling` | Grant Load Ratio |
|---|---|---|---|---|---|---|---|---|---:|
| `pdcch_4dci` | 100.0% / 77.8% | 100.0% / 74.5% | 100.0% / 74.0% | 100.0% / 67.5% | 100.0% / 64.3% | 100.0% / 58.6% | 84.4% / 93.2% | 96.2% | — |
| `pdcch_6dci` | 100.0% / 86.9% | 100.0% / 88.7% | 100.0% / 81.5% | 100.0% / 92.3% | 100.0% / 89.1% | 100.0% / 80.2% | 81.2% / 96.3% | 97.0% | — |
| `pdcch_8dci` | 100.0% / 87.2% | 100.0% / 89.3% | 100.0% / 81.6% | 100.0% / 93.6% | 100.0% / 90.6% | 100.0% / 82.5% | 81.2% / 96.4% | 97.0% | — |
| `load_0.50x` | 100.0% / 85.7% | 100.0% / 87.1% | 100.0% / 81.6% | 100.0% / 90.8% | 100.0% / 85.0% | 100.0% / 71.9% | 87.5% / 97.6% | 98.0% | 60.2% |
| `load_0.75x` | 100.0% / 83.3% | 100.0% / 82.5% | 100.0% / 79.0% | 100.0% / 82.2% | 100.0% / 74.8% | 100.0% / 66.1% | 81.2% / 96.1% | 97.3% | 68.0% |
| `load_1.00x` | 100.0% / 77.8% | 100.0% / 74.5% | 100.0% / 74.0% | 100.0% / 67.5% | 100.0% / 64.3% | 100.0% / 58.6% | 84.4% / 93.2% | 96.2% | 76.0% |
| `load_1.25x` | 100.0% / 70.5% | 100.0% / 65.8% | 100.0% / 67.4% | 100.0% / 56.1% | 100.0% / 55.0% | 100.0% / 49.2% | 84.4% / 88.3% | 94.5% | 83.9% |
| `load_1.50x` | 100.0% / 62.3% | 100.0% / 57.7% | 100.0% / 60.0% | 100.0% / 47.8% | 100.0% / 46.0% | 100.0% / 39.7% | 75.0% / 80.5% | 93.8% | 91.8% |

## 7. Hyperparameter Sensitivity Sweep (`OARC-LA` Gains/Floor & `TSCAI` Re-Probe)

| Scenario | Setting | **All-Met%** | AET% | W-UE% |
|---|---|---:|---:|---:|
| `phy_m0_sinr_nom` | `la_gain_0.5x` | **90.62%** | 61.62% | 51.21% |
| `phy_m0_sinr_nom` | `la_gain_1.0x` | **95.00%** | 60.58% | 50.54% |
| `phy_m0_sinr_nom` | `la_gain_1.5x` | **93.75%** | 59.13% | 48.57% |
| `phy_m0_sinr_nom` | `pvi_floor_2` | **89.38%** | 58.09% | 48.17% |
| `phy_m0_sinr_nom` | `pvi_floor_4` | **93.75%** | 60.90% | 50.93% |
| `phy_m0_sinr_olla` | `la_gain_0.5x` | **78.12%** | 42.37% | 32.29% |
| `phy_m0_sinr_olla` | `la_gain_1.0x` | **81.25%** | 42.54% | 32.72% |
| `phy_m0_sinr_olla` | `la_gain_1.5x` | **81.88%** | 41.66% | 32.01% |
| `phy_m0_sinr_olla` | `pvi_floor_2` | **80.62%** | 40.79% | 30.88% |
| `phy_m0_sinr_olla` | `pvi_floor_4` | **75.00%** | 42.41% | 32.14% |
| `nonbler_periodic_tscai_drift` | `tscai_rp_12` | **96.88%** | 77.16% | 70.47% |
| `nonbler_periodic_tscai_drift` | `tscai_rp_20` | **100.00%** | 77.65% | 70.91% |
| `nonbler_periodic_tscai_drift` | `tscai_rp_32` | **81.88%** | 77.57% | 70.95% |
| `tscai_jitter_recover` | `tscai_rp_12` | **98.12%** | 73.22% | 65.92% |
| `tscai_jitter_recover` | `tscai_rp_20` | **93.75%** | 72.80% | 65.32% |
| `tscai_jitter_recover` | `tscai_rp_32` | **88.75%** | 72.34% | 64.69% |

## 8. Confirmatory Within-Family Holm-Corrected Paired Bootstrap Tests

### 8a. Core Single-Arm (`Asym_v5_r5` vs. Equal-Frontend & OARC-v4-Retuned Baselines)

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `Core_AET_vs_LinearIdx` | +4.53 pp | [+3.13, +5.86] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_HybridSlack` | +4.07 pp | [+3.06, +5.18] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_VQDPP_v52Tuned` | +12.15 pp | [+10.84, +13.39] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_MLWDF_v52Tuned` | +10.75 pp | [+9.51, +12.06] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_AET_vs_CG` | +21.16 pp | [+19.98, +22.38] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_Stress3_vs_Static` | +2.19 pp | [+0.57, +4.17] pp | 20/41/3 | 0.0055 | 0.0055 | **True** |
| `Core_Stress3_vs_Shield` | +7.60 pp | [+4.06, +11.56] pp | 32/29/3 | < 2.5e-04 | < 2.00e-03 | **True** |
| `Core_RawMet_vs_Shield` | +30.57 pp | [+14.27, +48.70] pp | 61/3/0 | < 2.5e-04 | < 2.00e-03 | **True** |

### 8b. Zero-Confound Same-PID VQ (`Asym` vs `Asym_NoVQ_SamePID`), AggPID Ref, Credit & Relaxation

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `Abl_SamePID_VQ_AET_Asym_vs_AsymNoVQ` | +1.91 pp | [+0.04, +3.55] pp | 63/0/1 | 0.0485 | 0.0970 | **False** |
| `Abl_SamePID_VQ_WUE_Asym_vs_AsymNoVQ` | +1.32 pp | [-0.23, +2.82] pp | 53/0/11 | 0.0885 | 0.0970 | **False** |
| `Abl_SamePID_VQ_Stress3_Asym_vs_AsymNoVQ` | +6.41 pp | [+2.76, +10.42] pp | 36/25/3 | 5.00e-04 | 0.0025 | **True** |
| `Abl_SamePID_VQ_RawMet_Asym_vs_AsymNoVQ` | +31.15 pp | [+15.57, +47.76] pp | 63/1/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_SamePID_VQ_PHYOLLA_Asym_vs_AsymNoVQ` | +42.50 pp | [+31.72, +53.75] pp | 43/21/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_AggPIDRef_AET_Asym_vs_V46NoVQAggPID` | +9.19 pp | [+7.00, +11.37] pp | 64/0/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_AggPIDRef_PHYOLLA_Asym_vs_V46NoVQAggPID` | +31.25 pp | [+21.25, +41.56] pp | 38/26/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_Credit_AET_Asym_vs_NaiveMatched` | +1.74 pp | [+0.47, +2.88] pp | 64/0/0 | 0.0040 | 0.0120 | **True** |
| `Abl_Credit_AET_Asym_vs_UnifBack3` | +3.63 pp | [+2.33, +4.95] pp | 64/0/0 | < 2.5e-04 | < 2.50e-03 | **True** |
| `Abl_RelaxedSlotLock_BLER20_SafeDef_vs_SlackRetry` | +4.84 pp | [+1.25, +10.00] pp | 9/54/1 | 0.0010 | 0.0040 | **True** |

### 8c. Continuous PHY Cross-Layer (`Asym_v5_r5`)

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `PHY_Nom_Met_vs_CG3` | +40.62 pp | [+28.75, +52.66] pp | 28/36/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_Nom_AET_vs_LinearIdx` | +3.34 pp | [+2.49, +4.34] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_Nom_AET_vs_HybridSlack` | +1.46 pp | [+0.47, +2.51] pp | 47/0/17 | 0.0025 | 0.0025 | **True** |
| `PHY_Nom_AET_vs_VQDPP_v52Tuned` | +13.29 pp | [+12.30, +14.27] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_Nom_AET_vs_MLWDF_v52Tuned` | +8.60 pp | [+7.58, +9.64] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_OLLA_Met_vs_StaticNoLA` | +44.69 pp | [+33.59, +55.62] pp | 46/18/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_OLLA_AET_vs_StaticNoLA` | +5.78 pp | [+5.13, +6.44] pp | 64/0/0 | < 2.5e-04 | < 2.00e-03 | **True** |
| `PHY_OLLA_Met_vs_CG3` | +67.50 pp | [+56.72, +78.12] pp | 50/14/0 | < 2.5e-04 | < 2.00e-03 | **True** |

### 8d. Multi-Regime Non-BLER TSCAI (`Asym_v5_r5`)

| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |
|---|---:|---|---|---:|---:|:---:|
| `TSCAI_415_Met_vs_NoTrack` | +99.06 pp | [+97.19, +100.00] pp | 64/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_NoTrack` | +15.10 pp | [+13.63, +16.61] pp | 64/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_LinearIdx` | +3.86 pp | [+2.62, +5.26] pp | 64/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_HybridSlack` | +4.95 pp | [+3.49, +6.53] pp | 64/0/0 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_415_AET_vs_VQDPP_v52Tuned` | +8.11 pp | [+6.54, +9.75] pp | 63/0/1 | < 2.5e-04 | < 1.50e-03 | **True** |
| `TSCAI_600_Met_vs_NoTrack` | +89.38 pp | [+77.50, +97.50] pp | 31/1/0 | < 2.5e-04 | < 1.50e-03 | **True** |

## 9. Exploratory Diagnostics (Unadjusted — Strictly Segregated from Confirmatory Families)

| Diagnostic Comparison | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p |
|---|---:|---|---|---:|
| `Expl_V46VQ_vs_Asym_AET` | +0.03 pp | [-1.50, +1.63] pp | 33/0/31 | 0.9915 |
| `Expl_V46VQ_vs_Asym_Stress3` | +0.31 pp | [-0.99, +1.77] pp | 9/48/7 | 0.6400 |
| `Expl_V46VQ_vs_Asym_RawMet` | +0.16 pp | [-0.42, +1.09] pp | 2/61/1 | 0.8260 |
| `Expl_V46VQ_vs_Asym_CF10x64_BatchOvr` | -2.34 pp | [-31.68, +26.65] pp | 7/0/57 | 0.8960 |
| `Expl_Asym_vs_AsymNoVQ_CF10x64_BatchOvr` | +45.99 pp | [+27.88, +62.99] pp | 64/0/0 | < 2.5e-04 |
| `Expl_Asym_vs_AsymNoVQ_PHYNomMet` | +23.91 pp | [+15.31, +33.59] pp | 30/34/0 | < 2.5e-04 |

