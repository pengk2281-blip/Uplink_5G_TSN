# `v7.1` ICC/GLOBECOM Main-Track Closure Report

- **Prior Frozen Locks Verified Intact**: `227/227` (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16 — ZERO bytes modified)
- **Pre-Registered Independent EESM Protocol**: `r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204/PROTOCOL_V7_1_INDEP_EESM_EXTVAL.md` (`sha256 = 38b0e6dd497962e7c7e1c81e9e0d6d9b3dc47e51df37aa528942e8ae54c5a9c2`)
- **Independent EESM Confirmatory Verdict (`m = 3`, Holm `FWER <= 0.05` on Virgin `DEV_HELD64 [1200..1263]`)**: `2/3` (`ALL_V71_EESM_CONFIRMATORY_PASS = False`)

## 1. Closure of Red-Team Item 2 & P1-4: True Same-Collector (`beta_u1=0.25 + ZeroFallbackExactMsg`) `NoVQ` & 10-Seed `DeepMLP` (`DEV64`)
- **Zero-Fallback Credit Verification**: `0` fallbacks and `0` missing maps across all `20` `NoVQ_v71` training runs (`17,760` `TRAIN` episodes) AND `0` fallbacks across the `30`-episode `SlotAligned_v7` flagship replay (`25315` exact mapped timely messages).
- **Flagship vs True Same-Collector `NoVQ_v71_lam6.0` (`DEV64`)**: AET diff = `+5.16 pp` (`95% CI [+2.94, +6.94]`, `p = < 1.0e-04`).
- **Flagship vs True Same-Collector `NoVQ_v71_lam8.0` (`DEV64`)**: AET diff = `+6.99 pp` (`p = < 1.0e-04`).
- **10-Seed `External_DeepMLP_VQ` vs `External_DeepMLP_NoVQ6.0` (`DEV64`)**: AET diff = `+8.76 pp` (`p = < 1.0e-04`).
- **Flagship vs Genuinely Independent `Ext_RHC_LP_3Step` (`DEV64`)**: AET diff = `+19.46 pp`, 3-Stress diff = `+2.66 pp`.
- **Flagship vs Genuinely Independent 10-Seed `Ext_RawState_LagPPO` (`DEV64`)**: AET diff = `+9.49 pp`, 3-Stress diff = `+18.91 pp`.

## 2. Pre-Registered Independent EESM + LDPC CB-Segmented External Validation (`DEV_HELD64 [1200..1263]`)
| Arm | Nom Met | Nom AET | Raw Met | OLLA-Shock | EESM-BLER20 | EESM-m5 | PDCCH-3DCI | 32UE-Cong | MultiCell-ICI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SlotAligned_v7_Adapt` | 99.84% | 64.65% | 99.38% | 97.66% | 69.06% | 83.59% | 99.84% | 100.00% | 79.69% |
| `NoVQ_v71_lam6.0_FullNoVQ` | 88.59% | 60.31% | 59.38% | 70.78% | 15.94% | 83.59% | 84.69% | 100.00% | 37.34% |
| `NoVQ_v71_lam8.0_FullNoVQ` | 88.75% | 58.66% | 58.28% | 72.34% | 14.69% | 85.16% | 84.69% | 100.00% | 36.09% |
| `NoVQ_lam6.0_FullNoVQ` | 87.50% | 61.19% | — | 67.81% | 11.41% | 85.78% | 83.59% | 100.00% | 36.09% |
| `Shield_RawSel_v7_Adapt` | 99.53% | 66.26% | 99.22% | 97.50% | 63.28% | 77.81% | 99.22% | 100.00% | 72.50% |
| `FixedPLCPrio_LearnedRes` | 100.00% | 62.77% | — | 98.44% | 63.44% | 89.22% | 99.84% | 100.00% | 75.31% |
| `LinearIdx_v7_Adapt` | 99.06% | 62.91% | 98.59% | 97.81% | 61.41% | 77.34% | 99.22% | 100.00% | 73.28% |
| `External_DeepMLP_10s_VQ` | 100.00% | 62.78% | 100.00% | 98.28% | 74.69% | 91.41% | 100.00% | 100.00% | 79.69% |
| `External_DeepMLP_10s_NoVQ60` | 94.69% | 55.26% | 88.28% | 74.38% | 19.69% | 93.44% | 91.88% | 100.00% | 44.06% |
| `Ext_RHC_LP_3Step` | 100.00% | 43.27% | — | 54.69% | 25.00% | 95.31% | 100.00% | 100.00% | 67.19% |
| `Ext_RawState_LagPPO` | 94.38% | 57.48% | 94.38% | 24.69% | 9.22% | 87.81% | 86.56% | 100.00% | 45.31% |
| `CausalExact1Batch_BnB_v2` | 100.00% | 63.51% | — | 98.44% | 60.94% | 84.38% | 100.00% | 100.00% | 78.12% |
| `CG_StdOLLA10%` | 65.62% | 45.14% | — | 15.62% | 1.56% | 57.81% | 67.19% | 100.00% | 23.44% |

### Confirmatory Holm Family (`m = 3`, `FWER <= 0.05`)
- **`H1_IndepPHY_VQ_AET_vs_SameColl_NoVQ6`**: diff = `+4.33 pp` (`95% CI [+2.55, +6.00]`, `raw p = < 1.0e-04`, `Holm p = < 3.00e-04`, `sig = True`)
- **`H2_IndepPHY_Stress_vs_LinearIdx`**: diff = `+3.75 pp` (`95% CI [+1.48, +6.48]`, `raw p = 4.00e-04`, `Holm p = 8.00e-04`, `sig = True`)
- **`H3_IndepPHY_RawAutonomy_NoShield_vs_Shield`**: diff = `+0.16 pp` (`95% CI [-0.94, +1.41]`, `raw p = 0.9368`, `Holm p = 0.9368`, `sig = False`)

## 3. Closure of Item 1 (`C09` Per-Seed Tier Audit) & Item 3 (`CERT16 BLER20 ep=2831` Forensics)
- **`C09` Per-Seed Tier Audit**: `NoShield` achieved Tier-1 `Strict_100pct` on `10/10` seeds; `Shield` achieved Tier-1 `Strict_100pct` on `6/10` seeds (`[11, 44, 66, 77, 88, 99]`), falling back on `[22, 33, 55, 110]`.
- **Conditional on Exact 6 `Strict_100pct` Tier-Matched Seeds (`CERT16`)**: Raw Met diff = `+0.61 pp`, Shield-minus-NoShield Override = `+8.43 pp`, 3-Stress diff = `+5.90 pp`.
- **`CERT16 BLER20 ep=2831` Forensic Proof**: Zero-slack U0 contention knife-edge (245/250 = 98.00% even under uncontested dedicated U0): under 20% exogenous BLER, UE 1 already exhausts 100% of its 5-miss budget from exogenous HARQ triple-failures alone. In our 4-PLC-Only diagnostic (zero Vision, zero Async), EDF with accumulated-miss tie-breaking (-round(rem_ms,2), -missed_periods) just barely preserves UE 1 at 245/250 = 98.0% ({0: 0.996, 1: 0.980, 2: 0.984, 3: 0.992}), whereas pure slack-first ordering ({0: 1.000, 1: 0.976, 2: 0.984, 3: 1.000}) or full 16-UE scheduling (where Vision protected flows and neural score tie-breaks compete for the 2 U0 grants, including NonCausal_SLAFeasible_Oracle_BnB met=0.0) costs UE 1 a single U0 slot (244/250 = 97.6% < 98.0%). To preserve strict blind-confirmation integrity, frozen CERT16 is NOT modified; we report ep=2831 transparently as the sole zero-margin U0 contention/tie-breaking boundary among the 7 common-failure episodes. (`4-PLC-Only EDF` rates = `{'0': 0.996, '1': 0.98, '2': 0.984, '3': 0.992}` vs `Slack-Aware` = `{'0': 1.0, '1': 0.976, '2': 0.984, '3': 1.0}`).

## 4. Closure of P1-5: Real-Time `500 µs` Budget (`12,000` Batches Each on `16 UE` & `32 UE Congested`)
- **Bit-Exact Grant Parity (`OARCv5FastInferencePolicy` vs `OARCv5CrossLayerPolicy`)**: `100.000%` `decision_trace_sha256` match across all episodes on both `16 UE` and `32 UE`!
- **`16 UE` Reference vs FastInference**: Reference P99 = `380.7 µs` (`>500µs` = `0.253%`) -> **FastInference P99 = `219.0 µs` (`>500µs` = `0.033%`)**.
- **`32 UE Congested` Reference vs FastInference**: Reference P99 = `579.7 µs` (`>500µs` = `3.325%`) -> **FastInference P99 = `316.2 µs` (`>500µs` = `0.155%`)**.
