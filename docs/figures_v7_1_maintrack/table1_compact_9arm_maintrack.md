# Table 1: Compact Main-Track Summary (Frozen `CERT16` + Supplementary `DEV64` / Virgin `DEV_HELD64`)

> Note: Frozen `CERT16 [2768..2831]` (`NonCausal_SLAFeasible_Oracle_BnB` AET = `90.80%`, `Global12 = 10/12`, `ALL_V7_CONFIRMATORY_PASS = False`) was NEVER re-accessed during `v7.1`. Supplementary arms (`NoVQ_v71_lam6.0`, `Ext_RHC_LP_3Step`, `Ext_RawState_LagPPO`) are evaluated strictly on `DEV64 [1016..1079]` and pre-registered virgin `DEV_HELD64 [1200..1263]`.

| Arm | Split Scope | In-Dist Met (Slips) | Unshielded Raw Met | CF Override | In-Dist AET | 3-Stress Met | IndepEESM AET | IndepEESM OLLA Met |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Proposed VQ (`SlotAligned_v7_Adapt`) | CERT16 + EESM | 100.00% (0/1920) | 100.00% | 0.21% | 74.20% | 91.93% | 64.65% | 97.66% |
| Legacy NoVQ `lam=6.0` (`beta_u1=0`) | CERT16 + EESM | 100.00% (0/1920) | 99.90% | 0.04% | 69.69% | 93.49% | 61.19% | 67.81% |
| Legacy NoVQ `lam=2.2` (Low-Penalty) | CERT16 | 99.79% (4/1920) | 73.85% | 3.39% | 74.18% | 86.46% | — | — |
| Train-Shield (`Shield_RawSel`) | CERT16 + EESM | 99.74% (5/1920) | 97.34% | 22.03% | 75.74% | 84.43% | 66.26% | 97.50% |
| `FixedPLCPrio_LearnedRes` | CERT16 + EESM | 100.00% (0/1920) | — | — | 72.90% | 93.54% | 62.77% | 98.44% |
| `LinearIdx_v7_Adapt` (55p) | CERT16 + EESM | 100.00% (0/1920) | 99.79% | — | 73.19% | 86.67% | 62.91% | 97.81% |
| `External_DeepMLP_VQ` (909p) | CERT16 (5s) / EESM (10s) | 99.90% (1/960) | 99.27% | — | 73.33% | 88.12% | 62.78% | 98.28% |
| True Same-Collector `NoVQ_v71_lam6.0` | DEV64 + EESM (Zero-CERT) | 100.00% | 97.97% | 0.27% | 68.70% | 93.12% | 60.31% | 70.78% |
| Indep. `Ext_RHC_LP_3Step` (No Frontend) | DEV64 + EESM (Zero-CERT) | 100.00% | N/A (No Shield) | 0.00% | 54.40% | 89.06% | 43.27% | 54.69% |
| Indep. `Ext_RawState_LagPPO` (8D, 10s) | DEV64 + EESM (Zero-CERT) | 99.74% | 99.74% | 0.00% | 64.37% | 72.81% | 57.48% | 24.69% |
