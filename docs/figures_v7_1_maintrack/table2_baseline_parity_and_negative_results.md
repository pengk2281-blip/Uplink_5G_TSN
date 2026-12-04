# Table 2: Baseline Training/Frontend Parity & Explicit Negative-Results Disclosure

## Part A: Training Budget, Architecture, and Frontend Parity
| Arm | Params | Seeds | Train Budget/Seed | Collector / Optimizer | VQ | `OARC-v5` Frontend | 18D TSN Feats | Deploy Shield |
| --- | ---: | ---: | ---: | --- | :---: | :---: | :---: | --- |
| SlotAligned_v7_Adapt (Flagship) | 225 | 10 | 960 | ZeroFallbackExactMsg + beta_u1=0.25 | True | True | True | Adaptive r:3->5 (0.21% CERT ovr) |
| NoVQ_v71_lam6.0 / lam8.0 (New Clean Ablation) | 225 | 10 | 960 | ZeroFallbackExactMsg + beta_u1=0.25 (100% matched!) | False | True | True | Adaptive r:3->5 (and Raw unshielded) |
| NoVQ_lam2.2..8.0 (Frozen v7 Pareto) | 225 | 10 | 960 | AsymCredit + beta_u1=0.0 | False | True | True | Adaptive r:3->5 (and Raw unshielded) |
| External_DeepMLP_10s_VQ / NoVQ60 | 909 | 10 | 960 | Immediate textbook Lag-PPO (no ExactMsg / beta_u1) | Both (VQ & NoVQ6.0) | True | True | Adaptive r:3->5 (and Raw unshielded) |
| Ext_RawState_LagPPO (New Independent DRL) | 867 | 10 | 960 | Immediate textbook Lag-PPO | False | False | False | None (pure raw 8D wireless state) |
| Ext_RHC_LP_3Step (New Independent Optimizer) | 3 | 1 | 160 | 3-batch (15ms) LP relaxation + PRB rounding | False | False | False | None (raw BSR/TTD/CQI/HARQ/SLA-deficit) |
| LinearIdx_v7_Adapt | 55 | 10 | 960 | CEM-ES direct episode return | True | True | True | Adaptive r:3->5 (and Raw unshielded) |
| FixedPLCPrio_LearnedRes | 225 | 10 | 960 | ZeroFallbackExactMsg + beta_u1=0.25 | True | True | True | Hard PLC + Adaptive r:3->5 |
| CausalExact1Batch_BnB_v2 | 4 | 1 | 160 | TRAIN-160 grid search | True | True | False | Adaptive r:3->5 |

## Part B: Mandatory Negative-Results & Scope Disclosure (Entered Verbatim into Main Text)
| ID | Empirical Finding | Exact Numbers | Main-Track Paper Treatment |
| --- | --- | --- | --- |
| NR-1 | Frozen CERT16 Global12 = 10/12 (`ALL_V7_CONFIRMATORY_PASS = False`) | C02 vs LinearIdx AET +1.01 pp (raw p=0.0315, Holm p=0.0630); C08 Adapt vs FixedR3 3-Stress +1.09 pp (p=0.3605) | Disclosed in Abstract/Main Table; Adaptive barrier downgraded from 'stress-improving core claim' to low-intervention safeguard. |
| NR-2 | `FixedPLCPrio_LearnedRes` achieves higher 3-Stress than Flagship | CERT16 3-Stress: FixedPLC 93.12% vs Flagship 91.93% (+1.20 pp); AET: Flagship 74.20% vs FixedPLC 72.18% (+2.02 pp) | Presented explicitly as a safety-vs-efficiency operating choice on the Pareto frontier (no composite score). |
| NR-3 | `External_DeepMLP_LagPPO_VQ` (909 params) leads on Panel-2 continuous PHY SLA metrics | CERT16 m0 OLLA: DeepMLP 89.69% vs Flagship 86.41%; LDPC OLLA: 94.06% vs 91.25%; In-Dist AET: Flagship 74.20% vs DeepMLP 73.33% (+0.87 pp); 3-Stress: Flagship 91.93% vs DeepMLP 87.76% (+4.17 pp, p=0.0035) | Reported directly: higher-capacity MLP trades nominal AET and 2x inference cost for stronger continuous-PHY margin. |
| NR-4 | Exogenous `BLER20` (83.59%) and legacy `min_mcs=5` (67.97%) remain hard physical regimes | 6/7 CERT16 BLER20 common-fail episodes are single-UE physically infeasible; 1/7 (ep=2831) is a zero-slack multi-PLC U0 tie-breaking boundary. | Dedicated Scope & Limitations paragraph + Proposition 6 analytical gap disclosure. |
| NR-5 | Low-penalty `NoVQ_lam2.2` matches Flagship AET (74.18% vs 74.20%) if deploy shield is allowed to carry safety | CERT16 NoVQ_lam2.2: 74.18% AET, 99.90% Shielded Met, but Raw Met collapses to 73.85% (502/1920 slips) with 3.39% override (16x Flagship 0.21%); under IndepEESM Raw, SameColl NoVQ_v71_lam6.0 drops to 59.38% vs Flagship 99.38% (+40.00 pp). | Sharpens core claim: VQ improves the efficiency-autonomy frontier (simultaneous 100% Raw SLA + high AET + 0.21% override), NOT unconditional AET dominance. |
| NR-6 | `C09` `Shield x RawSel` achieved Tier-1 Strict_100% validation in only 6/10 seeds (vs 10/10 for `NoShield`) | All 10 seeds CERT16 Raw: 100.00% vs 97.34% (+2.66 pp), Override: 0.21% vs 22.03%; Strict-6 tier-matched subset: Raw 100.00% vs 99.39%, Override 0.22% vs 8.65% (39x), 3-Stress 91.93% vs 86.02% (+5.90 pp). | Renamed from 'SameRawSel' to 'Identical Raw-Validation Selection Rule' with both 10-seed and 6-seed tier-matched decompositions reported. |
