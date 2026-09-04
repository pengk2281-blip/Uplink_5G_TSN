# R182 summary: deterministic arrival-balanced phase (ABP)

Source: logs/perturb_arrival_balance_gate.json (R182, balance4, 300 sf, seeds 42-46, budget_constant, realloc=False); reference rows: R173 (base_slot0/srp/random_base) and R179 (det_hi_bal). Metric: e2e_success[aos_cqf], mean(95% CI).

| scen phi | ABP | SRp | random | base_slot0 | det_hi_bal | ABP-SRp | ABP-random | ABP-det_hi_bal |
|---|---|---|---|---|---|---|---|---|
| heavy_beta φ=0.5 | 4545±87 | 3785±90 | 4519±137 | 3548±40 | 4609±152 | +761±112 | +26±88 | -64±111 |
| heavy_beta φ=0.75 | 4645±83 | 3524±57 | 4633±136 | 2851±46 | 4493±71 | +1121±42 | +13±65 | +152±44 |
| heavy_beta φ=1 | 4523±100 | 2978±116 | 4538±120 | 1128±130 | 3388±78 | +1545±58 | -15±89 | +1135±56 |
| heavy_poisson φ=0.5 | 4758±32 | 4183±21 | 4705±107 | 4158±32 | 5234±105 | +575±30 | +53±93 | -476±98 |
| heavy_poisson φ=0.75 | 4686±79 | 3698±91 | 4677±153 | 3059±62 | 4744±84 | +988±36 | +9±91 | -58±20 |
| heavy_poisson φ=1 | 4514±132 | 3007±116 | 4529±137 | 1085±144 | 3381±80 | +1506±55 | -15±69 | +1133±73 |

Dual-track mechanism rows (5G decoded vs TSN arrivals vs e2e):

| scen phi | ABP gb5g | det gb5g | gb ratio | ABP TSN arr | det TSN arr | arr ratio | ABP e2e | det e2e | e2e delta |
|---|---|---|---|---|---|---|---|---|---|
| heavy_beta@0.75 | 6632 | 13804 | 2.08x | 6632 | 13804 | 2.08x | 4645±83 | 4493±71 | +152 |
| heavy_beta@1 | 6422 | 15162 | 2.36x | 6422 | 15162 | 2.36x | 4523±100 | 3388±78 | +1135 |
| heavy_poisson@0.75 | 6787 | 14029 | 2.07x | 6787 | 14029 | 2.07x | 4686±79 | 4744±84 | -58 |
| heavy_poisson@1 | 6429 | 15162 | 2.36x | 6429 | 15162 | 2.36x | 4514±132 | 3381±80 | +1133 |

Pre-registered verdicts (R182 gate meta):
- r182_1_abp_gt_srp_all_6: True
- r182_2_abp_eq_random_all_6: True
- r182_3a_abp_gt_det_hi_bal_phi1_both: True
- r182_3b_abp_vs_det_hi_bal_phi075_within_160: True
- r182_4_identity_phi0_and_audit: True

Generated 2026-09-04T11:51:51.
