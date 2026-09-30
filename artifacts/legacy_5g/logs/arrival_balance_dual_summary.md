# R182e summary: dual-balanced constructive phase (balance_dual)

Source: logs/perturb_arrival_balance_dual_gate.json (R182e, balance_dual = per-class round-robin + least-loaded residual greedy, 300 sf, seeds 42-46, budget_constant, realloc=False, random + residue orderings); reference rows: R173 (srp/random_base), R182 (balance4), R182c (balance_class) and the R182c residue probe. Metric: e2e_success[aos_cqf], mean(95% CI).

Official random ordering | dual-balanced | SRp | random | ABP (balance4) | balance_class | dual-SRp | dual-random | dual-ABP | dual-BC |
|---|---|---|---|---|---|---|---|---|---|
| heavy_beta φ=0.5 | 4532±118 | 3785±90 | 4519±137 | 4545±87 | 4533±107 | +747±105 | +12±39 | -13±60 | -1±16 |
| heavy_beta φ=0.75 | 4654±86 | 3524±57 | 4633±136 | 4645±83 | 4639±93 | +1130±39 | +22±72 | +9±34 | +15±27 |
| heavy_beta φ=1 | 4502±154 | 2978±116 | 4538±120 | 4523±100 | 4493±169 | +1524±83 | -36±132 | -21±60 | +8±52 |
| heavy_poisson φ=0.5 | 4740±77 | 4183±21 | 4705±107 | 4758±32 | 4742±66 | +557±68 | +35±43 | -19±59 | -2±34 |
| heavy_poisson φ=0.75 | 4689±75 | 3698±91 | 4677±153 | 4686±79 | 4691±98 | +991±24 | +12±93 | +3±41 | -1±48 |
| heavy_poisson φ=1 | 4510±172 | 3007±116 | 4529±137 | 4514±132 | 4520±153 | +1503±76 | -18±101 | -3±75 | -10±19 |

Residue ordering (adversarial for the index-mod rule) | dual-balanced | residue balance4 | residue balance_class | random ABP | dual-B4 | dual-BC | dual-random |
|---|---|---|---|---|---|---|---|
| heavy_beta@0.75 | 4627±107 | 4613±66 | 4629±96 | 4645±83 | +14±62 | -3±41 | -19±37 |
| heavy_beta@1 | 4500±171 | 4420±80 | 4487±175 | 4523±100 | +80±215 | +13±17 | -23±102 |
| heavy_poisson@0.75 | 4683±86 | 4630±51 | 4692±83 | 4686±79 | +53±49 | -9±13 | -3±54 |
| heavy_poisson@1 | 4499±174 | 4422±22 | 4498±155 | 4514±132 | +76±184 | +1±33 | -15±85 |

Structure assertions (no simulation; full periodic population, per-class per-slot maxdev / total per-slot maxdev):

| ordering | mode | p=1 | p=2 | p=5 | total/slot maxdev |
|---|---|---|---|---|---|
| random | balance4 | 4 | 4 | 2 | 1 |
| random | balance_class | 1 | 1 | 1 | 3 |
| random | balance_dual | 1 | 1 | 1 | 1 |
| grouped | balance4 | 1 | 1 | 1 | 1 |
| grouped | balance_class | 1 | 1 | 1 | 3 |
| grouped | balance_dual | 1 | 1 | 1 | 1 |
| residue | balance4 | 19 | 21 | 9 | 1 |
| residue | balance_class | 1 | 1 | 1 | 3 |
| residue | balance_dual | 1 | 1 | 1 | 1 |

Population sweep (sizes 1..400 x 20 draws x 3 orderings): worst total/slot maxdev = 1, worst per-class maxdev = 1.

Verdicts (R182e gate meta):
- u1_dual_gt_srp_all_6: True
- u2_dual_eq_random_all_6: True
- u3_dual_eq_balance4_all_6: True
- u4_dual_eq_balance_class_all_6: True
- u5_dual_res_gt_b4_res_direction_4of4: True
- u5_dual_res_gt_b4_res_possig_cells: ['heavy_poisson@0.75']
- u6_dual_res_eq_bc_res_all_4: True
- u7_dual_res_eq_random_all_4: True
- u8_audit_identity: True
- s1_structure_maxdev_le1_real_pop: True
- s2_structure_maxdev_le1_pop_sweep: True

Generated 2026-09-04T13:43:52.
