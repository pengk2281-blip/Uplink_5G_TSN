# R182c summary: per-class arrival-balanced phase (balance_class)

Source: logs/perturb_arrival_balance_class_gate.json (R182c, balance_class = in-class-rank round-robin, 300 sf, seeds 42-46, budget_constant, realloc=False); reference rows: R173 (srp/random_base) and R182 (balance4). Metric: e2e_success[aos_cqf], mean(95% CI).

| scen phi | balance_class | SRp | random | balance4(ABP) | BC-SRp | BC-random | BC-ABP |
|---|---|---|---|---|---|---|---|---|
| heavy_beta φ=0.5 | 4533±107 | 3785±90 | 4519±137 | 4545±87 | +748±104 | +13±47 | -12±45 |
| heavy_beta φ=0.75 | 4639±93 | 3524±57 | 4633±136 | 4645±83 | +1115±48 | +7±65 | -6±49 |
| heavy_beta φ=1 | 4493±169 | 2978±116 | 4538±120 | 4523±100 | +1515±99 | -44±161 | -30±94 |
| heavy_poisson φ=0.5 | 4742±66 | 4183±21 | 4705±107 | 4758±32 | +559±58 | +37±46 | -16±52 |
| heavy_poisson φ=0.75 | 4691±98 | 3698±91 | 4677±153 | 4686±79 | +992±57 | +14±73 | +5±70 |
| heavy_poisson φ=1 | 4520±153 | 3007±116 | 4529±137 | 4514±132 | +1513±60 | -9±88 | +7±62 |

Structure assertions (S1, no simulation; full periodic population, per-class per-slot maxdev):

| ordering | mode | p=1 | p=2 | p=5 | total/slot maxdev |
|---|---|---|---|---|---|
| random | balance4 | 4 | 4 | 2 | 1 |
| random | balance_class | 1 | 1 | 1 | 3 |
| grouped | balance4 | 1 | 1 | 1 | 1 |
| grouped | balance_class | 1 | 1 | 1 | 3 |
| residue | balance4 | 19 | 21 | 9 | 1 |
| residue | balance_class | 1 | 1 | 1 | 3 |

Residue-ordering e2e probe (R182c, adversarial numbering, paired 5-seed):

| cell | residue balance4 | residue balance_class | random ABP | P1 BC-B4 | P2 BC-order-invariance |
|---|---|---|---|---|---|
| heavy_beta@0.75 | 4613±66 | 4629±96 | 4645±83 | +16±71 | -10±79 |
| heavy_beta@1 | 4420±80 | 4487±175 | 4523±100 | +67±212 | -6±62 |
| heavy_poisson@0.75 | 4630±51 | 4692±83 | 4686±79 | +62±49 | +1±107 |
| heavy_poisson@1 | 4422±22 | 4498±155 | 4514±132 | +76±166 | -22±54 |

Verdicts (R182c gate meta):
- u1_bc_gt_srp_all_6: True
- u2_bc_eq_random_all_6: True
- u3_bc_eq_balance4_all_6: True
- u4_audit_identity: True
- s1_structure_maxdev_le1: True

Ordering probe meta:
- p1_cells_bc_gt_b4_possig: ['heavy_poisson@0.75']
- p2_bc_order_invariant_all_4: True

Generated 2026-09-04T13:06:05.
