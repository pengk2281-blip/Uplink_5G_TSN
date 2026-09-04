# R183 summary: execution-coverage robustness of ABP/DBP

Source: logs/perturb_balance_coverage_gate.json (R183, balance_dual_cover / balance4_cover, 300 sf, seeds 42-46, realloc=False); reference rows: R181 stagger_cover (SRp, realloc=True) and R173 base_slot0 / R182e / R182 anchors.  Metric: e2e_success[aos_cqf], mean(95% CI).

| DBP heavy_beta phi=0.75 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 2851&plusmn;46 | | | | | |
| c=0.25 | 3854&plusmn;479 | | | | | |
| c=0.5 | 4281&plusmn;283 | | | | | |
| c=0.75 | 4494&plusmn;252 | | | | | |
| c=0.9 | 4596&plusmn;196 | | | | | |
| c=1.0 | 4654&plusmn;86 | | | | | |

| DBP heavy_beta phi=1.0 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 1128&plusmn;130 | | | | | |
| c=0.25 | 3145&plusmn;833 | | | | | |
| c=0.5 | 3906&plusmn;424 | | | | | |
| c=0.75 | 4248&plusmn;305 | | | | | |
| c=0.9 | 4421&plusmn;151 | | | | | |
| c=1.0 | 4502&plusmn;154 | | | | | |

| DBP heavy_poisson phi=0.75 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 3059&plusmn;62 | | | | | |
| c=0.25 | 4010&plusmn;430 | | | | | |
| c=0.5 | 4392&plusmn;264 | | | | | |
| c=0.75 | 4550&plusmn;225 | | | | | |
| c=0.9 | 4652&plusmn;146 | | | | | |
| c=1.0 | 4689&plusmn;75 | | | | | |

| DBP heavy_poisson phi=1.0 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 1085&plusmn;144 | | | | | |
| c=0.25 | 3156&plusmn;859 | | | | | |
| c=0.5 | 3931&plusmn;410 | | | | | |
| c=0.75 | 4237&plusmn;330 | | | | | |
| c=0.9 | 4424&plusmn;222 | | | | | |
| c=1.0 | 4510&plusmn;172 | | | | | |

| ABP heavy_beta phi=0.75 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 2851&plusmn;46 | | | | | |
| c=0.25 | 3768&plusmn;513 | | | | | |
| c=0.5 | 4297&plusmn;410 | | | | | |
| c=0.75 | 4576&plusmn;181 | | | | | |
| c=0.9 | 4633&plusmn;153 | | | | | |
| c=1.0 | 4645&plusmn;83 | | | | | |

| ABP heavy_beta phi=1.0 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 1128&plusmn;130 | | | | | |
| c=0.25 | 3061&plusmn;865 | | | | | |
| c=0.5 | 3935&plusmn;456 | | | | | |
| c=0.75 | 4325&plusmn;238 | | | | | |
| c=0.9 | 4478&plusmn;107 | | | | | |
| c=1.0 | 4523&plusmn;100 | | | | | |

| ABP heavy_poisson phi=0.75 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 3059&plusmn;62 | | | | | |
| c=0.25 | 3942&plusmn;446 | | | | | |
| c=0.5 | 4370&plusmn;345 | | | | | |
| c=0.75 | 4620&plusmn;179 | | | | | |
| c=0.9 | 4671&plusmn;146 | | | | | |
| c=1.0 | 4686&plusmn;79 | | | | | |

| ABP heavy_poisson phi=1.0 | cover | e2e mean | | | | | |
|---|---|---|---|---|---|---|---|
| c=0.0 | 1085&plusmn;144 | | | | | |
| c=0.25 | 3005&plusmn;872 | | | | | |
| c=0.5 | 3903&plusmn;520 | | | | | |
| c=0.75 | 4313&plusmn;270 | | | | | |
| c=0.9 | 4486&plusmn;126 | | | | | |
| c=1.0 | 4514&plusmn;132 | | | | | |

## Headline verdicts (paired, seeds 42-46, t-95%)

- heavy_beta phi=0.75: DBP capture@c0.5 median 0.84 (gate>=0.6: True); V4a DBP>SRp partial CI excl 0 {'0.25': True, '0.5': True, '0.75': True}; coverage floor c* = 0.5 (DBP at c* beats full SRp).
- heavy_beta phi=1.0: DBP capture@c0.5 median 0.87 (gate>=0.6: True); V4a DBP>SRp partial CI excl 0 {'0.25': False, '0.5': True, '0.75': True}; coverage floor c* = 0.5 (DBP at c* beats full SRp).
- heavy_poisson phi=0.75: DBP capture@c0.5 median 0.82 (gate>=0.6: True); V4a DBP>SRp partial CI excl 0 {'0.25': True, '0.5': True, '0.75': True}; coverage floor c* = 0.5 (DBP at c* beats full SRp).
- heavy_poisson phi=1.0: DBP capture@c0.5 median 0.86 (gate>=0.6: True); V4a DBP>SRp partial CI excl 0 {'0.25': False, '0.5': True, '0.75': True}; coverage floor c* = 0.5 (DBP at c* beats full SRp).

Gates: {"V1_headroom_all_blocks": false, "V2_repair_significant_all_blocks": true, "V3_capture_ge_0p6_all_dbp_blocks": true, "V4a_dbp_gt_srp_partial_all_blocks": false, "V4b_c_star_le_0p5": true}
