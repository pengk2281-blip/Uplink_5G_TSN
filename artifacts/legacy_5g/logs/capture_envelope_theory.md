# Capture-rate envelope theory (R201)

Closed-form capture fraction R(c) in the collision domain (K=4, N_CTU=16):

    R(c) = [ bar_P(0) - bar_P(c) ] / [ bar_P(0) - bar_P(1) ]

## Operation domain (all per-slot loads <= 2*N_CTU = 32)

| N | R(0.25) | R(0.5) | R(0.75) | R(0.9) | monotone |
| --- | --- | --- | --- | --- | --- |
| 8 | 0.4215 | 0.7352 | 0.9317 | 0.9889 | True |
| 16 | 0.4102 | 0.7236 | 0.9267 | 0.9878 | True |
| 24 | 0.4042 | 0.7158 | 0.9227 | 0.9869 | True |
| 32 | 0.4038 | 0.7124 | 0.9200 | 0.9862 | True |

Within the operation domain the envelope is monotone non-decreasing in c (Jensen convexity of the load-weighted functional).  Out of domain (N > 32) the ratio degenerates and is not asserted.

## R183 empirical capture_median (e2e, heavy beta/poisson x phi 0.75/1.0)

| c | mean | range |
| --- | --- | --- |
| c0.25 | 0.6544 | [0.6173, 0.6789] |
| c0.5 | 0.8469 | [0.8223, 0.8667] |
| c0.75 | 0.9393 | [0.9290, 0.9502] |

## Honest conclusion

- Collision-domain R(c) is monotone-saturating (mathematical).
- R183 e2e capture_median runs consistently ABOVE the collision-domain envelope at c=0.25..0.75 (e.g. c=0.5: e2e mean 0.847 vs collision 0.712-0.735).
- Agreement is DIRECTIONAL only; the gap is the e2e domain's nonlinear amplification of collision reductions.  R201 does not claim pointwise numerical equality.