# R210 -- the census is necessary: an order-tight separation

Any census-free rule `s = f(index, K)` faces an adversary that puts every
index sharing a slot value into ONE period class.  That class has size
`M >= ceil(N/K)` and occupies a single slot, so its per-class deviation is
`M(1-1/K) >= (N/K)(1-1/K) = Omega(N)`, while DBP stays `O(1)`.

| N | rule | max class size M | deviation | N/K(1-1/K) | bound holds | dev/N |
|---|---|---|---|---|---|---|
| 1000 | index_mod | 250 | 250 | 188 | True | 0.2500 |
| 1000 | contiguous | 250 | 250 | 188 | True | 0.2500 |
| 1000 | stride | 250 | 250 | 188 | True | 0.2500 |
| 1000 | random_s0 | 255 | 255 | 188 | True | 0.2550 |
| 1000 | random_s1 | 265 | 265 | 188 | True | 0.2650 |
| 2000 | index_mod | 500 | 500 | 375 | True | 0.2500 |
| 2000 | contiguous | 500 | 500 | 375 | True | 0.2500 |
| 2000 | stride | 500 | 500 | 375 | True | 0.2500 |
| 2000 | random_s0 | 512 | 512 | 375 | True | 0.2560 |
| 2000 | random_s1 | 525 | 525 | 375 | True | 0.2625 |
| 4000 | index_mod | 1000 | 1000 | 750 | True | 0.2500 |
| 4000 | contiguous | 1000 | 1000 | 750 | True | 0.2500 |
| 4000 | stride | 1000 | 1000 | 750 | True | 0.2500 |
| 4000 | random_s0 | 1032 | 1032 | 750 | True | 0.2580 |
| 4000 | random_s1 | 1021 | 1021 | 750 | True | 0.2552 |
| 8000 | index_mod | 2000 | 2000 | 1500 | True | 0.2500 |
| 8000 | contiguous | 2000 | 2000 | 1500 | True | 0.2500 |
| 8000 | stride | 2000 | 2000 | 1500 | True | 0.2500 |
| 8000 | random_s0 | 2028 | 2028 | 1500 | True | 0.2535 |
| 8000 | random_s1 | 2079 | 2079 | 1500 | True | 0.2599 |
| 16000 | index_mod | 4000 | 4000 | 3000 | True | 0.2500 |
| 16000 | contiguous | 4000 | 4000 | 3000 | True | 0.2500 |
| 16000 | stride | 4000 | 4000 | 3000 | True | 0.2500 |
| 16000 | random_s0 | 4074 | 4074 | 3000 | True | 0.2546 |
| 16000 | random_s1 | 4064 | 4064 | 3000 | True | 0.2540 |
| 40000 | index_mod | 10000 | 10000 | 7500 | True | 0.2500 |
| 40000 | contiguous | 10000 | 10000 | 7500 | True | 0.2500 |
| 40000 | stride | 10000 | 10000 | 7500 | True | 0.2500 |
| 40000 | random_s0 | 10108 | 10108 | 7500 | True | 0.2527 |
| 40000 | random_s1 | 10034 | 10034 | 7500 | True | 0.2509 |

### DBP on the same adversarial censuses (upper side)

| N | rule | per-class deviation |
|---|---|---|
| 1000 | dbp_on_index_mod | 1 |
| 1000 | dbp_on_contiguous | 1 |
| 1000 | dbp_on_stride | 1 |
| 1000 | dbp_on_random_s0 | 1 |
| 1000 | dbp_on_random_s1 | 1 |
| 2000 | dbp_on_index_mod | 0 |
| 2000 | dbp_on_contiguous | 0 |
| 2000 | dbp_on_stride | 0 |
| 2000 | dbp_on_random_s0 | 1 |
| 2000 | dbp_on_random_s1 | 1 |
| 4000 | dbp_on_index_mod | 0 |
| 4000 | dbp_on_contiguous | 0 |
| 4000 | dbp_on_stride | 0 |
| 4000 | dbp_on_random_s0 | 1 |
| 4000 | dbp_on_random_s1 | 1 |
| 8000 | dbp_on_index_mod | 0 |
| 8000 | dbp_on_contiguous | 0 |
| 8000 | dbp_on_stride | 0 |
| 8000 | dbp_on_random_s0 | 1 |
| 8000 | dbp_on_random_s1 | 1 |
| 16000 | dbp_on_index_mod | 0 |
| 16000 | dbp_on_contiguous | 0 |
| 16000 | dbp_on_stride | 0 |
| 16000 | dbp_on_random_s0 | 1 |
| 16000 | dbp_on_random_s1 | 0 |
| 40000 | dbp_on_index_mod | 0 |
| 40000 | dbp_on_contiguous | 0 |
| 40000 | dbp_on_stride | 0 |
| 40000 | dbp_on_random_s0 | 1 |
| 40000 | dbp_on_random_s1 | 1 |

### Verdicts

- every census-free rule exceeds the bound: **True**
- every census-free rule hits the pigeonhole size M >= ceil(N/K): **True**
- DBP stays within 1 on EVERY adversarial census (max 1): **True**
- smallest census-free dev/N over the grid: **0.25** (does not vanish with N, i.e. the gap is a rate, not a constant)

### What this buys over the measurement

R184 reports index-mod worst per-class deviation 19796 at the 40000-device
ceiling.  Read alone that is one unlucky adversarial census and invites the
reply that a better census-free rule would do better.  The separation shows
no census-free rule can: the adversary above is available against EVERY
such rule, so 19796 is an instance of a Theta(N) law rather than an
artefact.  The census is therefore the price of O(1) balance -- which is
the theoretical content behind the state column of Table VII.1.

Generated 2026-09-14T21:21:11.
