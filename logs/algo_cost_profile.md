# R207 -- deployable-algorithm cost profile + determinism

Simulation-free. All three constructors are the production functions (`_balance_class_slots`, `_dual_balanced_slots`) plus the stateless index-mod rule, so the measurement is of the deployed code.

## Determinism (zero-RNG claim)

- every constructor bitwise identical across repeated runs: **True**

## Measured runtime (best-of-N, ms)

| N | K | index-mod | balance_class | DBP |
|---|---|---|---|---|
| 1000 | 2 | 0.004 | 0.297 | 0.444 |
| 1000 | 4 | 0.004 | 0.290 | 0.409 |
| 1000 | 8 | 0.004 | 0.279 | 0.408 |
| 1000 | 16 | 0.004 | 0.279 | 0.416 |
| 1000 | 32 | 0.004 | 0.281 | 0.418 |
| 5000 | 2 | 0.013 | 1.462 | 2.091 |
| 5000 | 4 | 0.014 | 1.480 | 2.077 |
| 5000 | 8 | 0.014 | 1.497 | 2.106 |
| 5000 | 16 | 0.014 | 1.451 | 1.977 |
| 5000 | 32 | 0.013 | 1.478 | 2.059 |
| 10000 | 2 | 0.025 | 2.868 | 4.150 |
| 10000 | 4 | 0.025 | 2.975 | 4.212 |
| 10000 | 8 | 0.025 | 2.863 | 3.963 |
| 10000 | 16 | 0.025 | 2.832 | 4.199 |
| 10000 | 32 | 0.030 | 2.889 | 4.122 |
| 20000 | 2 | 0.049 | 5.775 | 8.176 |
| 20000 | 4 | 0.049 | 5.783 | 8.189 |
| 20000 | 8 | 0.049 | 5.819 | 8.050 |
| 20000 | 16 | 0.058 | 6.079 | 8.384 |
| 20000 | 32 | 0.053 | 5.654 | 8.217 |
| 40000 | 2 | 0.096 | 11.809 | 17.298 |
| 40000 | 4 | 0.100 | 11.849 | 16.402 |
| 40000 | 8 | 0.112 | 11.417 | 16.997 |
| 40000 | 16 | 0.098 | 11.727 | 16.623 |
| 40000 | 32 | 0.098 | 11.461 | 16.398 |

## Log-log slope of runtime vs N (K=8)

| constructor | slope |
|---|---|
| index_mod | 0.906 |
| balance_class | 1.007 |
| dbp | 1.005 |

## f-EDF ordering-key micro-benchmark (O(F log F) per subframe)

| flows F | sort ms | F log2 F |
|---|---|---|
| 100 | 0.0025 | 664.4 |
| 1000 | 0.0240 | 9965.8 |
| 5000 | 0.2316 | 61438.6 |
| 20000 | 1.1417 | 285754.2 |

Generated 2026-09-14T20:06:43.
