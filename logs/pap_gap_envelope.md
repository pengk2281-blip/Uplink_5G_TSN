# R206 -- PAP gap envelope (simulation-free structural counting)

- N_CTU = 16; convex window `Mbar < 2*N_CTU = 32` (F'' > 0), F'' = 0 exactly at the ceiling, F'' < 0 past it.
- Production universe {1,2,5}; frame loads fixed by period arithmetic (P7), only the intra-frame slot split is free.

## ARM A -- operating envelope (inside the convex window)

| arm | n | max gap | median gap | all inside window | bound violations |
|---|---|---|---|---|---|
| abp_balance_class | 256 | 2.837e-02 | 3.554e-03 | True | 0 |
| dbp_dual_balanced | 256 | 1.234e-02 | 1.417e-03 | True | 0 |

## ARM A2 -- exact cells (K | n_p for every class)

- cells: 96, gap exactly zero: 96, all zero: **True**

## ARM B -- convex-window boundary scan

| K | N | max Mbar | gap | inside window |
|---|---|---|---|---|
| 2 | 30 | 15.0 | +0.000e+00 | True |
| 2 | 60 | 30.0 | -1.284e-16 | True |
| 2 | 90 | 45.0 | -1.451e-16 | False |
| 2 | 120 | 60.0 | +0.000e+00 | False |
| 2 | 180 | 90.0 | +0.000e+00 | False |
| 2 | 255 | 127.5 | -4.501e-08 | False |
| 2 | 375 | 187.5 | -2.017e-06 | False |
| 2 | 510 | 255.0 | +4.987e-16 | False |
| 2 | 1020 | 510.0 | +3.303e-16 | False |
| 2 | 4095 | 2047.5 | -6.581e-16 | False |
| 4 | 29 | 7.2 | +1.906e-02 | True |
| 4 | 58 | 14.5 | +5.497e-03 | True |
| 4 | 87 | 21.8 | +9.651e-04 | True |
| 4 | 116 | 29.0 | -1.270e-16 | True |
| 4 | 174 | 43.5 | +1.288e-04 | False |
| 4 | 232 | 58.0 | +0.000e+00 | False |
| 4 | 377 | 94.2 | +2.103e-06 | False |
| 4 | 493 | 123.2 | -1.205e-06 | False |
| 4 | 1015 | 253.8 | -7.623e-07 | False |
| 4 | 4089 | 1022.2 | -1.166e-11 | False |
| 8 | 57 | 7.1 | +9.953e-03 | True |
| 8 | 57 | 7.1 | +9.953e-03 | True |
| 8 | 57 | 7.1 | +9.953e-03 | True |
| 8 | 114 | 14.2 | +3.091e-03 | True |
| 8 | 171 | 21.4 | +1.328e-03 | True |
| 8 | 228 | 28.5 | +6.146e-04 | True |
| 8 | 342 | 42.8 | +8.423e-05 | False |
| 8 | 456 | 57.0 | +9.787e-16 | False |
| 8 | 969 | 121.1 | -9.694e-07 | False |
| 8 | 4047 | 505.9 | -7.534e-09 | False |
| 16 | 113 | 7.1 | +5.080e-03 | True |
| 16 | 113 | 7.1 | +5.080e-03 | True |
| 16 | 113 | 7.1 | +5.080e-03 | True |
| 16 | 113 | 7.1 | +5.080e-03 | True |
| 16 | 113 | 7.1 | +5.080e-03 | True |
| 16 | 226 | 14.1 | +1.629e-03 | True |
| 16 | 339 | 21.2 | +7.393e-04 | True |
| 16 | 452 | 28.2 | +3.758e-04 | True |
| 16 | 1017 | 63.6 | +1.101e-05 | False |
| 16 | 4068 | 254.2 | -5.667e-07 | False |
| 32 | 225 | 7.0 | +2.566e-03 | True |
| 32 | 225 | 7.0 | +2.566e-03 | True |
| 32 | 225 | 7.0 | +2.566e-03 | True |
| 32 | 225 | 7.0 | +2.566e-03 | True |
| 32 | 225 | 7.0 | +2.566e-03 | True |
| 32 | 225 | 7.0 | +2.566e-03 | True |
| 32 | 225 | 7.0 | +2.566e-03 | True |
| 32 | 450 | 14.1 | +8.353e-04 | True |
| 32 | 900 | 28.1 | +2.047e-04 | True |
| 32 | 4050 | 126.6 | -3.993e-06 | False |

Generated 2026-09-14T20:03:38.
