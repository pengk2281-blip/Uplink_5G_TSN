# Phase-jitter robustness envelope (R202)

Jitter model: each device slips +-1 GF slot with probability q/2 each (symmetric). K=4, N_CTU=16. Exact trinomial convolution (no Taylor approximation in the headline numbers).

## N=8 (n=2/slot); aligned=0.3635, balanced(q=0)=0.0625, Delta=0.3010

| q | bar_P exact | Taylor2 | |err| | rho retention |
| --- | --- | --- | --- | --- |
| 0.00 | 0.06250 | 0.06250 | 0.000000 | 1.00000 |
| 0.05 | 0.06795 | 0.06795 | 0.000001 | 0.98191 |
| 0.10 | 0.07296 | 0.07297 | 0.000012 | 0.96525 |
| 0.25 | 0.08540 | 0.08549 | 0.000089 | 0.92391 |
| 0.50 | 0.09761 | 0.09787 | 0.000263 | 0.88335 |

## N=16 (n=4/slot); aligned=0.6202, balanced(q=0)=0.1760, Delta=0.4442

| q | bar_P exact | Taylor2 | |err| | rho retention |
| --- | --- | --- | --- | --- |
| 0.00 | 0.17603 | 0.17603 | 0.000000 | 1.00000 |
| 0.05 | 0.18048 | 0.18048 | 0.000001 | 0.98996 |
| 0.10 | 0.18459 | 0.18459 | 0.000003 | 0.98072 |
| 0.25 | 0.19480 | 0.19484 | 0.000041 | 0.95773 |
| 0.50 | 0.20483 | 0.20497 | 0.000140 | 0.93515 |

## N=24 (n=6/slot); aligned=0.7734, balanced(q=0)=0.2758, Delta=0.4975

| q | bar_P exact | Taylor2 | |err| | rho retention |
| --- | --- | --- | --- | --- |
| 0.00 | 0.27580 | 0.27580 | 0.000000 | 1.00000 |
| 0.05 | 0.27943 | 0.27943 | 0.000002 | 0.99270 |
| 0.10 | 0.28278 | 0.28278 | 0.000003 | 0.98598 |
| 0.25 | 0.29111 | 0.29111 | 0.000004 | 0.96924 |
| 0.50 | 0.29931 | 0.29936 | 0.000048 | 0.95275 |

## N=32 (n=8/slot); aligned=0.8648, balanced(q=0)=0.3635, Delta=0.5013

| q | bar_P exact | Taylor2 | |err| | rho retention |
| --- | --- | --- | --- | --- |
| 0.00 | 0.36350 | 0.36350 | 0.000000 | 1.00000 |
| 0.05 | 0.36644 | 0.36643 | 0.000003 | 0.99414 |
| 0.10 | 0.36915 | 0.36914 | 0.000008 | 0.98874 |
| 0.25 | 0.37590 | 0.37588 | 0.000022 | 0.97526 |
| 0.50 | 0.38257 | 0.38255 | 0.000020 | 0.96196 |

## Conclusion

collision-domain capture retention stays >= 0.883 even when half of the devices misplace by one slot (q=0.5); at the more realistic q=0.25 it stays >= 0.924. Phase jitter is a second-order (Jensen-variance) penalty, not a first-order one: the symmetric slip leaves expected slot loads invariant.

Max |Taylor2 - exact| over the grid: 0.000263 (the second-order Jensen formula is an accurate closed form in the operation domain).