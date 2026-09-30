# R213 -- one design equation for the repair envelopes

One object: the per-slot load second moment `sum_k d_k^2`.

| source | `sum_k d_k^2` |
|---|---|
| coverage c (R201) | `(1-c)^2 N^2 (K-1)/K` |
| jitter q (P8/R202) | `K n (2q - 3q^2/2)`, `n = N/K` |

Repair lost: `Delta_bar_p = (1/N)(1/2) F''(Mbar) * sum_k d_k^2`; the
retained fraction divides by the full-repair reference `Delta` (a
platform constant, NOT the quadratic-aligned quantity).

## jitter branch verified against P8's registered values

| N | q | sum d^2 | rho predicted | rho reported (P8) | abs err |
|---|---|---|---|---|---|
| 8 | 0.05 | 0.7700 | 0.98240 | 0.98191 | 0.00049 |
| 8 | 0.10 | 1.4800 | 0.96617 | 0.96525 | 0.00092 |
| 8 | 0.25 | 3.2500 | 0.92571 | 0.92391 | 0.00180 |
| 8 | 0.50 | 5.0000 | 0.88571 | 0.88335 | 0.00236 |
| 16 | 0.05 | 1.5400 | 0.99018 | 0.98996 | 0.00022 |
| 16 | 0.10 | 2.9600 | 0.98112 | 0.98072 | 0.00040 |
| 16 | 0.25 | 6.5000 | 0.95853 | 0.95773 | 0.00080 |
| 16 | 0.50 | 10.0000 | 0.93620 | 0.93515 | 0.00105 |
| 24 | 0.05 | 2.3100 | 0.99281 | 0.99270 | 0.00011 |
| 24 | 0.10 | 4.4400 | 0.98619 | 0.98598 | 0.00021 |
| 24 | 0.25 | 9.7500 | 0.96967 | 0.96924 | 0.00043 |
| 24 | 0.50 | 15.0000 | 0.95333 | 0.95275 | 0.00058 |
| 32 | 0.05 | 3.0800 | 0.99419 | 0.99414 | 0.00005 |
| 32 | 0.10 | 5.9200 | 0.98883 | 0.98874 | 0.00009 |
| 32 | 0.25 | 13.0000 | 0.97547 | 0.97526 | 0.00021 |
| 32 | 0.50 | 20.0000 | 0.96226 | 0.96196 | 0.00030 |

- cells checked: **16**
- max abs error on the retention: **0.00236** (median 0.00043)
- every cell within 0.01: **True**; within 0.005: **True**

## Reading

Coverage and jitter now feed ONE equation through ONE object, so P6 and
P8 are two evaluations of a single design law rather than two
independent propositions -- the merge the scatter-of-propositions
criticism asked for.  Because both enter through `sum_k d_k^2`, their
effects are **additive to second order**, which is what makes the
combined form legitimate.

**Remaining branch (not merged)**: heterogeneous periods (P7) perturbs
the FRAME loads rather than the within-frame split, so it does not enter
the same second moment and is left out deliberately rather than forced
in.

Generated 2026-09-14T22:03:35.
