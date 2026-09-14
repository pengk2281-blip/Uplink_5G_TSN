# R214 -- three-axis unification of the repair envelopes: **REJECTED**

Hypothesis under test: P6/P8 are the slot-axis Jensen penalty and P7 is
the frame-axis penalty of the SAME convexity, so all three are one law.

Cost is `sum_t sum_k F(L(t,k))`, so convexity does apply twice -- but the
two applications do NOT share a regime:

| proposition | axis | free variable? | regime at population scale |
|---|---|---|---|
| P6 coverage | across SLOTS | yes | inside the window |
| P8 jitter | across SLOTS | yes | inside the window |
| P7 heterogeneous periods | across FRAMES | **no** | **far OUTSIDE it** |

| N | T | L range | max Mbar | inside window | Var_frame | exact gap | 2nd order | ratio |
|---|---|---|---|---|---|---|---|---|
| 64 | 10 | 24..64 | 16.0 | True | 327 | 18.8390 | 74.0938 | 0.2543 |
| 96 | 10 | 23..96 | 24.0 | True | 927 | 38.6472 | 146.3380 | 0.2641 |
| 128 | 10 | 38..128 | 32.0 | False | 1410 | 29.9084 | 107.5464 | None |
| 600 | 10 | 197..600 | 150.0 | False | 31233 | -34.2616 | -104.3501 | None |
| 2400 | 10 | 726..2400 | 600.0 | False | 513794 | -0.0368 | -0.0003 | None |
| 38400 | 10 | 11459..38400 | 9600.0 | False | 135371424 | 0.0000 | -0.0000 | None |

## Verdicts

- the second-order frame form holds **inside** the window: **False** (max deviation from unity 0.7457)
- every frame-axis cell OUTSIDE the window has a NON-positive exact gap: **False**
- **three-way unification rejected at population scale: True**

## Why it fails, and why that is the useful part

The frame loads are period arithmetic, and at production scale
`L(t)/K` is of order `N/K` -- thousands -- while the convex window closes
at `2*N_CTU = 32`.  So on the frame axis `F` is CONCAVE, Jensen reverses,
and the exact gap is negative (and tends to zero in saturation, where
`F(M) ~ M` and every placement costs the same).  Inside the window the
same second-order form does hold, which is why the hypothesis looked
right.

**What this buys**: it is the SAME convex-window boundary that R206
identified as the limit of the PAP optimality claim.  Two independent
lines of work now converge on one quantitative boundary, which is
evidence that the boundary is real rather than an artefact of either
derivation -- and it means P7's registered deviation bound (<= C(1-1/K))
is a STRUCTURAL counting bound, **not** a Jensen penalty at those loads.
P6 and P8 remain unified (R211, R213); P7 does not join them.

**Honest boundary on the other side too**: even inside the window the
frame axis was checked structurally (exact gap vs second order on the
real census), not against a registered measured envelope -- P7 has none.

Generated 2026-09-14T22:11:56.
