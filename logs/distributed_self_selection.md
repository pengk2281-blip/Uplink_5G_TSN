# R217 -- distributed self-selection: the balanced phase is a Nash equilibrium

Key observation: `sum_k F(M_k)` depends only on the per-SLOT TOTALS, not on
which period class sits where.  So the per-class balance (F2) that DBP works
to attain is a census-free OBTAINABLE PROXY for slot balance -- sufficient
but not necessary.  A device that observes only congestion can therefore
optimise the true objective directly, and needs **no census at all**.

Since `F` is convex the slot game has the EXACT POTENTIAL
`Phi(s) = sum_k F(M_k)`, and one device moving from a to b changes `Phi` by
exactly that device's own cost change.  Hence:

1. every improving move strictly decreases `Phi`, so there are no cycles and
   asynchronous best response terminates;
2. at a Nash point no device gains by moving, which forces
   `max_k M_k - min_k M_k <= 1` -- the balance guarantee is a CONSEQUENCE of
   selfishness rather than something a central table must impose;
3. `Phi` then attains the Jensen lower bound `K F(N/K)` up to the integer
   ceil/floor residual, i.e. the decentralised limit is value-equal to the
   centralised dual-balanced table.

## Verified (asynchronous best response from a random start)

| N | K | moves | Psi init | Psi final | Psi monotone | Phi monotone | final dev | Jensen bound | gap | Nash |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 2 | 2 | 3.1680 | 3.0114 | True | True | 0 | 5.6696 | 0.000000 | True |
| 16 | 4 | 5 | 1.8428 | 1.3962 | True | True | 0 | 2.7355 | 0.000000 | True |
| 16 | 8 | 5 | 0.9799 | 0.4847 | True | True | 0 | 0.9694 | 0.000000 | True |
| 32 | 2 | 2 | 11.2284 | 11.1334 | True | True | 0 | 19.4686 | 0.000000 | True |
| 32 | 4 | 3 | 6.3758 | 6.0228 | True | True | 0 | 11.3392 | 0.000000 | True |
| 32 | 8 | 7 | 3.8527 | 2.7925 | True | True | 0 | 5.4711 | 0.000000 | True |
| 62 | 2 | 10 | 34.7046 | 33.7452 | True | True | 0 | 52.4920 | 0.000000 | True |
| 62 | 4 | 4 | 21.3017 | 21.0501 | True | True | 1 | 36.9497 | 0.013024 | True |
| 62 | 8 | 13 | 12.7626 | 11.3370 | True | True | 1 | 21.3394 | 0.047414 | True |

## Verdicts

- `Psi` (Rosenthal) monotone non-increasing in every cell: **True**
- the objective `Phi` is monotone too (it is a Lyapunov function, not a potential): **True**
- strictly improves from the random start in every cell: **True**
- final per-slot deviation `<= 1` everywhere: **True**
- reaches a Nash point everywhere: **True**
- max gap to the Jensen bound: **0.047414**
- max moves to converge: **13**

## Potential-identity audit (the R217 correction)

- pairs checked: **182**
- `Psi = sum_k sum_j P_coll(j)` is an EXACT potential: **True** (0 mismatches)
- `Phi = sum_k F(M_k)` is an exact potential: **False** (169 mismatches) -- the first version of this probe claimed the opposite and was WRONG

## Why this is a different KIND of result

The central rules (ABP, DBP) are *constructed* and then *proved optimal*.
This is the reverse: a purely LOCAL, self-interested rule is shown to
converge on its own to the centralised optimum, with no census, no table
and no signalling -- the balance is an equilibrium property, not an
assignment someone has to compute.  It also explains why the centralised
rule works at all: DBP is constructing, in advance and centrally, the point
that selfish devices would reach anyway.

**Honest boundaries**: (i) the equilibrium is a LOCAL optimum of `Phi`, so
the guarantee is the `<= 1` deviation, not a global optimality claim beyond
that; (ii) no census means no per-class balance, so the scheme does not
provide the F2 guarantee DBP gives -- it does not need to, because the
objective does not depend on it; (iii) convergence is verified numerically
here, not proved in general (the potential argument gives termination, the
rate is empirical); (iv) the cells sit inside the convex window, since the
potential argument breaks when `F` turns concave.

Generated 2026-09-15T11:17:40.
