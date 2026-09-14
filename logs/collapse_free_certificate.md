# R218 -- the collapse-free load certificate

Onset exists iff `mu = Lambda/(K*N_CTU) > mu_min(K_max, thr)`, so the
collapse-FREE load is

    Lambda_safe = mu_min(K_max, thr) * K * N_CTU,

or, in per-slot terms that need no frame convention,

    (Lambda/K)_safe = mu_min(K_max, thr) * N_CTU   arrivals per slot.

**The per-slot form is the one to quote across systems**: per-slot arrival
and contention units are physical, whereas `Lambda` and `K` are frame
conventions.  A different aligned-contention system evaluates ONE
inequality with its own parameters -- no numbers are borrowed from it, and
none are invented here.

## Production operating point

- `mu` = **0.7766**, `mu_min` = **0.2**
- `Lambda_safe` = **12.8** against an actual **49.702** -> margin **3.883x** over the certificate
- per-slot safe **3.2** against actual **12.425**
- escaping the collapse window by headroom alone would need `K*N_CTU` to grow by **3.883x**
- collapse is structural at this load: **True**

## Certificate table (excerpt)

| K | N_CTU | K_max | thr | mu_min | Lambda_safe | per-slot safe |
|---|---|---|---|---|---|---|
| 1 | 8 | 1 | 0.05 | None | None | None |
| 1 | 8 | 1 | 0.10 | None | None | None |
| 1 | 8 | 2 | 0.05 | None | None | None |
| 1 | 8 | 2 | 0.10 | None | None | None |
| 1 | 8 | 3 | 0.05 | None | None | None |
| 1 | 8 | 3 | 0.10 | None | None | None |
| 1 | 8 | 5 | 0.05 | None | None | None |
| 1 | 8 | 5 | 0.10 | None | None | None |
| 1 | 8 | 10 | 0.05 | None | None | None |
| 1 | 8 | 10 | 0.10 | None | None | None |
| 1 | 16 | 1 | 0.05 | None | None | None |
| 1 | 16 | 1 | 0.10 | None | None | None |
| 1 | 16 | 2 | 0.05 | None | None | None |
| 1 | 16 | 2 | 0.10 | None | None | None |
| 1 | 16 | 3 | 0.05 | None | None | None |
| 1 | 16 | 3 | 0.10 | None | None | None |
| 1 | 16 | 5 | 0.05 | None | None | None |
| 1 | 16 | 5 | 0.10 | None | None | None |
| 1 | 16 | 10 | 0.05 | None | None | None |
| 1 | 16 | 10 | 0.10 | None | None | None |
| 1 | 32 | 1 | 0.05 | None | None | None |
| 1 | 32 | 1 | 0.10 | None | None | None |
| 1 | 32 | 2 | 0.05 | None | None | None |
| 1 | 32 | 2 | 0.10 | None | None | None |
| 1 | 32 | 3 | 0.05 | None | None | None |
| 1 | 32 | 3 | 0.10 | None | None | None |
| 1 | 32 | 5 | 0.05 | None | None | None |
| 1 | 32 | 5 | 0.10 | None | None | None |
| 1 | 32 | 10 | 0.05 | None | None | None |
| 1 | 32 | 10 | 0.10 | None | None | None |
| 1 | 64 | 1 | 0.05 | None | None | None |
| 1 | 64 | 1 | 0.10 | None | None | None |
| 1 | 64 | 2 | 0.05 | None | None | None |
| 1 | 64 | 2 | 0.10 | None | None | None |
| 1 | 64 | 3 | 0.05 | None | None | None |
| 1 | 64 | 3 | 0.10 | None | None | None |
| 1 | 64 | 5 | 0.05 | None | None | None |
| 1 | 64 | 5 | 0.10 | None | None | None |
| 1 | 64 | 10 | 0.05 | None | None | None |
| 1 | 64 | 10 | 0.10 | None | None | None |

## Verdicts

- every `K >= 2` cell has a finite `mu_min`: **True**
- `K = 1` is degenerate (no phase freedom, so no spreading and no onset): **True**
- `mu_min` rises with `K_max` (the retry cap buys load tolerance): **True**
- `Lambda_safe` monotone in each knob: **True**

## What this buys for the cross-system reading

It replaces "the phenomenon should also occur elsewhere" with a
**usable criterion plus a quantified margin**.  Two consequences:

1. **The production collapse is structural, not incidental.**  The
   operating point sits **3.883x above** its own certificate, so no
   amount of parameter tidying removes it -- the remedy has to be the
   spreading the paper proposes, which is exactly the claim the mechanism
   rests on.
2. **Transfer is a check, not a claim.**  Any system with an aligned time
   lattice, periodic arrivals, a shared contention pool and a FINITE retry
   cap computes `(Lambda/K)` and `N_CTU` and evaluates one inequality.  The
   prediction is falsifiable per system, and this paper does not need to
   have measured any of them.

**Honest boundary**: `mu_min` is evaluated on a grid (steps of 0.025), so
the certificate carries that resolution; and the whole picture presumes
the convex window holds, i.e. per-slot loads below `2*N_CTU`.

Generated 2026-09-15T01:07:51.
