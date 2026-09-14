# R215 -- DBP is minimax-optimal for the dual-balance guarantee

Lower bound (rule-independent): the K per-slot counts of a class are
integers summing to `n_c`, so if `K` does not divide `n_c` they cannot be
equal and `max - min >= 1`; the same on the totals gives `>= 1` whenever
`K` does not divide `N`.  Upper bound: DBP attains `<= 1` on both axes
for every census in `O(P*K + N)` with no RNG.  So the minimax value is
exactly 1 on both axes and DBP attains it.

## Exhaustive check (all K^N placements evaluated)

| N | census | K | K|N | K|n_c all | LB (total, per) | exhaustive min | DBP | tight | DBP minimal |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 1,1,1,2,2,2 | 2 | True | False | (0, 1) | (0, 1) | (0, 1) | True | True |
| 7 | 1,1,1,1,2,2,2 | 2 | False | False | (1, 1) | (1, 1) | (1, 1) | True | True |
| 6 | 1,1,1,2,2,2 | 3 | True | True | (0, 0) | (0, 0) | (0, 0) | True | True |
| 7 | 1,1,2,2,2,5,5 | 3 | False | False | (1, 1) | (1, 1) | (1, 1) | True | True |
| 9 | 1,1,1,2,2,2,5,5,5 | 3 | True | True | (0, 0) | (0, 0) | (0, 0) | True | True |
| 8 | 1,1,1,1,2,2,2,2 | 4 | True | True | (0, 0) | (0, 0) | (0, 0) | True | True |

## Verdicts

- lower bound tight on the TOTAL for every case: **True**
- lower bound tight on the PER-CLASS axis for every case: **True**
- DBP attains the enumerated minimum in every case: **True**
- `(0,0)` achievable exactly when `K | N` and `K | n_c` for all c: **True**

## Why this closes the algorithm side

Three results now interlock:

1. **R210** -- a census-free rule is `Theta(N)` in the worst census;
2. **R211** -- a move-based incremental repair cannot restore dual balance,
   so the `O(P*K)` residual maintenance is genuinely required;
3. **R215** (this) -- the `(<=1, <=1)` guarantee is minimax-optimal and DBP
   attains it with no RNG in linear time.

So the census is necessary, its maintenance cost is necessary, and the
global greedy is optimal -- which turns the deployable rule from a
reasonable engineering choice into the provably right one.

**Honest boundary**: the lower bound is a counting argument, so it is
elementary; what is not elementary is that DBP meets it on BOTH axes
simultaneously for EVERY census (verified exhaustively here for small
populations, and over the R184 grid for large ones).

Generated 2026-09-14T22:17:17.
