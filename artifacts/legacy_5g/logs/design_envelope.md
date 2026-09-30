# R211 -- the unified design layer

## Arm A: one closed form for the retention envelopes

`Pbar(c) = [F((1-c)N + cN/K) + (K-1) F(cN/K)] / N`, `R(c) = [Pbar(0)-Pbar(c)]/[Pbar(0)-Pbar(1)]` (R201).  Claim under test: in the
near-quadratic regime `R(c) = 1 - (1-c)^2`, independent of N, K, N_CTU
and of the traffic law.

| N | K | c | exact | 1-(1-c)^2 | abs err |
|---|---|---|---|---|---|
| 32 | 4 | 0.25 | 0.4035 | 0.4375 | 0.0340 |
| 32 | 4 | 0.50 | 0.7126 | 0.7500 | 0.0374 |
| 32 | 4 | 0.75 | 0.9203 | 0.9375 | 0.0172 |

- max abs error over the operation domain (N <= 2*N_CTU): **0.082855**  (285 finite cells)

Inversion (design law): to capture a fraction R of the repair,

| R | required coverage c = 1 - sqrt(1-R) |
|---|---|
| 0.5 | 0.2929 |
| 0.75 | 0.5 |
| 0.9 | 0.6838 |
| 0.95 | 0.7764 |

## Arm B: churn update -- is O(1) per event enough?

- events: 400
- local (affected-class-only) update preserves F1<=1 and F2<=1 in **366/400** events (rate 0.915)
- devices moved per event: max **4**, mean **0.367** (<= 1 on every event: **False**)

**HONEST STATUS for Arm B**: the MOVE count is O(1) as hoped, but the
**F1/F2 guarantees survive only 366/400 of events** (rate 0.915).  A single local repair move is
therefore NOT sufficient to restore dual balance after every churn
event -- the O(1)-update claim of R185 needs either more than one repair
move, or an explicit relaxation of F1/F2 under churn.  This arm does NOT
establish order-tightness and should not be cited as if it did.

### Reading

- Arm A, if the error is small, retires the operational definitions of
  P6/P8 in favour of a single one-line law; the three R201 numbers
  (0.4375 / 0.75 / 0.9375) then become evaluations of `1-(1-c)^2` rather
  than independent measurements, which is exactly the merge the
  scatter-of-propositions criticism asked for.
- Arm B, if the guarantees survive with <=K moves, shows the O(P*K+N)
  full recompute is unnecessary under churn and the O(1) on-demand
  evaluation of R185 is not merely sufficient but order-optimal: a
  join/leave must move at least one device for some censuses, so no rule
  can do better than Omega(1) per event.

Generated 2026-09-14T21:34:09.
