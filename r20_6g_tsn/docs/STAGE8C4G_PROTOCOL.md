# Stage 8C-4G preregistration

Frozen before new labels, optimization measurements or supervised fits.
No policy update, no held-out parse, no V2 trace generation. Historic sources,
models, gates and results are hash protected. The historical Stage8C index is
preserved; this successor index is its explicit addendum.

## Exact and analytical diagnostics

Reference: frozen JointOpportunity. A new diagnostic implementation may cache
public calendar/H/CQF and replace repeated Fraction arithmetic with integer
numerators at a common exact probability denominator. All X/U/deltas/H/masks
must compare as exact Fractions, not floating tolerances. Old code is untouched.
Data: 180 saved development states, 464 existing teacher states, 64 supplements,
nine named corners. Scaling grid F={2,4,6,8}, depth={2,4,6}, attempts={1,2}.
Same CPU, one Torch thread, batch one; one warmup, five measured repeats at
scaling, three at development. Memory measured separately.

An isolated-flow reference (same forced root, other-flow root becomes idle)
defines local O. Analytic terminal-only boundary replaces local O only when
EVERY known nonpending radio packet has H_skip=0. Define boundary=analytic-local
on that domain and zero elsewhere. Interaction=exact-local-boundary. This is
an operational, policy-dependent decomposition, not a unique causal Shapley
partition. Initial acknowledgement/time baselines remain in local, not double
counted. Exact boundary includes U with known deadline accounting.

Interaction graph: shared feasible UL occupancy envelopes over the same known
calendar, including retry readiness; undirected connected-component closure
permits indirect influences. CQF collisions are absent in the frozen scope.
Truth can audit edges but cannot create inference edges. False positives are
allowed as a conservative graph; any false negative invalidates graph fitting.
Eight fixed third-flow readiness/attempt interventions on two three-flow
geometries; focal DTOs and common root actions fixed. No future packet/result.

## One bounded supervised comparison

Only if graph has no observed false negatives: one shared encoder (16), pairwise
message encoder (16), summed interaction messages, decoder (32) predicts X,U/T.
No debt/flow-ID features. Same architecture/budget for full and residual target:
seed42, CPU float32, Adam .002, 240 full-batch steps, no rerun/search. Development
leave-family-out, teacher five geometry folds; supplements excluded on matching
geometry. Analytic-certified states are excluded from BOTH fitting tasks and
restored by the same exact analytical boundary at prediction. Residual teacher
is exact minus isolated local. Final fits only for mechanism/timing, not CV.
Intervention families are not fit. Padding/permutation keeps public EDF priority.

## Unchanged primary gates

Non-trivial and opportunity-sensitive top1 >=90%, pairwise sign >=90%, selected
regret >.1 rate <=1% in BOTH dev and teacher grouped validation. Empty denominator
is unavailable, not pass. Cross-flow nonzero sign accuracy >=90% and detection
recall >=90%; core/C1/boundary/H 100%. Near-tie positive exact gap <=.05; clearly
separated >.05; do not alter threshold after scores. Also top2, regret and
regret/gap (positive-gap only).

Mathematical coordinate intervals derive from known packets, attempt limits,
fixed probability and accounting length; widen for unresolved interactions.
Strict lower-guidance > all other upper-guidance certifies unique winner.
Weak component dominance only certifies membership, not a strict winner with
zero weights. Calibration maxima are empirical, never universal bounds.
Hybrid: sole legal action, then exact analytic boundary or interval certificate,
then model only if predicted gap >2(training-only calibration envelope), otherwise
optimized exact fallback. Unknown/pending time input -> exact. No true O/gap
or label used in trigger. Report raw ranking separately; fallback cannot rescue
raw approximation gate. Mean complete hybrid latency must save >=20% against
optimized exact on identical dev roots. No real-time compliance assertion.

C-O1 requires ALL mechanism/ranking/externality/efficiency gates. C-O2 denotes
lossless exact algorithm acceleration if approximation fails. C-O2 alone does
not authorize policy/V2 generation: a future explicit exact-interface decision
is required. C-O3 if neither computational route is supported. G8 stays false.
