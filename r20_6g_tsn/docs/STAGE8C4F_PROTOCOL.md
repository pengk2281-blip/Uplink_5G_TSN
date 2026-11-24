# Stage 8C-4F preregistration — supervised O only

This protocol is frozen before generating labels or fitting models. G8 remains
false. No policy, critic, G4 controller, historical trace or certification trace
will be updated. Supervised diagnostic weights are not policy checkpoints.

## Samples and separation

1. The 180 saved rule states from the six original development families:
   leave-one-trace-family-out validation.
2. All 464 registered teacher states: five folds, grouped by physical geometry
   (including horizon); repeated geometries with different debts stay together.
3. A fixed 64-state supplemental diagnostic grid: F in {2,4,6,8}, eight
   deadline patterns, two time-history settings, horizon four. These are known
   cohorts, not arrivals or new policy episodes. Their extended deadlines are
   diagnostic inputs, not amendments to Class A/B contracts. Supplements may
   train a model, but matching physical input signatures of validation states
   are excluded. The six named mechanism conflicts are evaluated separately.

No random window split. A validation family/geometry and its identical physical
input signatures are excluded from training. Calibration uses the first
SHA256-selected fifth of the remaining groups, never the validation labels.
Certification files are forbidden by the successor reader; protection hashes
may read raw bytes without parsing.

## Fixed comparisons and budget

Targets: O1 predicts absolute X and U/T, then the unchanged true Z/Y computes
idle-relative G; O2 directly predicts G; O3 learns pairwise guidance ordering
with a scalar score. O1 excludes all Z/Y, epsilon, N/M/U counters, EWMA and flow
IDs from inputs. O2/O3 receive Z and Y/T explicitly, with matching causal data.

Models: B0 ridge (alpha=1); B1 shared row MLP 64/32; B2 shared per-flow encoder
16, mean/sum pooling and candidate-conditioned decoder 32. All support a
variable number of flows. No raw flow-ID shortcut; public EDF tie priority is
retained because it is part of the frozen reference policy. No Transformer.
Float32, one CPU thread, deterministic seed 42, Adam lr .002, exactly 240 full
batch supervised updates for each nonlinear fit. No early stopping, rerun or
search. Ridge O3 is a pairwise least-squares diagnostic; nonlinear O3 uses
pairwise logistic loss. B0/B1/B2 are diagnostic functions, not schedulers.

## State definitions (overlapping sets, disjoint diagnostic partition)

Eligible actions always use the unchanged physical/H mask. Tolerance 1e-8.
Non-trivial: multiple eligible actions and nonzero exact guidance span.
Opportunity-sensitive: debt+H ranking is not in the exact-G optimal set.
Near-tie: positive top-two exact guidance gap <= .05 packet-equivalent.
High-regret: some eligible action loses >= .1 packet-equivalent exact G.
Conflict union: non-trivial OR opportunity-sensitive OR near-tie OR
cross-flow externality. These are label-side validation strata, not online
features. Partition precedence: H-locked, opportunity-sensitive, near-tie,
other non-trivial, zero-span. No overall-accuracy-only acceptance.

## Fixed fallback and mathematical scope

Each fit uses calibration maximum coordinate error for X and U/T (O1), or
maximum score error (O2/O3). For O1, per-state guidance error envelope is
sum_i Z_i eX + (Y_i/T_i) eU; predicting absolute rows avoids doubling errors
when comparing actions. Fallback if predicted top-two score gap <= twice the
envelope, or fewer training flows/horizon coverage, or pending time uncertainty.
H-locked states use their sole legal action without learned ranking.

Calibration maxima are EMPIRICAL envelopes, not universal certificates or
conformal coverage guarantees. Offline exact errors establish whether the
sufficient bound holds in a particular validation state. A deployable safety
certificate requires independent justified bounds. Fallback uses only causal
features, predicted gaps and training-only envelopes; it never inspects a
validation state's true G/error to choose whether to fall back.

## Preregistered C-O gate

Preferred target O1. Select architecture by development conflict top-1,
then nonzero pairwise accuracy, then lower X MAE; no parameter changes.
Raw model: non-trivial top-1 >= .90, opportunity-sensitive top-1 >= .90,
pairwise sign >= .90, high-regret selected-action error (> .1) <= .01.
Apply the same thresholds to teacher geometry validation; denominator-zero
items are unavailable, not automatically successful. Supplementary/core
mechanism evidence is not independent performance certification.
Hybrid: named C1/conflict regression actions preserved 100%, H preserved 100%,
validation high-regret error <= .01; empirical fallback is reported separately
and cannot rescue a failing raw ranking gate. Median batch-one inference plus
input/H construction must be below exact O; mean hybrid development overhead
must drop >= 20%. No real-time RAN compliance claim.

If any gate fails: C-O No-Go, no policy training. There is no second fit based
on results. V2 can still be frozen as a prospective statistical contract.

## Profiling and resolution

Exact-O diagnostic grid F={2,4,6,8}, depth={2,4,6}, max attempts={1,2};
three timing repeats and one separate memory probe. Frozen production limits
remain depth four, eight candidates, sixteen known active packets. Larger
inputs are rejected, not silently truncated. Batch-one approximation timings
include a separate input/H measurement and exclude exact teacher calculations.

Miss-rate grids N={8,16,32,64,100,128,320,640}; specify grid resolution rather
than claim a universal statistical sample size. Availability tick resolution,
report release cadence, event magnitude and sampling uncertainty are distinct.
If warranted, freeze Prospective Development V2 CONFIG ONLY before any future
policy training; do not generate policy episodes this turn. Existing six
development and six certification traces remain unchanged. Certification
resolution changes require a separate explicit protocol review.
