# 8C-4 successor diagnosis — preregistration

Scope: six frozen development traces, their existing A5 training/evaluation logs,
464 frozen teacher states, and the synthetic complexity grid below. No training,
optimizer steps, actor changes, additional stochastic episodes, certification
semantic reads, or model selection. Private TB traces are executor-only for
post-outcome, single-action counterfactual replays; never oracle/actor inputs.

## Exact references and limits

Independently enumerate the current known packet cohort, public iid TB model and
UL/CQF timing. Root and subsequent choices obey exactly the frozen H protection.
Four UL horizon; six UL is a separately labelled diagnostic, not a new O.
Pending-feedback packets are excluded exactly as in O; unsafe availability
coordinates are UNKNOWN, not evidence of zero physical controllability.

Separate objectives: (1) frozen-pressure Z/Y drift surrogate; (2) expected known
cohort on-time services; (3) reported-prefix plus known-due-cohort mean positive
average SLA excess; (4) number satisfying average SLA. The latter two are bounded
diagnostic surrogates, not true full-episode SLA guarantees. No future arrivals.
Evaluate root action under identical optimal continuation. This root-Q regret
does NOT equal regret of the full real closed-loop rule. A frozen-debt/timer
finite-window continuation, if reported, is labelled separately.

Residual means strictly positive regret; ties never counted as errors. Descriptive
small-regret cutoff 0.001 in each stated objective's units. No acceptance threshold
or post-result coefficient adjustment. Save every window and all legal root Qs.

## Costs and predictability

Separate the cost report's measurement interval from release/action time. A report
measured before the action is already fixed even if released later. Assess both
the specifically credited label and future known-cohort action leverage.
Single legal action implies zero current leverage; pending hidden receiver state
implies unknown where relevant. Earlier windows may have potential leverage;
potential expected leverage is not proof the historical miss was avoidable.
For an availability measurement ending before the earliest CQF delivery caused
by this action, leverage is identically zero regardless of hidden timer state.
This timing proof does not reveal the missing value of the measurement itself.

Compare actual discounted Monte Carlo returns (gamma .9) with frozen pre-update
critic predictions. Legal-information regression/table probes use fixed
leave-one-trace-family-out validation; no fitted model is deployed. Their EV is an
empirical predictability probe, NOT a proven theoretical ceiling. Singleton states
do not estimate conditional variance. Exact branch variance decomposition is only
for the known-cohort finite-window model, not full historical return decomposition.
Pairwise expected action costs are model quantities, not advance outcome truth.

## Replays, scale and complexity

Forward-only frozen A1/A5 and rule on six development traces. For seed7, enumerate
all independently recorded A5-vs-rule action differences, but distinguish same
public state from diverged trajectories. Causal tests force a single *currently
legal* rule action at the A5 state, then use the same frozen A5 continuation and
same executor trace. Report gain/loss/tie per metric, no causal claim from raw
trajectory disagreement. CPU timing need not be byte-reproducible.

Report both absolute |G|/(|u|+1e-12) and gauge-invariant logit spans; group by legal
choices, debt state and residual. No scaling changes.

Synthetic diagnostic grid: packets/flows 1,2,4,8; UL depth 2,4,6; max attempts 1,2;
extended 8ms deadlines only in synthetic profile; three timed repetitions and
one Python tracemalloc repetition. Copies of settings, existing node cap 10,000,
record explicit budget rejection. No frozen business/model/config modifications.
Descriptive complexity fit, no extrapolated real-time guarantee. No O/G neural
approximation trained this turn; approximation precision remains unproven.

## Route decision

R requires repeatable observable residual with safe bounded correction, not just
one nonzero oracle regret. O requires causal high-precision approximation and
actual deployment speed evidence as well as expansion cost. C requires identified
actionable cost and stable pairwise differences, without redefining business VQ.
Potential is distinct from fully meeting training prerequisites. G8 stays false;
8C-4 No-Go is unchanged. New diagnostics cannot silently reopen training.
