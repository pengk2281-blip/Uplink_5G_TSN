# Stage 8C-4H preregistration

No policy/critic updates. This explicit successor records the user's selection
of C-O2 and authorization to generate the already frozen V2 CONFIG. C-O1 is
closed as negative result/future work. Old configuration/text/results stay fixed.

## Frozen mechanism and data

Optimized exact implementation: research/stage8c4g/exact.py, source digest in
entry.json; official depth4/max candidates8/active16/H128/nodes10000. Fraction
output, integer numerator integration, original H-protected EDF continuation,
public calendar/CQF/feedback, no new arrivals/results in O. New adapter binds
this implementation; six-opportunity computations remain profiling only.
V2 generator uses STAGE8C4F_PROSPECTIVE_DEV_V2_FINAL.json unchanged:1280ms,
full A640/B320, recovery B1/B2 [320ms,832ms)128 packets each, source-family
generation phases. CQF phase remains frozen model phase; generation phase is
NOT rewritten as CQF phase. Packet IDs id/flow/integer-period-index.
Outcome key SHA256('V2-v2|trace_seed|packet_id|attempt_index'), first64 bits;
failure below floor(2**64/10). Same keyed outcomes across all rule policies.
No policy seeds are consumed. 42/7 remain FUTURE training seeds, no new episodes.

V2 wrapper schedules all public UL opportunities through H, then FLUSH. Receiver
measurements continue to max(H,last physical event) canonical cycle boundary;
125us report release delay is excluded from availability denominator. No core
event handler/order/capacity changes. Implementation-only observer/history/log
projections must reproduce frozen observer DTOs on old small traces before V2.

## Five deterministic rule comparators

B0: EDF physical legality, no H protection (explicit traditional comparator).
B1: H legal tiers then EDF. B2: H then largest Z, EDF tie.
B3: H then Z_i + Y_i/T_i (one-packet/one-period normalization), EDF tie;
this is an explicitly disclosed rule comparator, not old learned A3 or a claim
that packet/time debts share raw units. Class B has no Y. No coefficient search.
B4: H then frozen sum Z deltaX - sum_A(Y/T**2)deltaU, EDF tie.
All receive the same public observer. B3->B4 direct decisions compare on B4's
SAME state as well as separate-trajectory performance; do not attribute diverged
histories to a single root action. Report Z/Y ablations and externality as
overlapping diagnostic tags, not disjoint causal effects.

Log empty/H-locked/multiple, G gap, near-tie <=.05 (unchanged 4G threshold),
top-gap>.05, component dominance and multiple reasonable actions within .05
of best G. DFR denominator=ALL actual UL decisions, including empty queues;
also report nonempty and multi-action denominators. Near-boundary SLA uses
one-packet margin band 1/N; time band one receiver cycle/accounting horizon.
Flow categories safe/near/violating/severe follow 4E one/two-grid convention.
No post-result boundary adjustment. Longer grid resolution is not power.

## Closed-loop counterfactual sample and diagnostic probes

B4 roots: at most one first legal-multiple window at/after each public target
{64,256,448,640,832,1088}ms, before the next target (last before H), per trace.
Root actions: B4 and exact-G runner-up, EDF tie. Roots selected by public state,
never downstream outcomes. Maximum36 roots. Two common-random tapes: original
V2 suffix and one SHA256('4H-crn-v1|scenario|packet|attempt') suffix. Preserve ALL
consumed/prefix outcomes. Snapshot prefix once, change only root action, then
uniform B4 closed-loop continuation to full V2 FLUSH. No partial long oracle.

Long primary metrics remain vector: on-time/excess/satisfied/time/worst-flow.
Additive residual is well-defined in packet/tick units:
deltaM_long-(-deltaX_O), deltaU_long-deltaU_O. Threshold SLA counts/excess/worst
are nonlinear; no canonical additive O attribution, so do NOT subtract unrelated
short-window ratios or packet counts from these metrics. Report their paired
long effects and boundary migrations separately. Also compare realized known-
cohort short effects to distinguish O expectation noise from beyond-window tail.
DeltaJ values are continuation-specific diagnostic labels, not new rewards/VQs.

Offline probes only: fixed ridge(alpha1) and kNN(k5), train normalization within
leave-one-trace-out, no random window split/search. Physical/H/Z/Y/O/released
N/M/margins/pending/time/action features only. No final N/arrival/outcome targets
as inputs. State, action-conditioned and pairwise targets separately. Predict
uncentered and pairwise constraint changes; include sign/top1/EV and training
majority baseline. Six developer families are not independent certification.

## Reopening policy gate (before labels)

Resolution and accounting valid; debts actually evolve; collection budget
feasible (one B4 trace <=120s, total five-rule block <=3600s; implementation budget,
not RAN realtime). Long headroom: >=20% roots have paired beneficial primary
effect on >=one cost-oriented SLA metric without >1pp OT loss; same direction
on BOTH tapes in >=three trace families. Repeated public state taxonomy.
Predictability: leave-trace pairwise sign >=70% and >=10pp above train-majority
on nonzero labels, plus nonnegative EV where target variance is nonzero.
Do not select among objectives by best post-result score; priority L1 general
constraint coordination, then L2 only if boundary mechanism evidenced, then L3
only if recovery-specific; else L4 no stable target. Report limitations/failed
conditions; no policy training this turn EVEN if gate is Go.

If probes have too few independent/root labels, do not award Go from a mean.
Historical stage4E negative conclusion remains about old data; V2 is a separate
prospective diagnostic, never a rewritten historical result. G8 stays false.
