# Reader packet (abstract only) — do not open the other project documents

> Purpose: this page is the ONLY text handed to a blind-test reader.  It
> contains the abstract verbatim (same source as `docs/design/legacy_5g/paper_manuscript_draft.md`
> "## Abstract") plus the three-sentence instruction.  No other project context,
> title, figures or tables are provided.

## Instruction (read aloud / shown to the reader)

Read the abstract below once.  Then write three sentences in your own words:
(1) what problem the paper addresses; (2) what it found; (3) why it matters.
Do not copy sentences verbatim.

---

## Abstract

Grant-free (GF) NOMA is a candidate uplink for industrial 5G-TSN, yet GF
scheduling research models (near-)pure event traffic: the periodic
process-control streams that dominate real cells are reduced to a load
scalar, and their subframe-level arrival phase is neither modeled nor
controlled. We show this unmodelled dimension is the binding failure at
high periodic share: when periodic bursts share one subframe slot — the
aligned configuration that streams locked to a common TSN gate cycle
produce — end-to-end (e2e) success collapses past a sharp regime boundary
(up to -68.1% Beta / -77.3% Poisson at pure periodicity), with the onset
moving left as the device population grows. Under a conserved-load,
phase-controlled protocol, we characterize this (burstiness, population,
periodic-share) frontier and locate the repair lever: subframe-level
arrival balance, not class semantics, randomisation, or dedicated grants.
We propose a deterministic zero-signalling phase family that attains that
balance by construction: its simplest member (ABP: slot = device index mod
K) reaches the random-spreading upper bound on every tested cell (five-seed
CI containing zero at 300 and 1000 sf) and strictly dominates the
class-stagger SRp (+1121+-42 / +988+-36 e2e at phi=0.75; +3562+-206 /
+3271+-38 at 1000 sf); its dual-balanced member (DBP) keeps per-class and
per-slot balance in one zero-signalling table for any numbering and slot
count (propositions P1-P6, verified by counting; membership changes need
only an O(P.K) re-index); SRp is the unbalanced class-grouped special case
whose -22.7% Poisson residual is a combinatorial census consequence (P6).
ABP also exceeds the dedicated-grant ceiling at pure periodicity
(+1135+-56 / +1133+-73), where a 2.3x 5G decode surplus is redundant at
the TSN bottleneck. We further identify a second, phase-independent failure
family at the TSN bridge — freshness deaths under arbitrary injection order
beyond service capacity — and repair it with a freshness-aware EDF rule
(zero signalling, gateway-local; +753+-16 / +451+-19 e2e on heavy cells,
full 5G-gain retention on light cells); the rule is provably optimal for
the slotted batch-service bridge model (exchange-argument theorem) and
attains the offline matching optimum on every tested cell (gap = 0, 40/40),
certifying the residual as the strategy-independent capacity bound. It
composes additively on top of ABP (+702+-28 / +696+-39), for a two-layer
repair of +87.6% / +75.9% over the collapsed baseline. The operative
knowledge is the observable phase/regime configuration, not a learned
policy: ABP is input-free on the static track (never significantly worse
than the aligned baseline on any tested cell, a bitwise no-op at zero
periodic share), a contention-side lattice estimator recovers the periodic
share and the per-device phase census exactly within a 100 ms window —
positioning cognition as monitoring rather than control — and a
periodic-feature CMA-PPO adds at most +4.3% e2e, turning negative on
pure-periodic Poisson (ablative).
