# Reader packet (abstract only) — do not open the other project documents

> Purpose: this page is the ONLY text handed to a blind-test reader.  It
> contains the abstract verbatim (same source as `docs/paper_manuscript_draft.md`
> "## Abstract") plus the three-sentence instruction.  No other project context,
> title, figures or tables are provided.

## Instruction (read aloud / shown to the reader)

Read the abstract below once.  Then write three sentences in your own words:
(1) what problem the paper addresses; (2) what it found; (3) why it matters.
Do not copy sentences verbatim.

---

## Abstract

Industrial 5G-TSN uplinks mix periodic process-control streams with
event-driven traffic, yet grant-free (GF) NOMA scheduling research—including
the reproduced baseline—treats traffic as near-pure event and was claimed to
lose 45-58% of successful flows when 75% of devices are periodic.  We re-run
that claim under a conserved-load generator and controlled phase placement,
and show the headline loss is an artifact of two confounds: (i) a load drift
(+6.4~+25.0%) in the original mixed-traffic generator, and (ii) the artificial
alignment of all periodic bursts on one subframe slot.  Under conserved load
the true effect is a phase-alignment phenomenon with a clean regime boundary:
slot-aligned periodic bursts collapse the GB-enhanced MCG only at high
periodic share on Beta traffic (phi>=0.6-0.75) and monotonically on Poisson
traffic, losing up to 68-77% of end-to-end (e2e) success at pure periodicity,
while any phase spreading—a structure-blind random per-device offset or a
class-staggered placement—largely restores performance.  In the deployable
aligned domain the class-stagger plus demand-aware budget mechanism (SRp)
raises e2e success over the production CMA-PPO agent by +18.8%/+19.4%
(Beta/Poisson at phi=0.75, same-seed 95% CI excluding 0), recovering Beta
fully to the event-only level and leaving a -22.7% Poisson residual;
pure-periodic residual (-15.8%/-37.2%) marks the applicability boundary.  The
operative knowledge is the observable phase/regime configuration — a rule over
the periodic share and placement selects among the production policy, SRp, and
spreading — not a learned state representation (Section V).  A periodic-feature
CMA-PPO, including a conserved-load retrain, adds at most +4.3% e2e over SRp
and turns negative at pure periodicity on Poisson (-12.4%): the learning layer
is an ablative component, not a positive claim.  The whole chain is supported
by a pre-registered audit protocol (identity, load conservation, paired
five-seed confidence intervals, end-to-end accounting), and two pre-registered
blockage-robustness fixes are reported as structural negative results.
