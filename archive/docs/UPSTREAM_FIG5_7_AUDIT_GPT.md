# Upstream Fig. 5-7 Audit (GPT)

Date: 2026-06-04

## Dependency Order

Fig. 8 depends on the Fig. 5-7 traffic and 5G-side access results. Fig. 9/10 is
a separate TSN-side injected-flow experiment, but shares TSN deadline and queue
parameters. Therefore Fig. 8 should not be finalized until Fig. 5-7 are stable.

## Confirmed

- Fig. 5 traffic model matches the paper shape:
  - Beta uses alpha=3, beta=4.
  - Light/heavy device counts are 10000/50000.
  - Poisson light/heavy means are about 10/50 active devices per subframe.
- Fig. 6/7 should count 5G-side decoded flows at the BS, not E2E/deadline-filtered
  flows. The code now applies deadline filtering later for E2E/Fig. 8 instead.
- Paper Fig. 3 CG mapping was corrected:
  - slot 0 -> CG2
  - slot 1 -> CG3
  - slot 2 -> CG4
  - slot 3 -> CG1

## Current 1-Run Audit After Fixes

Saved package:
`results/fig6_7_audit_fig3_mapping_mcg_window_1run.pkl`

Rendered audit figures:
`figures_fig6_7_upstream_audit/`

Key values from the 1-run diagnostic:

| Scenario | Paper metric | Current | Paper reference |
|---|---:|---:|---:|
| Fig. 6(a) Beta light, GB vs MCG peak | 13.71% | 19.58% | high |
| Fig. 6(a) Beta light, GB vs SCG peak | 18.29% | 23.02% | moderately high |
| Fig. 6(b) Beta heavy, GB vs MCG peak | about >100% | 31.28% | low |
| Fig. 7(a) Poisson light, GB vs MCG overall | 8.68% | 12.31% | high |
| Fig. 7(a) Poisson light, GB vs SCG overall | 12.97% | 8.95% | low |
| Fig. 7(b) Poisson heavy, GB vs MCG overall | 40.13% | 29.61% | low |
| Fig. 7(b) Poisson heavy, GB vs SCG overall | 88.06% | 89.71% | close |

## Remaining Issue

The SCG baseline is now much closer for Poisson heavy, but the MCG baseline and
GB retransmission balance are still not fully aligned across light and heavy
loads. A simple GB capacity increase is not valid: sensitivity testing showed it
quickly destroys the already-correct Poisson-heavy GB-vs-SCG ratio.

Next work should focus on the MCG baseline/GB interaction:

- Verify whether Fig. 6/7 use static MCG configs or a trained/optimized MCG
  configuration.
- Verify the exact reserved CTU capacity implied by Algorithm 1 and Fig. 3,
  without using paper target values as fitted constants.
- Run eval-runs=10 or 30 after the mechanism is stable; 1-run plots are visibly
  noisy and should only be used for debugging.
