# R212 -- does the onset law predict, or only fit?

Model: the R196 closed form with **zero fitted constants** (`K=4, N_CTU=16, K_max=3`, one measured input `Lambda`).  It was
previously compared at only three thresholds.  Here the whole curve is
predicted and split into replication points (thr in {0.05, 0.10, 0.20})
and **held-out** points (never compared before).

## gb domain (the domain the model actually models)

| law | thr | predicted | measured | abs err | held out |
|---|---|---|---|---|---|
| heavy_beta | 0.20 | 0.4244 | 0.3646 | 0.0598 | False |
| heavy_beta | 0.15 | 0.3685 | 0.3023 | 0.0663 | True |
| heavy_beta | 0.25 | 0.4770 | 0.4270 | 0.0499 | True |
| heavy_beta | 0.30 | 0.5271 | 0.4894 | 0.0377 | True |
| heavy_beta | 0.35 | 0.5757 | 0.5488 | 0.0269 | True |
| heavy_beta | 0.40 | 0.6231 | 0.6075 | 0.0155 | True |
| heavy_beta | 0.45 | 0.6697 | 0.6663 | 0.0034 | True |
| heavy_beta | 0.50 | 0.7158 | 0.7251 | 0.0093 | True |
| heavy_beta | 0.55 | 0.7616 | 0.7739 | 0.0124 | True |
| heavy_beta | 0.60 | 0.8072 | 0.8155 | 0.0083 | True |
| heavy_beta | 0.65 | 0.8529 | 0.8570 | 0.0042 | True |
| heavy_beta | 0.70 | 0.8986 | 0.8986 | 0.0000 | True |
| heavy_beta | 0.75 | 0.9447 | 0.9402 | 0.0045 | True |
| heavy_beta | 0.80 | 0.9910 | 0.9817 | 0.0093 | True |
| heavy_poisson | 0.10 | 0.3064 | 0.2553 | 0.0511 | False |
| heavy_poisson | 0.20 | 0.4225 | 0.3984 | 0.0241 | False |
| heavy_poisson | 0.15 | 0.3669 | 0.3268 | 0.0401 | True |
| heavy_poisson | 0.25 | 0.4747 | 0.4699 | 0.0048 | True |
| heavy_poisson | 0.30 | 0.5247 | 0.5316 | 0.0069 | True |
| heavy_poisson | 0.35 | 0.5731 | 0.5861 | 0.0130 | True |
| heavy_poisson | 0.40 | 0.6203 | 0.6406 | 0.0203 | True |
| heavy_poisson | 0.45 | 0.6668 | 0.6951 | 0.0283 | True |
| heavy_poisson | 0.50 | 0.7128 | 0.7496 | 0.0368 | True |
| heavy_poisson | 0.55 | 0.7584 | 0.7878 | 0.0294 | True |
| heavy_poisson | 0.60 | 0.8040 | 0.8260 | 0.0220 | True |
| heavy_poisson | 0.65 | 0.8496 | 0.8641 | 0.0145 | True |
| heavy_poisson | 0.70 | 0.8953 | 0.9022 | 0.0069 | True |
| heavy_poisson | 0.75 | 0.9413 | 0.9404 | 0.0009 | True |
| heavy_poisson | 0.80 | 0.9876 | 0.9785 | 0.0091 | True |

## Verdicts

- replication points: **3**, held-out: **26**
- max abs error, replication: **0.0598**
- max abs error, **held out: 0.0663** (median 0.013)
- every held-out point within 0.10: **True**; within 0.05: **False**
- prediction monotone in thr on both laws: **False**

## What this does and does not establish

- **Does**: the same constants predict the onset at thresholds never
  compared before, on BOTH traffic laws, so the agreement is not a
  three-point coincidence.  A zero-parameter model cannot overfit, so
  this is the strongest form the evidence can take without external
  data.
- **Does not**: the held-out thresholds are interpolated from the same
  measured curves, so they are new COMPARISON points rather than new
  EXPERIMENTS.  A genuinely external test still needs L3/L4.

Generated 2026-09-14T21:58:33.
