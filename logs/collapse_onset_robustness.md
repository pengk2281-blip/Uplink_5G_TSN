# R209-A -- cross-model robustness of the phase-collapse onset

Perturb every modelling choice the onset depends on; measure how far the onset moves.  Reference: measured onset 0.25 (heavy_beta, thr=0.05).

## Part A -- the S1 residual is an exact residue, not noise

`w0(0) - 1/K = sum_p ((-n_p) mod K)/(K N) <= C(K-1)/(K N)`

| N | residue bound | covers observed 0.0043 |
|---|---|---|
| 200 | 0.01125 | True |
| 500 | 0.00450 | True |
| 1000 | 0.00225 | False |
| 4000 | 0.00056 | False |
| 40000 | 0.00006 | False |

observed 0.0043 implies a census of N >= 523.3

## Part B -- the two sweeps

| sweep | law | thr | variants | with onset | phi* min | phi* max | spread | measured ref | ref in range |
|---|---|---|---|---|---|---|---|---|---|
| model_form | heavy_beta | 0.05 | 24 | 18 | 0.2357 | 0.5185 | 0.2828 | 0.25 | True |
| platform | heavy_beta | 0.05 | 18 | 18 | 0.1902 | 0.3226 | 0.1324 | 0.25 | True |
| model_form | heavy_beta | 0.1 | 24 | 18 | 0.3024 | 0.5529 | 0.2505 | 0.2998 | True |
| platform | heavy_beta | 0.1 | 18 | 18 | 0.255 | 0.4234 | 0.1684 | 0.2998 | True |
| model_form | heavy_beta | 0.2 | 24 | 18 | 0.4148 | 0.6217 | 0.2069 | 0.474 | True |
| platform | heavy_beta | 0.2 | 18 | 18 | 0.3564 | 0.5638 | 0.2074 | 0.474 | True |
| model_form | heavy_poisson | 0.05 | 24 | 18 | 0.2353 | 0.5201 | 0.2848 | 0.321 | True |
| platform | heavy_poisson | 0.05 | 18 | 18 | 0.1893 | 0.3204 | 0.1311 | 0.321 | True |
| model_form | heavy_poisson | 0.1 | 24 | 18 | 0.3013 | 0.5543 | 0.253 | 0.3459 | True |
| platform | heavy_poisson | 0.1 | 18 | 18 | 0.2537 | 0.4207 | 0.167 | 0.3459 | True |
| model_form | heavy_poisson | 0.2 | 24 | 18 | 0.414 | 0.6229 | 0.2089 | 0.474 | True |
| platform | heavy_poisson | 0.2 | 18 | 18 | 0.3546 | 0.5606 | 0.206 | 0.474 | True |

### What this means (and what it does not)

- **Plausible-core model-form spread: 0.0376** (0.2353 to 0.2729; both collision statistics x both capped-retry forms x sic in {0, 0.05}; excludes single_attempt and sic=0.10).  This is the honest answer to 'would the onset survive the same model written differently?': the *existence* survives, the *value* moves by about 0.0376.
- **Full model-form spread: 0.2848** (adding the degenerate single-attempt arm and SIC recovery chi=0.10).  The wider figure is driven by those two arms, not by the collision statistics.
- **Platform spread: 0.1324** over K, N_CTU and Lambda.  This is NOT a model artefact -- it is the design sensitivity, i.e. how much the onset moves if the operator picks a different K or the contention pool is provisioned differently.
- Onsets exist in every variant **except `no_cap`**: **True**.
- **`no_cap` kills the collapse entirely**: **True** -- the retransmission cap K_max is a NECESSARY ingredient of the collapse, not an implementation detail.  This is the strongest structural result here: it identifies a cause, it does not fit a number.
- The measured reference sits inside the swept range on every model-form cell: **True**.

### Recommended use in the manuscript

- **Claim**: a collapse onset EXISTS, it is bounded-retry (K_max) driven, and it is located at 0.2381 closed-form / 0.25 measured AT THE PRODUCTION MODEL CONFIGURATION.
- **Do not claim**: that the onset is a model-independent constant.  Under model-form perturbation it moves by ~0.0376, so it should be reported with the model configuration attached.

Generated 2026-09-14T21:01:18.
