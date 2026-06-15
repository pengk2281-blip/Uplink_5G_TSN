# Reproduction Quality Audit - 2026-06-11

This note records the latest reproduction-quality pass for Fig. 6/7 and
Fig. 9/10. The fixes follow this priority order:

1. Paper-confirmed mechanisms.
2. Explicit and reasonable assumptions.
3. Unpublished parameters, recorded as sensitivity models.

## Paper-Confirmed Fixes

### Fig. 6/7 Counting Metric

The paper labels Fig. 6 and Fig. 7 as successful transmissions "in 5G side".
The default metric is therefore restored to BS decoded flows. A separate
diagnostic metric, `deadline_satisfied`, remains available through
`fig67_success_count(...)`.

Why this matters:

- Fig. 6/7 evaluate 5G-side access schemes.
- Fig. 8 is the first figure that explicitly evaluates the 5G-TSN network.
- Mixing the Fig. 8 deadline/E2E metric into Fig. 6/7 changes the comparison
  surface and can make the SCG baseline move for the wrong reason.

Regression coverage:

- `tests/test_paper_assumptions.py::test_fig67_default_counts_bs_decoded_flows_not_deadline_filtered`

### Algorithm 3 AoS Gate

Algorithm 3 uses `g_m(t) * t_slot + T_pre_m <= T_D_m`, where `T_pre_m` is the
hop-only theoretical TSN latency from Eq. (12). The AoS gate now uses
`paper_aos_gate_allows(...)`; CQF gate-alignment jitter remains part of the
measured Fig. 10 latency, not the Algorithm 3 admission rule.

Regression coverage:

- `tests/test_paper_assumptions.py::test_paper_aos_gate_uses_hop_only_tpre_without_cqf_alignment_margin`

## Reasonable Assumptions

### Gateway AoS Distribution

The paper defines gateway AoS as the 5G-side latency already spent by a flow,
but it does not publish the Fig. 9/10 AoS distribution. The implementation now
exposes this as an explicit model:

- `stratified_frame` (default for Fig. 9/10): gateway AoS spans one 5G subframe
  using deterministic stratified samples. This exposes near-deadline emergency
  flows and recovers the paper's AoS-over-CQF trend in ES+CL.
- `feasible_budget`: conservative audit mode that only generates flows still
  feasible at gateway arrival. This mode proves that AoS and CQF become
  identical when no expired/near-expired gateway flows exist.

CLI:

```bash
python generate_paper_figures_v2.py --figures 9-10 --gateway-aos-model stratified_frame
python generate_paper_figures_v2.py --figures 9-10 --gateway-aos-model feasible_budget
```

Regression coverage:

- `tests/test_paper_assumptions.py::test_stratified_frame_gateway_aos_can_expose_expired_emergency_flows`

### Injection Count Probes

Full Fig. 9/10 curves are expensive because they run all injected-flow counts
for two flow mixes, two distributions, and two schedulers. The script now
supports focused probes:

```bash
python generate_paper_figures_v2.py --figures 9-10 --injection-counts 60000
python generate_paper_figures_v2.py --figures 9-10 --injection-counts 5000-60000:5000
```

Regression coverage:

- `tests/test_paper_assumptions.py::test_parse_injection_counts_accepts_csv_and_ranges`

## Latest Verification

Commands run:

```bash
python -m unittest tests.test_paper_assumptions
python -m py_compile generate_paper_figures_v2.py simulation_v4.py mcg_gf_noma_v3.py system_model_v3.py tests/test_paper_assumptions.py
python generate_paper_figures_v2.py --mode all --figures 9-10 --skip-training --num-subframes 200 --tsn-trials 1 --seed 42 --injection-counts 60000 --gateway-aos-model stratified_frame --results-dir results --results-file paper_fig910_stratified_endpoint.pkl --output-dir figures_fig910_stratified_endpoint
```

Endpoint result, 60000 injected flows, 200 subframes, 1 TSN trial:

| Scenario | Distribution | CQF success | AoS+CQF success | Improvement | CQF util | AoS+CQF util |
|---|---:|---:|---:|---:|---:|---:|
| CL+LA | Beta | 4207 | 4207 | 0.00% | 100.00% | 100.00% |
| CL+LA | Poisson | 4800 | 4800 | 0.00% | 100.00% | 100.00% |
| ES+CL | Beta | 2711 | 3734 | 37.74% | 64.35% | 90.13% |
| ES+CL | Poisson | 3115 | 4303 | 38.14% | 64.90% | 89.65% |

Interpretation:

- CL+LA remains nearly identical, matching the qualitative paper statement.
- ES+CL now shows the expected AoS advantage, but the endpoint improvement is
  still lower than the paper's 82.22%/70.29%.

## Unpublished or Still-Uncertain Paper Details

These details are not recoverable from the paper text and should remain
explicit assumptions or sensitivity parameters:

- Fig. 9/10 gateway AoS initial distribution.
- ES/CL/LA proportions in TSN-only injected-flow experiments.
- Whether AoS-enhanced PSFP reorders admitted flows by deadline or only gates
  and discards non-compliant flows. The paper text supports gating/discarding;
  it does not define an admitted-flow priority ordering.
- Effective utilization-rate denominator in Fig. 10.
- Whether PSFP-discarded flows consume partial metering/policing resources.
- Detailed CQF gate-alignment and gateway pending-queue dynamics.

## Next Hypotheses To Test

The current residual gap in ES+CL likely requires one of these unpublished
models:

- A tighter ES gateway AoS distribution than one uniform subframe.
- A TSN-only ES/CL mix with a larger ES share than the current 70/30.
- A type-aware PSFP partial-metering cost, rather than one global alpha.
- A documented admitted-flow ordering rule, if found in supplementary material
  or author code.

These should be tested as named sensitivity modes, not hidden default constants.
