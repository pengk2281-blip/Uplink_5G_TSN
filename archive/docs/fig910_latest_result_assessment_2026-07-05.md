# Fig. 9/10 Latest Result Assessment (2026-07-05)

## Source Packages

- Latest full package: `results/paper_figures_results.pkl`
  - Generated: `results/paper_figures_results.json` at `2026-07-04T19:12:57`
  - Figures: `figures/`
  - Plot metadata: `fig10_utilization_mode=forwarding_only`,
    `gateway_aos_model=stratified_frame`
  - Replotted without rerunning simulation:
    `figures_latest_queue_occupied/`, with `fig10_utilization_mode=queue_occupied`
- Fig. 10(c) AoS-tail candidate package:
  - `results/paper_figures_results_aos_tail.pkl`
  - Figures: `figures_aos_tail/`
  - Plot metadata: `fig10_utilization_mode=queue_occupied`,
    `gateway_aos_model=stratified_with_tail`

## Paper Constraints

Paper-confirmed constraints used for this assessment:

- Fig. 9(a): in closed-loop control and level alarm, AoS-enhanced CQF and CQF
  transmit nearly the same flow numbers.
- Fig. 9(b): in emergency stop and closed-loop control, AoS-enhanced CQF
  improves successfully transmitted flows by 82.22% under Beta and 70.29% under
  Poisson as injected flow number increases.
- Fig. 10(a): CL+LA average latencies are nearly identical.
- Fig. 10(b): ES+CL AoS-enhanced CQF decreases transmission latency compared
  with CQF.
- Fig. 10(c): CL+LA effective utilization rates of forwarding resources are
  almost the same.
- Fig. 10(d): ES+CL effective utilization improves by up to 50%.

Unpublished details that remain assumptions:

- Gateway AoS distribution for Fig. 9/10.
- Exact effective utilization denominator.
- Exact ES/CL/LA mix in TSN-only injected-flow experiments.

## Latest Full Package: `stratified_frame`

Endpoint at 60,000 injected TSN-side flows, using `queue_occupied` for the
Fig. 10 utilization comparison:

| Scenario | Dist. | Success Improvement | CQF Util. | AoS Util. | Util. Gap | CQF Lat. | AoS Lat. | Lat. Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL+LA | Beta | 0.75% | 98.374% | 99.210% | +0.835pp | 764.7us | 765.8us | -0.14% |
| CL+LA | Poisson | 0.79% | 98.236% | 99.123% | +0.887pp | 800.3us | 801.1us | -0.10% |
| ES+CL | Beta | 69.87% | 50.667% | 90.542% | +39.875pp | 621.3us | 621.6us | -0.04% |
| ES+CL | Poisson | 93.61% | 48.206% | 93.198% | +44.992pp | 666.4us | 622.3us | +6.62% |

Interpretation:

- Fig. 9(a), Fig. 10(a), and Fig. 10(c) are qualitatively aligned: CL+LA
  remains nearly identical, with sub-1pp utilization gaps at high load.
- Fig. 10(d) is qualitatively aligned: ES+CL utilization improves by roughly
  40-45pp, close to the paper's "up to 50%" statement.
- Fig. 9(b) is mixed: Beta improvement is below the paper's 82.22% target
  (`69.87%`), while Poisson overshoots the paper's 70.29% target (`93.61%`).
- Fig. 10(b) is mixed: Poisson shows a clear AoS latency reduction, but Beta
  is nearly unchanged.
- Fig. 10(c) still differs from the original visual cue noted during review:
  under `stratified_frame`, the low-load CQF red line starts exactly on the
  AoS line rather than slightly below it.

## AoS-Tail Candidate: `stratified_with_tail`

Endpoint at 60,000 injected TSN-side flows:

| Scenario | Dist. | Success Improvement | CQF Util. | AoS Util. | Util. Gap | CQF Lat. | AoS Lat. | Lat. Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL+LA | Beta | 1.01% | 98.089% | 99.187% | +1.098pp | 765.3us | 766.3us | -0.12% |
| CL+LA | Poisson | 1.08% | 97.956% | 99.098% | +1.141pp | 800.5us | 801.0us | -0.06% |
| ES+CL | Beta | 70.23% | 50.470% | 90.333% | +39.863pp | 621.4us | 620.5us | +0.15% |
| ES+CL | Poisson | 94.05% | 48.039% | 93.114% | +45.074pp | 665.9us | 621.3us | +6.69% |

Additional Fig. 10(c) low-load behavior:

- CL+LA Beta at 5,000 flows: CQF `99.755%`, AoS `99.927%`, gap `+0.173pp`.
- CL+LA Poisson at 5,000 flows: CQF `99.755%`, AoS `99.927%`, gap `+0.173pp`.

Interpretation:

- `stratified_with_tail` better matches the visual feature that CQF starts
  slightly below AoS in Fig. 10(c).
- It preserves the main qualitative behavior of the latest full package.
- It should remain an explicit Fig. 9/10 assumption candidate, not the
  paper-public default, because the paper does not publish the gateway AoS
  distribution.

## Current Fidelity Assessment

Public-paper reproducibility for Fig. 9/10 is high on qualitative claims but
still limited by unpublished simulator details.

Strongly aligned:

- TSN Beta distribution uses the published `alpha=3, beta=4`.
- CL+LA success and latency behavior are nearly identical across CQF and
  AoS-enhanced CQF.
- CL+LA utilization is almost the same under the `queue_occupied` denominator.
- ES+CL utilization shows a large AoS gain close to the paper's "up to 50%"
  statement.

Residual gaps:

- ES+CL Fig. 9(b) cannot match both published improvements simultaneously:
  Beta remains low by about 12pp, while Poisson overshoots by about 23pp.
- ES+CL Fig. 10(b) Beta latency reduction is weak.
- Fig. 10(c)'s low-load visual separation requires the unpublished AoS-tail
  assumption.

## Implemented Next Step

Do not tune individual curves further.  The paper-faithful improvement is to
use explicit Fig. 9/10 assumption profiles:

- `fig910_public`: `stratified_frame`, `queue_occupied`, paper-published
  Beta(3,4), and explicit record that gateway AoS distribution is unpublished.
- `fig910_aos_tail_candidate`: `stratified_with_tail`, `queue_occupied`,
  marked as a reasonable sensitivity assumption for the Fig. 10(c) low-load
  visual separation.

The CLI now exposes `--fig910-assumption-profile`, and result/plot metadata
record the selected profile.  This keeps the reproduction honest: the default
remains paper-public, while the candidate documents the maximum fidelity
reachable with a clearly stated unpublished assumption.
