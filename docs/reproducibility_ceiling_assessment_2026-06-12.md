# Reproducibility Ceiling Assessment - 2026-06-12

## Summary

Current reproduction quality is close to the ceiling allowed by the paper's
public information, but not fully at that ceiling.

Estimated status:

- Public-information implementation completeness: 90-95%.
- Result alignment against the paper's visible metrics: about 65-75%.
- Overall achievable ceiling without author code or missing parameters:
  about 75-85%.
- Current position relative to that ceiling: about 85-90% of the achievable
  public-information ceiling.

This distinction matters: the code implements most public mechanisms, but
several headline figure values depend on details the paper does not publish.

## Near-Ceiling Areas

These areas are close to the public-information ceiling:

- 5G frame structure and CG mapping from Fig. 3.
- Algorithm 1 GB retransmission logic, with remaining uncertainty around
  effective polling capacity/control overhead.
- Algorithm 2 singleton-CTU SIC path and RB-level interference handling.
- Algorithm 3 AoS gate formula, now using hop-only `T_pre_m`.
- Fig. 5 traffic generation shape and published Beta/Poisson parameters.
- Fig. 8 qualitative behavior after finite TSN gateway injection.
- Fig. 9/10 qualitative AoS/CQF behavior when the gateway AoS distribution is
  made explicit as an assumption.

## Not Yet At Ceiling

These areas may still improve with systematic sensitivity scans:

- Fig. 6/7 Beta heavy peak.
- Fig. 6/7 Poisson light.
- Fig. 6/7 Beta light.
- GB polling capacity per reserved slot.
- Flow-type mix probabilities.
- Whether Fig. 6/7 use static or trained/optimized MCG configurations.

The path-loss eta scan shows eta is not enough by itself, so the next likely
source of improvement is interaction between GB capacity, flow mix, and Beta
peak comparison methodology.

## Publicly Unrecoverable Details

These details cannot be recovered from the paper text alone:

- Numerical value of eta in Eq. (8).
- Exact flow-type probabilities for ES/CL/LA.
- Effective GB polling capacity after signaling/control overhead.
- TSN-only gateway AoS distribution in Fig. 9/10.
- Fig. 10 effective utilization denominator.
- Whether PSFP-discarded flows consume partial metering resources.
- Author-side random seeds and Monte Carlo averaging policy.
- Any trained model checkpoint or exact CMA-PPO hyperparameter realization used
  for plotted results.

## Eta Scan Implication

The 2026-06-12 eta scan used:

```bash
python scan_path_loss_eta.py --etas 1.0-5.0:0.5 --num-subframes 120 --eval-runs 2 --output results/path_loss_eta_scan_120sf_2runs.json
```

Best eta was 1.0 under the scan objective, but it still left Beta heavy peak at
48.00 versus the paper's approximate 100.00. Therefore eta should remain a
documented sensitivity axis, not a default-value fix.

## GB Capacity And Flow-Mix Scan Implication

The 2026-06-12 5G sensitivity scanner now fixes per-target random seeds so
parameter rows compare against the same traffic/channel draws:

```bash
python scan_5g_sensitivity.py --etas 1.0,4.0 --gb-polling-ctus 1-3:1 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1" --num-subframes 80 --eval-runs 1 --seed 42 --output results/5g_sensitivity_scan_80sf.json
```

Best row in this bounded scan:

- eta: 4.0.
- effective GB polling CTUs per reserved slot: 1.
- flow mix: ES=0.2, CL=0.7, LA=0.1.
- Poisson heavy: 27.01 vs target 40.13.
- Beta heavy peak: 43.12 vs target 100.00.
- Poisson light: 8.75 vs target 8.68.
- Beta light peak: 21.21 vs target 13.71.

Increasing effective GB capacity is directionally useful for Beta heavy, but it
also pushes Poisson heavy and light scenarios above their targets. Therefore GB
capacity is a sensitivity axis and partial explanation, not a single
paper-public default fix. This strengthens the interpretation that Fig. 6/7 may
depend on unpublished dynamic configuration, scenario-specific policy, author
seeds, or trained-agent details.

A larger seed-controlled scan was then run in three eta shards:

```bash
python scan_5g_sensitivity.py --etas 1.0 --gb-polling-ctus 1-8:1 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1;0.1/0.8/0.1;0.4/0.5/0.1" --num-subframes 120 --eval-runs 1 --seed 42 --output results/5g_sensitivity_scan_120sf_eta1.json
python scan_5g_sensitivity.py --etas 2.0 --gb-polling-ctus 1-8:1 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1;0.1/0.8/0.1;0.4/0.5/0.1" --num-subframes 120 --eval-runs 1 --seed 42 --output results/5g_sensitivity_scan_120sf_eta2.json
python scan_5g_sensitivity.py --etas 4.0 --gb-polling-ctus 1-8:1 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1;0.1/0.8/0.1;0.4/0.5/0.1" --num-subframes 120 --eval-runs 1 --seed 42 --output results/5g_sensitivity_scan_120sf_eta4.json
```

Best shard results:

- eta=1.0: best GB=1, ES/CL/LA=0.4/0.5/0.1, normalized L1=1.6806.
- eta=2.0: best GB=3, ES/CL/LA=0.3/0.6/0.1, normalized L1=1.6824.
- eta=4.0: best GB=2, ES/CL/LA=0.3/0.6/0.1, normalized L1=1.9647.

Across all shards, no static eta + GB capacity + flow mix combination aligned
the four Fig. 6/7 targets. The closest Beta-heavy matches came from larger GB
capacity, but those rows over-shot Poisson-heavy and light-scenario targets. The
most conservative rows kept light Poisson close, but left Beta-heavy near
40-50% instead of the paper's approximate 100%.

## Did Fig. 6/7 Use CMA-PPO?

The paper wording does not give a fully explicit yes/no answer, but the local
evidence leans toward Fig. 6/7 using the static/procedural GB-enhanced
MCG-GF-NOMA framework rather than a trained CMA-PPO policy:

- The simulation setup first says it displays MCG configuration in the proposed
  GB-enhanced MCG-GF-NOMA framework compared with MCG-GF-NOMA on the 5G side.
- The Fig. 6/7 paragraphs describe the benefit as coming from GB retransmission
  of flows failed in the previous subframe and collision-free GB access.
- Fig. 11/12 are the figures that explicitly evaluate the CMA-PPO-aided
  framework and compare against CMA-DDQN.

However, the same simulation-results preamble also says it finally simulates the
coverage performance of the proposed MCG-GF-NOMA framework aided by CMA-PPO in
light and heavy scenarios. Therefore a trained or optimized CG/GB configuration
for Fig. 6/7 cannot be completely ruled out from wording alone. The paper does
not publish the trained checkpoint, action sequence, or exact per-subframe
configuration used for plotted Fig. 6/7 curves.

Current code state:

- `generate_paper_figures_v2.py` routes Fig. 6/7 through
  `FullSimulationV4.run_5g_side_comparison(...)`, which is the static/procedural
  comparison path.
- `simulation_v4.py` has a separate
  `run_5g_side_comparison_with_agent(...)` path, but the current paper-figure
  generator uses that path only inside training/evaluation logic, not for
  Fig. 6/7 plotting.

Conclusion: treating Fig. 6/7 as static/procedural is the more text-faithful
default. The remaining mismatch should be recorded as possibly requiring
unpublished optimized/dynamic CG-GB realization, but not silently corrected by
switching Fig. 6/7 to a trained-agent path.

An explicit trained-agent diagnostic was run using the four existing model
files under `models/`:

```bash
python probe_agent_fig67.py --num-subframes 80 --eval-runs 1 --seed 42 --output results/agent_fig67_probe_80sf.json
```

Result summary:

- normalized L1: 2.2791.
- Poisson heavy: 25.71 vs target 40.13.
- Beta heavy peak: 34.92 vs target 100.00.
- Poisson light: 4.52 vs target 8.68.
- Beta light peak: 24.54 vs target 13.71.

This existing trained-agent path does not explain the Fig. 6/7 mismatch. It
does not recover the missing Beta-heavy improvement and does not outperform the
best static sensitivity rows. Therefore the remaining dynamic-configuration
hypothesis should be narrowed: if dynamic CG/GB explains the paper figure, it
would require an unpublished trained policy/checkpoint or action realization
different from the currently available models.

## Beta Peak Window Implication

The paper describes the Beta-distribution comparison as being measured "at the
flow peak", but it does not publish the exact extraction rule. The current
public-information default uses the Beta(3,4) theoretical mode near subframe
`0.4 * T_sub` with a symmetric smoothing window. A dedicated diagnostic now
compares theoretical-peak, actual-arrival-peak, maximum-arrival-window, and
diagnostic-only oracle-improvement windows:

```bash
python scan_beta_peak_window.py --window-half-widths 0-10:1 --num-subframes 120 --eval-runs 2 --eta 4.0 --gb-polling-ctus 1 --flow-mix "0.3/0.6/0.1" --seed 42 --output results/beta_peak_window_scan_120sf_2runs_default.json
python scan_beta_peak_window.py --window-half-widths 0-10:1 --num-subframes 120 --eval-runs 2 --eta 1.0 --gb-polling-ctus 1 --flow-mix "0.4/0.5/0.1" --seed 42 --output results/beta_peak_window_scan_120sf_2runs_eta1_beststatic.json
python scan_beta_peak_window.py --window-half-widths 0-10:1 --num-subframes 120 --eval-runs 2 --eta 2.0 --gb-polling-ctus 3 --flow-mix "0.3/0.6/0.1" --seed 42 --output results/beta_peak_window_scan_120sf_2runs_eta2_gb3.json
```

Two-run diagnostic summary:

- Default public-information parameters (`eta=4`, GB polling CTUs=1,
  ES/CL/LA=0.3/0.6/0.1): Beta light can match the paper target under a normal
  actual-peak window (`13.64%` vs `13.71%`), but Beta heavy remains far below
  target (`30.33%` vs `100%`). A diagnostic-only oracle window can exceed
  `100%`, but it selects a later low-arrival subframe and is not a
  paper-faithful default.
- Best static scan row from the previous eta/GB/mix search (`eta=1`, GB=1,
  ES/CL/LA=0.4/0.5/0.1): Beta light again matches (`13.77%` vs `13.71%`), but
  Beta heavy remains low (`49.47%` vs `100%`).
- Strongest Beta-heavy candidate (`eta=2`, GB=3, ES/CL/LA=0.3/0.6/0.1):
  a normal actual-peak window gives `115.20%` for Beta heavy and `14.60%` for
  Beta light. This is the best current explanation of the Beta Fig. 6/7 values,
  but it relies on two unpublished assumptions: eta and effective GB polling
  capacity after control overhead.

Unified four-target rescoring with explicit peak-window modes shows this
candidate is not a global Fig. 6/7 fix:

- Public default (`eta=4`, GB=1, default peak window): normalized L1 `1.4189`;
  Poisson heavy `30.75%` vs `40.13%`, Beta heavy `48.33%` vs `100%`,
  Poisson light `12.32%` vs `8.68%`, Beta light `17.12%` vs `13.71%`.
- Beta-heavy candidate (`eta=2`, GB=3, actual-peak half-width 6):
  normalized L1 `2.0982`; Beta heavy improves to `121.95%`, but Poisson heavy
  over-shoots to `72.73%` and light scenarios also move farther from target.

Interpretation: peak-window choice alone is not a valid default fix for the
Beta-heavy mismatch. The mismatch can be substantially reduced by the
interaction of a lower unpublished eta, larger unpublished effective GB polling
capacity, and a plausible actual-peak window. Because these are not published,
they should remain explicit Beta-heavy diagnostic settings rather than
production defaults or global Fig. 6/7 settings.

## Practical Ceiling Estimate

With only paper-public information:

- A score around 8.4/10 is justified today.
- A score around 8.5/10 may be reachable by adding more documented diagnostics
  and variance estimates, while keeping the paper-public default unchanged.
- A score above 9/10 likely requires author-provided hidden details or code,
  because Fig. 9/10 utilization and gateway AoS are under-specified.

## Recommended Next Work

1. If compute budget allows, rerun the top 5 rows with `eval-runs=2` or more
   to estimate Monte Carlo variance, not to select a fitted default.
2. Do not switch Fig. 6/7 defaults to the current trained-agent path; current
   agent checkpoints do not improve the four-target alignment.
3. Keep the `eta=2`, GB polling CTUs=3, actual-peak-window combination as a
   documented Beta-heavy diagnostic candidate, not as a paper-public default or
   a global Fig. 6/7 profile.
4. Keep all non-paper parameters in result metadata and docs.
