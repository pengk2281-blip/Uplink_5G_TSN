# Reproduction Workflow - 2026-06-12

This workflow keeps the reproduction evidence ordered by confidence:

1. Paper-confirmed mechanisms.
2. Reasonable implementation assumptions.
3. Unpublished parameters or fitted sensitivities.

The goal is to keep improving alignment while making every non-public choice
visible.

## Baseline Verification

Run these before claiming a reproduction change is valid:

```powershell
python -m unittest tests.test_paper_assumptions
python -m py_compile generate_paper_figures_v2.py simulation_v4.py mcg_gf_noma_v3.py system_model_v3.py scan_path_loss_eta.py scan_5g_sensitivity.py scan_beta_peak_window.py probe_agent_fig67.py tests/test_paper_assumptions.py reproduction/__init__.py reproduction/assumptions.py reproduction/grids.py reproduction/scoring.py reproduction/fig67.py reproduction/results.py
```

## Fig. 6/7 Public-Information Path

Use the main figure entrypoint for paper-style simulation/plot generation:

```powershell
python generate_paper_figures_v2.py --mode all --figures 6-7 --skip-training --num-subframes 200 --eval-runs 2 --results-dir results --results-file paper_fig67_current.pkl --output-dir figures_fig67_current
```

The public paper text determines the frame structure, traffic equations, CTU
budget, deadlines, and Algorithm 1/2/3 formulas. Do not change defaults only
because a scan improves a target figure unless the assumption is documented.

## Fig. 6 Beta-Heavy / Ceiling-Candidate Track

After eta, GB-capacity, flow-mix, agent-path, and Beta peak-window diagnostics,
the strongest Beta-heavy non-default candidate is available as an explicit
profile. `ceiling_candidate` is the preferred name; `beta_peak_candidate`
remains as a backward-compatible alias for historical commands:

Before interpreting isolated scans, run the side-by-side profile comparison:

```powershell
python compare_fig67_profiles.py --profiles paper_public,ceiling_candidate --num-subframes 120 --eval-runs 2 --seed 42 --output results/fig67_profile_comparison.json
```

This report ranks profiles with the same unified Fig. 6/7 scoring path and
keeps `paper_public` separate from the diagnostic `ceiling_candidate` track.
It uses the same base seed for each profile, while the Fig. 6/7 runner applies
the existing per-case seed offsets internally. Use it as the first-pass evidence
for public-ceiling claims. The diagnostic track uses the documented
`actual_peak` rule with peak-window half-width `6`; the paper-public track keeps
the default theoretical peak-window setting.

The report also includes secondary GB-vs-SCG diagnostics from the paper text.
These values are not part of the primary ranking, but they help locate the
remaining mismatch. Current evidence shows `paper_public` is already close to
the paper's GB-vs-SCG heavy-load values, so the largest residual Fig. 6/7 gap is
more likely tied to the MCG no-GB baseline than to a missing global GB boost.

Optional paired-randomness diagnostic:

```powershell
python compare_fig67_profiles.py --profiles paper_public,ceiling_candidate --num-subframes 120 --eval-runs 2 --seed 42 --paired-framework-randomness --output results/fig67_profile_comparison_120sf_2runs_paired_rng.json
```

This starts each framework from the same access/channel RNG state within each
subframe. It is useful for checking whether random CTU/channel samples are
masking the GB-vs-MCG comparison, but it is not the default paper-public path.
In the current 120-subframe, 2-run diagnostic, paired randomness worsens the
paper-public normalized L1 score from `1.4189` to `2.1265`, so it should remain
a diagnostic switch rather than a replacement for the default report.

```powershell
python generate_paper_figures_v2.py --mode all --figures 6 --skip-training --num-subframes 200 --eval-runs 2 --fig67-assumption-profile ceiling_candidate --results-dir results --results-file paper_fig6_ceiling_candidate.pkl --output-dir figures_fig6_ceiling_candidate
```

This profile sets `eta=2`, effective GB polling CTUs per reserved slot to `3`,
and ES/CL/LA probabilities to `0.3/0.6/0.1`. It is a validated sensitivity
candidate, not the paper-public default. The result metadata records
`paper_public_default=false` and lists the unpublished assumptions.

Do not use it for `--figures 6-7` or Fig. 7. Unified scoring shows it improves
the Beta-heavy peak but over-shoots the Poisson-heavy target.

## Eta Sensitivity

Eta is not published in the paper's simulation table. Scan it explicitly:

```powershell
python scan_path_loss_eta.py --etas 1.0-5.0:0.5 --num-subframes 120 --eval-runs 2 --output results/path_loss_eta_scan_120sf_2runs.json
```

Current evidence: eta changes Fig. 6/7 alignment, but no eta value alone aligns
Poisson heavy, Beta heavy, Poisson light, and Beta light at the same time.

## GB Capacity And Flow-Mix Sensitivity

The next public-information-adjacent uncertainty is effective GB polling
capacity after control overhead and the ES/CL/LA flow-type mix. The paper states
that closed-loop control is the main aperiodic traffic type, but does not publish
exact probabilities.

Small smoke scan:

```powershell
python scan_5g_sensitivity.py --etas 4.0 --gb-polling-ctus 1-3:1 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1" --num-subframes 40 --eval-runs 1 --seed 42 --output results/5g_sensitivity_smoke.json
```

Larger scan once the smoke scan passes:

```powershell
python scan_5g_sensitivity.py --etas 1.0,2.0,4.0 --gb-polling-ctus 1-8:1 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1;0.1/0.8/0.1;0.4/0.5/0.1" --num-subframes 120 --eval-runs 1 --seed 42 --output results/5g_sensitivity_scan_120sf.json
```

Interpretation rule: scan winners are evidence about plausible hidden settings,
not automatic defaults.

Unified four-target comparison with explicit peak-window scoring:

```powershell
python scan_5g_sensitivity.py --etas 4.0 --gb-polling-ctus 1 --flow-mixes "0.3/0.6/0.1" --num-subframes 120 --eval-runs 2 --seed 42 --peak-window-mode default --output results/5g_sensitivity_fig67_public_default_peak_120sf_2runs.json
python scan_5g_sensitivity.py --etas 2.0 --gb-polling-ctus 3 --flow-mixes "0.3/0.6/0.1" --num-subframes 120 --eval-runs 2 --seed 42 --peak-window-mode actual_peak --peak-window-half-width 6 --output results/5g_sensitivity_fig67_beta_peak_candidate_actual_peak_120sf_2runs.json
```

Current evidence: the candidate reduces Beta-heavy error but worsens Poisson
heavy and light errors, so it is not a global Fig. 6/7 default.

The sensitivity scan JSON now includes a `metadata` block from
`reproduction.results`. Use that block to verify whether a result came from the
paper-public track or a non-public sensitivity candidate.

## Beta Peak-Window Sensitivity

The paper's Beta Fig. 6/7 statements refer to performance "at the flow peak",
but do not define whether that means the theoretical Beta mode, the actual
maximum-arrival subframe, a smoothed maximum-arrival window, or a plotted local
maximum. Keep this as an explicit diagnostic:

```powershell
python scan_beta_peak_window.py --window-half-widths 0-10:1 --num-subframes 120 --eval-runs 2 --eta 4.0 --gb-polling-ctus 1 --flow-mix "0.3/0.6/0.1" --seed 42 --output results/beta_peak_window_scan_120sf_2runs_default.json
python scan_beta_peak_window.py --window-half-widths 0-10:1 --num-subframes 120 --eval-runs 2 --eta 2.0 --gb-polling-ctus 3 --flow-mix "0.3/0.6/0.1" --seed 42 --output results/beta_peak_window_scan_120sf_2runs_eta2_gb3.json
```

Interpretation rule: `oracle_max_improvement_*` rows are an upper-bound
diagnostic only. A plausible peak-window rule can be used to explain mismatch,
but only if the non-paper assumptions are listed beside the result.

## Trained-Agent Fig. 6/7 Diagnostic

Use this only to test whether current CMA-PPO checkpoints can explain the
remaining Fig. 6/7 mismatch. It is not the paper-public default path:

```powershell
python probe_agent_fig67.py --num-subframes 80 --eval-runs 1 --seed 42 --output results/agent_fig67_probe_80sf.json
```

Current evidence: the existing `models/cmappo_*` checkpoints do not close the
Beta-heavy gap and should not replace the static Fig. 6/7 entrypoint.

## CMA-PPO Paper-Faithful Audit

Before retraining CMA-PPO for Fig. 11/12 or using dynamic configuration as an
explanation for Fig. 6/7, audit the paper action and reward interpretation:

```powershell
python tools/diagnostics/diagnose_cmappo_dynamic_constraints.py --num-subframes 40 --eval-runs 1 --seed 42 --output results/cmappo_dynamic_constraint_diagnostic_smoke.json
```

This diagnostic evaluates legal fixed action sets through the CMA-PPO evaluation
path with `paper_dynamic_repetition` projection. It does not change the
paper-public Fig. 6/7 default and does not train a model.

For paper-faithful Fig. 11/12 training experiments, make both non-default choices
explicit:

```powershell
python generate_paper_figures_v2.py --mode all --figures 11-12 --cmappo-reward-mode paper_e2e_deadline --cmappo-action-projection-mode paper_dynamic_repetition
```

Interpretation rule: `paper_e2e_deadline` follows the paper's reward definition
more closely, while `fiveg_deadline` preserves the historical engineering mode
that removes TSN bottleneck noise from the training signal. Report the reward
mode and action projection mode beside any Fig. 11/12 or dynamic Fig. 6/7 claim.

## Fig. 9/10 Under-Specified Areas

Fig. 9/10 depend on details not fully published:

- Gateway AoS distribution.
- Effective utilization denominator.
- Whether PSFP-discarded flows consume partial metering resources.

`stratified_frame` is the conservative default gateway-AoS assumption.  For
Fig. 10(c) diagnostics, `stratified_with_tail` keeps the same stratified core
but decouples AoS from the linear `flow_id` pattern and adds a tiny deterministic
closed-loop high-AoS tail.  This is not a paper-published parameter; it is a
reasonable sensitivity assumption for the paper's statement that 5G-side latency
is uncertain and that CQF can inject flows later found to exceed the deadline.
Use it only with explicit metadata when evaluating whether the CQF red curve
should start slightly below the AoS-enhanced blue curve.

Use explicit Fig. 9/10 assumption profiles and record them in result metadata:

```powershell
python generate_paper_figures_v2.py --mode all --figures 9-10 --skip-training --num-subframes 200 --tsn-trials 1 --seed 42 --injection-counts 60000 --fig910-assumption-profile fig910_public --results-dir results --results-file paper_fig910_stratified_endpoint.pkl --output-dir figures_fig910_stratified_endpoint
python generate_paper_figures_v2.py --mode simulate --figures 9-10 --skip-training --num-subframes 1000 --tsn-trials 2 --seed 42 --injection-counts 5000,60000 --fig910-assumption-profile fig910_aos_tail_candidate --results-dir results --results-file fig910_aos_tail_probe.pkl --output-dir figures_aos_tail_probe
```

`--utilization-mode` and `--gateway-aos-model` remain available as explicit
overrides for sensitivity audits, but profile defaults should be preferred for
paper-facing packages.

## Updating The Ceiling Assessment

After each meaningful scan:

1. Add the command and result summary to a `docs/*audit*.md` file or update
   `docs/reproducibility_ceiling_assessment_2026-06-12.md`.
2. State whether the result is paper-confirmed, a reasonable assumption, or an
   unpublished/fitted sensitivity.
3. Keep the default simulator unchanged unless there is paper evidence or a
   documented project decision.
