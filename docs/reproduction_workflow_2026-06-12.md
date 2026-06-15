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

## Fig. 9/10 Under-Specified Areas

Fig. 9/10 depend on details not fully published:

- Gateway AoS distribution.
- Effective utilization denominator.
- Whether PSFP-discarded flows consume partial metering resources.

Use explicit command-line options and record them in result metadata:

```powershell
python generate_paper_figures_v2.py --mode all --figures 9-10 --skip-training --num-subframes 200 --tsn-trials 1 --seed 42 --injection-counts 60000 --gateway-aos-model stratified_frame --results-dir results --results-file paper_fig910_stratified_endpoint.pkl --output-dir figures_fig910_stratified_endpoint
```

## Updating The Ceiling Assessment

After each meaningful scan:

1. Add the command and result summary to a `docs/*audit*.md` file or update
   `docs/reproducibility_ceiling_assessment_2026-06-12.md`.
2. State whether the result is paper-confirmed, a reasonable assumption, or an
   unpublished/fitted sensitivity.
3. Keep the default simulator unchanged unless there is paper evidence or a
   documented project decision.
