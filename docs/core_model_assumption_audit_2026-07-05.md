# Core Model Assumption Audit - 2026-07-05

Scope: review current core-model changes that affect the paper-facing
reproduction path, especially Fig. 6/7 and downstream Fig. 8.

## Classification

| Item | File | Classification | Rationale |
| --- | --- | --- | --- |
| GF/GB latency `T_wait` minimum of 1 slot inside CTU window | `mcg_gf_noma_v3.py` | Paper-confirmed fix | Paper Eq.(4) defines `T_wait=1` when the generation time is within the CTU part of the subframe. The previous `0`-slot interpretation under-counted Eq.(3)/(5) latency. |
| GB result latency uses Eq.(4) `T_wait` | `mcg_gf_noma_v3.py` | Paper-confirmed fix | Eq.(5) reuses `T_wait`, so the same Eq.(4) rule should apply to GB-stage latency reporting. |
| GB failure filter = `all` | `system_model_v3.py` | Explicit interpretation choice | Algorithm 1 and the subframe description say GB retransmits flows that are "not successfully transmitted"; Fig.8 discussion emphasizes collision as the dominant reason. Current mainline keeps `all`, but result metadata now records this choice. |
| Noise power = `-132 dBm` used directly | `system_model_v3.py` | Explicit interpretation choice | Table III reports `N0=-132 dBm`, while Eq.(9) writes `B_RB*N0` and describes `N0` as a PSD. Current mainline treats `-132 dBm` as effective RB noise power and records the interpretation in metadata. |
| Path-loss exponent default in `SystemParameters` | `system_model_v3.py` | Non-paper default risk, but profile-overridden | Fig.6/7 paper-facing paths use `fig67_assumption_profile` and override eta. The bare `SystemParameters` default should not be used as evidence for paper-public Fig.6/7 reproduction. |

## Metadata Change

`reproduction.assumptions.fig67_profile_metadata()` now carries two
paper-facing core interpretation fields for all Fig.6/7 profiles:

- `gb_failure_filter = "all"`
- `noise_power_dbm = -132.0`

`reproduction.results.build_result_metadata()` copies these fields, plus
`interpretation_choices` and `core_model_evidence`, into result JSON metadata.
This keeps the simulator behavior unchanged while making the reproduction
record explicit.

## Reproduction Guidance

For paper-facing Fig.6/7 results, use the profile path rather than raw
`SystemParameters` defaults:

```powershell
python generate_paper_figures_v2.py --figures 6-7 --fig67-assumption-profile paper_public
```

Use `gb_failure_filter="collision_only"` only as a diagnostic sensitivity check
for the Fig.8 wording that attributes gains to collisions. Do not treat it as
the paper-public default unless future paper evidence contradicts Algorithm 1's
"not successfully transmitted" wording.

## Next Work

The next cleanup should remove or narrow the stale inline Fig.6/7 fallback in
`generate_paper_figures_v2.py`, because `reproduction.assumptions` is now the
authoritative profile source. Keeping a duplicate fallback increases the risk
that result metadata diverges from the audited assumptions.
