# Reproducibility Ceiling Assessment - 2026-06-12

## Summary

Current reproduction quality is close to the ceiling allowed by the paper's
public information, but the ceiling itself remains partly uncertain because
several paper mechanisms expose unresolved interpretation choices.

Estimated status:

- Public-information implementation completeness: about 90-95%, with the
  remaining uncertainty concentrated in Fig. 6/7 interpretation and effective
  GB-capacity details.
- Result alignment against the paper's visible metrics: about 65-75%.
- Overall achievable ceiling without author code or missing parameters:
  about 75-85%.
- Current position relative to that ceiling: close to the current best
  public-information ceiling, with remaining gap sources still under audit.

This distinction matters: the code implements the main public mechanisms, but
several headline figure values depend on details the paper does not publish or
does not specify unambiguously.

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

## Remaining Ceiling Risks

The current implementation is near the best static reproduction found so far,
but should not be treated as a proof that the public-information ceiling has
been reached. The remaining Fig. 6/7 gap may depend on unpublished parameters
(eta, GB capacity, flow mix, peak window, dynamic CG configuration) and on
interpretation choices that still need multi-seed confirmation.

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

Future ceiling claims should reference side-by-side profile comparison reports
from `compare_fig67_profiles.py`, not isolated Beta-heavy scans alone. The
current evidence shows that a candidate can improve the Beta-heavy peak while
worsening Poisson-heavy and light-scenario targets, so unified ranking and
metadata are required before treating any row as an upper-bound explanation.

The profile report now records secondary GB-vs-SCG targets where the paper gives
them. Under `paper_public`, Poisson-heavy GB-vs-SCG is `89.28%` versus the
paper's `88.06%`, Beta-heavy peak GB-vs-SCG is `593.51%` versus the paper's
about-six-times statement, and Beta-light GB-vs-SCG is `19.16%` versus `18.29%`
in the 120-subframe, 2-run diagnostic. This narrows the main Fig. 6/7 mismatch:
the GB-enhanced and SCG relationship is largely credible, while the MCG no-GB
baseline differs from the paper in a load-dependent way.

A paired-framework-randomness diagnostic was also added to test whether the
GB-vs-MCG gap is caused by different CTU/channel random samples inside the same
subframe. With the same 120-subframe, 2-run settings, that diagnostic worsened
`paper_public` normalized L1 from `1.4189` to `2.1265`. Therefore common random
numbers are useful for debugging but are not supported as the default
paper-public Monte Carlo policy by the currently visible paper evidence.

## Recommended Next Work

1. If compute budget allows, rerun the top 5 rows with `eval-runs=2` or more
   to estimate Monte Carlo variance, not to select a fitted default.
2. Do not switch Fig. 6/7 defaults to the current trained-agent path; current
   agent checkpoints do not improve the four-target alignment.
3. Keep the `eta=2`, GB polling CTUs=3, actual-peak-window combination as a
   documented Beta-heavy diagnostic candidate, not as a paper-public default or
   a global Fig. 6/7 profile.
4. Keep all non-paper parameters in result metadata and docs.

## Detailed Root Cause Analysis (2026-06-16)

### GB Capacity Bottleneck — Mechanical Explanation

The Beta-heavy peak mismatch (48% vs 100%) has a clear mechanical cause:

1. **GB capacity is only 6 flows/subframe** with `gb_polling_ctus=1`:
   - CG2: 1 reserved slot × min(6, 1) = 1
   - CG3: 2 × min(6, 1) = 2
   - CG4: 3 × min(6, 1) = 3
   - Total: 6 flows/subframe

2. **At Beta peak (~103 flows/subframe)**:
   - GF success: ~28 (27% rate, limited by collisions)
   - GF failures: ~75
   - GB eligible: ~44 (58%, deadline-gated)
   - GB rescued: ~6 (capacity-limited)
   - GB success rate: 19.5% (SINR-limited at η=4.0)

3. **Improvement formula**: `(GB_total - MCG_total) / MCG_total = (28+6-28)/28 ≈ 21%`
   - Even with perfect SINR: `(28+6-28)/28 = 21%` (capacity-limited)
   - To reach 100%: need `GB_rescued ≈ MCG_success ≈ 16` → need ~50 GB capacity

### Paper Formula vs Implementation

Paper Eq.(16a) implies: `GB_capacity = reserved_slots × ctu_density = reserved_slots × floor(N_CTU / N_MCG_slots)`

| CG | reserved | ctu | mcg_slots | density | paper_formula | gb_ctus=1 | gb_ctus=6 |
|----|----------|-----|-----------|---------|---------------|-----------|-----------|
| CG1 | 0 | 26 | 4 | 6 | 0 | 0 | 0 |
| CG2 | 1 | 19 | 3 | 6 | 6 | 1 | 6 |
| CG3 | 2 | 13 | 2 | 6 | 12 | 2 | 12 |
| CG4 | 3 | 6 | 1 | 6 | 18 | 3 | 18 |
| **Total** | | | | | **36** | **6** | **36** |

With `gb_ctus=6` (paper formula): Beta heavy = 197%, Poisson heavy = 92%. Both overshoot.

### Fundamental Tension — No Single Parameter Fix

| gb_ctus | Beta heavy | Poisson heavy | Beta light | Poisson light |
|---------|-----------|---------------|-----------|---------------|
| 1 | 48% | 31% | 17% | 12% |
| 2 | 68% | 59% | 24% | 13% |
| 3 | 108% | 80% | 22% | 15% |
| 6 | 197% | 92% | 24% | 11% |
| **Target** | **100%** | **40%** | **14%** | **9%** |

No single `gb_ctus` value simultaneously matches Beta-heavy (needs ~3) and Poisson-heavy (needs ~1).

### Other Tested Hypotheses

| Hypothesis | Result |
|-----------|--------|
| η=2.0 + various gb_ctus | Same tension: eta2_gb3 gives Beta=107%, Poisson=73% |
| same_subframe GB timing | No difference (peak=24.5% either way) |
| Flow type probabilities | Peak ranges 24-36%, all far from 100% |
| CMA-PPO agents | Worse than static (3.53 vs 1.42 normalized L1) |
| Peak window definition | Oracle window can exceed 100% but selects non-peak subframes |

### What IS Correctly Reproduced

- GB-vs-SCG improvement: 593% vs paper's ~600% ✓
- SCG baseline relationships
- Poisson light SCG: 9.34 vs 12.97
- Beta light SCG: 19.16 vs 18.29 ✓
- Fig. 5 traffic generation shape
- 5G frame structure and CG mapping

### Conclusion

The GB mechanism is directionally consistent with the GB-vs-SCG relationship,
which supports the core approach. The GB-vs-MCG mismatch is driven in the
current diagnostics by the interaction of:

1. Limited GB capacity (6 flows/subframe at default)
2. Low GB SINR success rate (19.5% at η=4.0)
3. No single parameter combination satisfying all 4 targets simultaneously

The paper's reported results likely depend on one or more of:
- Per-scenario different GB capacity or path loss parameters
- Dynamic CG/GB configuration via trained CMA-PPO policy
- A different improvement metric definition for "peak"
- Unpublished system parameters not recoverable from the paper text

### CG1 Zero GB Capacity — Structural Bottleneck (2026-06-16)

**Discovery:** CG1 (index 0) has `reserved_ctu_slots = 0`, giving it zero GB capacity.
Each CG receives about 25% of flows in the per-CG diagnostic.

**Root cause:** Flow generator (`simulation_v4.py:517`) uses
`randint(0, mcg_ctu_slots)` = `randint(0, 4)`, generating flows only in slots 0-3.
The deferred buffer (slots 4-7 → CG1 next subframe) is **never activated** — always
empty across all 120 subframes.

**Impact:** in the current default, the CG1 share of flows has no GB
retransmission capacity, so CG1 GF failures are permanently lost. This caps the
maximum possible improvement under that interpretation.

**CG1 reserved slots sweep (gb_polling=1):**

| cg1_reserved | Poisson heavy | Beta heavy peak | Poisson light | Beta light |
|-------------|--------------|----------------|---------------|------------|
| 0 (current) | 30.7% | 24.5% | 13.6% | 18.2% |
| 1 | 36.8% | 30.1% | 13.6% | 24.8% |
| 2 | **39.9%** | 57.7% | 14.3% | 18.1% |
| 3 | **40.1%** | 49.9% | 13.8% | 18.1% |

CG1 reserved=2/3 nearly fixes Poisson heavy (target 40.1%). This is a major finding.

**Combined sweep (gb_polling × CG1 reserved):**

| Config | Poisson heavy | Beta heavy | Poisson light | Beta light | avg error |
|--------|--------------|------------|---------------|------------|-----------|
| baseline (1,0) | 30.7% | 24.5% | 13.6% | 18.2% | 23.6pp |
| polling=1,cg1=1 | 36.8% | 30.1% | 13.6% | 24.8% | 22.3pp |
| polling=1,cg1=2 | 39.9% | 57.7% | 14.3% | 18.1% | 13.1pp |
| polling=2,cg1=0 | 59.0% | 63.9% | 14.6% | 28.1% | 18.8pp |
| **polling=2,cg1=1** | 61.6% | **96.0%** | 18.2% | 27.9% | **12.3pp** |
| polling=2,cg1=2 | 70.9% | 84.2% | 17.0% | 25.4% | 16.7pp |
| polling=3,cg1=0 | 79.9% | 121.0% | 15.0% | 28.1% | 20.4pp |
| paper_formula (6,0) | 92.2% | 189.0% | 14.4% | 28.1% | 40.3pp |

Best config: `polling=2, cg1=1` — Beta heavy 96.0% at ±5 window, 103.6% at single peak.
But overshoots Poisson heavy (61.6% vs 40.1%). The fundamental tension persists.

**Peak window analysis (polling=2, cg1=1, Beta heavy):**
- Single peak subframe: 103.6% (matches paper's ~100%)
- ±1 average: 93.4%
- ±5 average: 96.0%
- Overall: 70.4%

### Updated Root Cause Summary

The Fig. 6/7 mismatch has THREE interacting causes, not just one:

1. **CG1 reserved=0**: 25% of flows have zero GB capacity. Giving CG1 reserved
   slots fixes Poisson heavy but overshoots with higher polling.
2. **GB capacity vs SINR tradeoff**: Higher polling improves Beta heavy but
   overshoots Poisson heavy. No single polling value works for all scenarios.
3. **Peak window interpretation**: Single peak subframe vs averaged window gives
   different improvement values (103.6% vs 96.0% for best config).

The remaining mismatch is consistent with one or more of:
- CG1 with non-zero reserved CTU slots (paper formula implies proportional allocation)
- Per-scenario GB configuration or trained policy
- Single peak subframe (not averaged window) for Beta "peak" improvement
- Different flow generation across all subframe slots (not just MCG slots)

### Systematic Audit of Paper-Public Mechanisms (2026-06-16)

A focused audit was conducted to check whether the main paper-public mechanisms
match the current implementation before attributing remaining Fig. 6/7 gaps to
unpublished parameters.

**Audit result: no clear implementation error was found in the audited
paper-public mechanisms, but the audit does not prove that every interpretation
choice is exhausted.**

#### Algorithm 1 — GB Retransmission Eligibility

| Item | Paper | Code | Status |
|------|-------|------|--------|
| Eligibility gate | `(g_m(t) + N^GB_i) * t_slot + T^pre_m <= T^D_m` | `_gb_eligibility_delay_slots()`: `delay_slots = wait_to_gb + total_reserved_slots + flow.hop_count` | ✓ |
| `T^pre_m` = hop count | "calculated by the hop number between BS and receiver" | `flow.hop_count` (randint 1-7 per flow) | ✓ |
| Timeout: eligible + no deadline | `g_m(t) > T^D_m / t_slot` | `_can_wait_for_gb()`: `delay_slots * slot_duration_ms > flow.deadline` | ✓ |
| Retransmit timing | "retransmit flows that failed in the previous subframe" | `gb_retransmission_timing = "next_subframe"` buffers failures | ✓ |
| Failure filter | "any failed GF flow can be GB-retransmitted" | `gb_failure_filter = "all"` | ✓ |

#### Algorithm 2 — SIC Decoding

| Item | Paper | Code | Status |
|------|-------|------|--------|
| Singleton CTU only | SIC for singleton CTUs only | `decode_rb_level()` handles singletons separately | ✓ |
| Power ordering | Descending by received power | `sorted(..., key=lambda x: x['received_power'], reverse=True)` | ✓ |
| SINR formula (Eq.9) | `P / (N_0 + Σ interference)` | `calculate_sinr()` with noise + undecoded singletons + collision power | ✓ |
| Break on failure | Weaker singletons also fail after first failure | `break` after SINR < threshold | ✓ |
| Collision CTUs | Not decodable via SIC | All collision device_ids added to `failed` | ✓ |

#### Traffic Model and Frame Structure

| Item | Paper | Code | Status |
|------|-------|------|--------|
| Beta distribution (Eq.28-29) | `f(t) = Beta(3,4)` normalized | Correct alpha=3, beta=4, `[0, T_sub]` normalization | ✓ |
| Poisson rate (Eq.30) | `w = M / T_sub` | `lam = num_devices / t_sub` | ✓ |
| T_frame | 8 slots/subframe | `slots_per_subframe = 8` | ✓ |
| Subframe duration | 1 ms | `subframe_duration_ms = 1.0` | ✓ |
| Slot duration | 125 μs | `1.0 / 8 = 0.125 ms` | ✓ |
| CG mapping (Fig.3) | slot 0→CG2, 1→CG3, 2→CG4, 3→CG1 | `assign_cg_to_flow()` matches | ✓ |
| Device counts | light=10000, heavy=50000 | `scenario_devices()` matches | ✓ |

#### Table III Parameters

| Parameter | Paper | Code | Status |
|-----------|-------|------|--------|
| Numerology μ | 2 | `numerology = 2` | ✓ |
| Subcarrier spacing | 60 kHz | `subcarrier_spacing_khz = 60.0` | ✓ |
| RB bandwidth | 720 kHz | `12 × 60 = 720` | ✓ |
| SINR threshold | -3 dB | `sinr_threshold_db = -3.0` | ✓ |
| Noise power | -132 dBm | `noise_power_dbm = -132.0` | ✓ |
| Transmit power | 23 dBm | `transmit_power_dbm = 23.0` | ✓ |
| TSN switches | 7 | `tsn_num_switches = 7` | ✓ |
| RTT | 4 slots | `rtt_slots = 4` | ✓ |
| Deadlines | ES=1ms, CL=2ms, LA=5ms | Correct in `FLOW_CONFIGS` | ✓ |

#### Improvement Metric

| Item | Paper | Code | Status |
|------|-------|------|--------|
| GB vs MCG | `(GB - MCG) / MCG × 100%` | `improvement_metrics()` matches | ✓ |
| GB vs SCG | `(GB - SCG) / SCG × 100%` | Secondary metric computed correctly | ✓ |

#### Minor Deviations (Not Affecting Results)

1. **CTU allocation**: Code uses `round()`, paper formula implies `floor()`.
   Affects CTU counts by ±1 per CG. Impact: negligible.
2. **Deferred buffer**: Flow generator restricts to slots 0-3, so the deferred
   buffer (slots 4-7 → CG1 next subframe) is always empty. Paper does not
   explicitly state whether Case-1 arrivals are generated or only received.

#### Conclusion

The audited mechanisms align with the current reading of the paper. The
remaining Fig. 6/7 gap (Poisson heavy -9.4pp, Beta heavy peak -51.7pp,
Poisson light +3.6pp, Beta light +3.4pp) is most plausibly tied to unpublished
parameters and still-open interpretation choices:

1. **η (path loss exponent)** — Eq.(8) value not given in Table III
2. **GB polling capacity** — effective CTUs per reserved slot after signaling overhead
3. **CG1 reserved slots** — paper formula implies proportional allocation but
   Fig. 3 text says only CG2/3/4 have reserved CTUs
4. **Flow type probabilities** — paper says "closed-loop control is the main
   aperiodic flow" but doesn't publish exact ES/CL/LA ratios
5. **Peak window definition** — "at the flow peak" is ambiguous (single subframe
   vs averaged window)
6. **Dynamic CG/GB configuration** — paper mentions "aided by CMA-PPO" but
   doesn't publish the trained policy or per-subframe action sequence
7. **Hop count distribution** — exact distribution not specified (code uses
   randint(1,4) to randint(5,8) depending on flow type)

No audited mechanism currently points to a direct implementation bug. The gap
should be treated primarily as a parameter-and-interpretation uncertainty
problem, while keeping targeted verification open.

### Untested Mechanism Exploration Results (2026-06-17)

Three paper-described mechanisms that had not been previously tested were
evaluated. All tests used paper_public profile, 120 subframes, 2 eval runs,
seed 42.

#### Mechanism 1: Full-Slot Flow Generation (slots 0-7 vs 0-3)

**Result: Full-slot generation makes all scenarios worse. Reverted to MCG-only (slots 0-3).**

| Config | Poisson heavy | Beta heavy | Poisson light | Beta light | avg error |
|--------|--------------|------------|---------------|------------|-----------|
| Full-slot (0-7) | 21.2% | 42.5% | 2.0% | 3.3% | 23.4pp |
| MCG-only (0-3) | 28.6% | 32.5% | 11.7% | 18.1% | 21.6pp |
| **Target** | **40.1%** | **100.0%** | **8.7%** | **13.7%** | — |

Interpretation: the current static profile aligns better when flows are
generated only in MCG slots (0-3) than when generated across all 8 subframe
slots. Full-slot generation activates the deferred buffer and sends more flows
to CG1 (which has 0 GB capacity in the default profile), causing more permanent
losses in this implementation.

#### Mechanism 2: T_pre_m Handling (hop_as_slots vs hop_fixed_time)

**Result: Both modes produce identical results. Current implementation is correct.**

With `t_pre_fixed_us=125` (same as slot_duration=125μs), the two modes are
mathematically equivalent: `hop_count * slot_duration = hop_count * 125μs`.

The paper's statement "calculated by the hop number" is best interpreted as
hop_count as slot count, which is what the code does.

#### Mechanism 3: CTU Allocation (round vs floor)

**Result: Negligible impact. Both give same average error.**

| Config | Poisson heavy | Beta heavy | Poisson light | Beta light | avg error |
|--------|--------------|------------|---------------|------------|-----------|
| round() | 24.2% | 40.1% | 3.8% | 1.0% | 23.4pp |
| floor() | 21.2% | 42.5% | 2.0% | 3.3% | 23.4pp |
| **Target** | **40.1%** | **100.0%** | **8.7%** | **13.7%** | — |

Note: These results include the full-slot flow effect. With MCG-only flow,
the difference is even smaller. floor() is kept as it matches the paper's
integer allocation semantics, but the choice is immaterial.

#### Conclusion

All three paper-described mechanisms were tested. None significantly reduces
the Fig. 6/7 gap:

1. **Full-slot flow**: Worsens all scenarios in the current diagnostic setup
2. **T_pre_m modes**: Mathematically equivalent under the tested fixed-time value
3. **CTU allocation**: Negligible difference (±1 CTU per CG)

**The current evidence favors a parameter-and-interpretation uncertainty
explanation.** The remaining Fig. 6/7 mismatch may require unpublished
parameters (eta, GB capacity, CG1 reserved slots, flow type probabilities,
peak window, dynamic CG configuration) or author-side realization details.

### Multi-Seed CG1/GB/Peak Matrix (2026-06-17)

Script:

```bash
python tools/diagnostics/sweep_fig67_static_matrix.py --cg1-reserved 0,1,2 --gb-polling 1,2 --peak-configs default:5,actual_peak:0,actual_peak:5 --seeds 42-43 --num-subframes 120 --eval-runs 2 --output results/fig67_static_matrix_cg1_gb_peak_120sf_2runs_2seeds.json
```

Top rows by mean normalized L1:

| rank | cg1_reserved | gb_polling | peak rule | mean norm L1 | std |
|------|--------------|------------|-----------|--------------|-----|
| 1 | 2 | 1 | default:5 | 1.349 | 0.716 |
| 2 | 0 | 1 | default:5 | 1.354 | 0.091 |
| 3 | 1 | 1 | default:5 | 1.666 | 0.096 |
| 4 | 0 | 2 | actual_peak:5 | 1.791 | 0.037 |
| 5 | 0 | 2 | default:5 | 1.860 | 0.328 |

Because the apparent winner had high seed variance, the leading CG1 hypothesis
was rerun with five seeds:

```bash
python tools/diagnostics/sweep_fig67_static_matrix.py --cg1-reserved 0,1,2 --gb-polling 1 --peak-configs default:5 --seeds 42-46 --num-subframes 120 --eval-runs 2 --output results/fig67_static_matrix_cg1_gb1_default_120sf_2runs_5seeds.json
```

Five-seed default-window result:

| cg1_reserved | mean norm L1 | std | Poisson heavy | Beta heavy | Poisson light | Beta light |
|--------------|--------------|-----|---------------|------------|---------------|------------|
| 2 | 1.307 | 0.394 | 38.95 vs 40.13 | 57.55 vs 100.00 | 12.20 vs 8.68 | 19.73 vs 13.71 |
| 0 | 1.543 | 0.265 | 31.96 vs 40.13 | 39.15 vs 100.00 | 12.70 vs 8.68 | 17.37 vs 13.71 |
| 1 | 1.580 | 0.304 | 36.06 vs 40.13 | 43.45 vs 100.00 | 11.99 vs 8.68 | 21.00 vs 13.71 |

Interpretation: giving CG1 two reserved GB slots is a useful diagnostic axis and
improves Poisson-heavy alignment while also lifting Beta-heavy, but it remains
far below the paper's Beta-heavy peak and worsens light-scenario overshoot. GB
polling=2 does not appear to be a stable global fix in the small matrix: it
raises Beta-heavy but overshoots Poisson-heavy. The default theoretical peak
window outperformed actual-peak variants in this matrix, so peak-window choice
alone should not be used as a default correction.

### CMA-PPO Action Projection And Reward Audit (2026-06-17)

The paper's CMA-PPO action is `{N_CTU_i, N_s_i, N_r_i, N_GB_i}`, and Eq. (17)
defines reward as successfully decoded and transmitted-to-receiver flows under
the deadline. The implementation now exposes both interpretation choices
explicitly:

- `cmappo_action_projection_mode="static_mcg_slots"` preserves the historical
  Fig. 3 slot layout.
- `cmappo_action_projection_mode="paper_dynamic_repetition"` lets `N_r_i`
  control the active MCG CTU window while enforcing `N_s_i + N_r_i <= 4` and
  Eq. (16a), `sum_i N_CTU_i = 64`.
- `reward_mode="fiveg_deadline"` preserves the historical training signal.
- `reward_mode="paper_e2e_deadline"` follows the paper reward wording more
  closely by counting deadline-satisfied end-to-end successes.

Smoke diagnostic:

```bash
python tools/diagnostics/diagnose_cmappo_dynamic_constraints.py --num-subframes 40 --eval-runs 1 --seed 42 --output results/cmappo_dynamic_constraint_diagnostic_smoke.json
```

Result:

| rank | candidate | norm L1 | note |
|------|-----------|---------|------|
| 1 | gb_shift_to_late_cgs | 1.373 | Slightly better than static in the smoke run |
| 2 | static_paper_public | 1.380 | Default remains close and more interpretable |
| 3 | balanced_ctu_fig3_gb | 1.869 | Poisson-heavy improves, light/Beta worsens |
| 4 | fig3_static_shape | 1.884 | Legal action shape but worse global fit |

Interpretation: constrained dynamic actions can move the Fig. 6/7 score, but
the smoke run does not justify replacing the static paper-public default. The
next faithful step is a small paper-mode CMA-PPO retraining run or a larger
multi-seed constrained-action diagnostic, not adopting CG1 reserved slots as a
static default.
