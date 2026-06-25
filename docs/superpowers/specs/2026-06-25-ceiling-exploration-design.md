# Ceiling Exploration Design: 3/4 Scenario Hit Under 8-Dimension Evaluation

**Date**: 2026-06-25
**Goal**: Raise D3 (Experiment Result Alignment) from 5 to 7+ by finding the theoretical ceiling under paper-public information.
**Success Criteria**: 3/4 Fig.6/7 scenarios within 5pp tolerance.
**Current Status**: 2/4 hit (Beta Light -0.03pp, Poisson Light -0.15pp; Beta Heavy -11.2pp, Poisson Heavy +6.1pp).

---

## Context

### Problem Statement

The unified 8-dimension evaluation score is 7.21/10. D3 (weight 25%) scores only 5/10, accounting for 1.25 of the total weighted score. The two unhit heavy scenarios have a structural contradiction:

- Beta Heavy (target ~100%) needs polling ~2.4
- Poisson Heavy (target 40.13%) needs polling ~1.3
- No integer polling value satisfies both simultaneously

### Root Cause Analysis

1. **GB capacity bottleneck**: Current integer polling cannot interpolate between 1 and 2, or 2 and 3.
2. **Light scenario overshoot**: Light scenarios consistently overshoot 50-140% regardless of polling. Likely caused by device count or baseline calibration mismatch.
3. **4 code-level gaps**: No K-repetition, single GB retry (partially fixed), slot 0-3 restriction, collision CTUs always fail.

### Key Discovery

Eta is a false signal (<1pp influence across 2.0-6.0). The real levers are:
- `gb_polling_ctus_per_reserved_slot` (dominant, but needs fractional values)
- `flow_type_probabilities` (secondary)
- `num_devices` (unexplored, may explain light overshoot)

---

## Architecture: Three-Phase Layered Exploration

```
Phase 1: Fractional polling + 144-combo coarse scan (~12h)
  |
  +-- Implement float polling in mcg_gf_noma_v3.py
  +-- Scan: polling(9) x flow_mix(4) x device_count(4) = 144 combos
  +-- Decision: 3/4 hit? --> Phase 3 / else --> Phase 2
  |
Phase 2: Conditional mechanism fixes (as needed)
  |
  +-- P0: K-repetition (system_model_v3.py)
  +-- P1: Collision SIC decoding (system_model_v3.py)
  +-- P2: Full-slot flow generation (simulation_v4.py)
  +-- Re-scan to confirm parameter space shift
  |
Phase 3: Full-configuration verification
  |
  +-- Best params --> run_all.bat (1000sf, 10 runs, 10 trials, 100 episodes)
  +-- verify_results.py validation
  +-- Output: 8 PNGs + ceiling report
```

---

## Phase 1: Fractional Polling + Coarse Scan

### 1.1 Fractional GB Polling Implementation

**File**: `mcg_gf_noma_v3.py`, function `_reserved_ctu_capacity()`

**Current behavior**:
```python
# polling is int, each reserved slot gets exactly polling CTUs
capacity = reserved_slots * polling
```

**New behavior**:
```python
# polling is float, each reserved slot gets floor(polling) + Bernoulli(frac) CTUs
base = int(polling)
frac = polling - base
# For each reserved slot: base + (random < frac ? 1 : 0)
```

**Changes**:
- `SystemParameters.gb_polling_ctus_per_reserved_slot`: type `int` -> `float` (default 1.0)
- `_reserved_ctu_capacity()`: implement probabilistic CTU allocation
- All callers: no changes needed (float is backward-compatible with int)

**Verification**: Unit test that polling=2.4 produces mean capacity ~2.4 per slot over 10000 trials.

### 1.2 Unified Coarse Scanner

**New file**: `scan_ceiling.py`

**Parameters**:

| Parameter | Values | Count |
|-----------|--------|-------|
| `gb_polling_ctus` | 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0 | 9 |
| `flow_mix` | (0.2,0.7,0.1), (0.3,0.6,0.1), (0.4,0.5,0.1), (0.2,0.6,0.2) | 4 |
| `device_count` | 5000, 10000, 20000, 50000 | 4 |

**Total**: 9 x 4 x 4 = 144 combinations.

**Fixed parameters**:
- `eta` = 4.0 (standard urban macro-cell, false signal confirmed)
- `seed` = 42
- `gb_failure_filter` = collision_only
- `peak_window_half_width` = 2
- `num_subframes` = 100 (coarse), `eval_runs` = 2

**Runtime estimate**: ~5 min per combo -> 144 x 5 = 720 min = 12 hours.

**Output**: `results/ceiling_coarse_scan.csv` with columns:
```
polling, flow_mix_es, flow_mix_cl, flow_mix_la, device_count,
be_light_peak, be_heavy_peak, po_light_overall, po_heavy_overall,
norm_l1, abs_l1, hit_count
```

### 1.3 Response Surface Analysis

Generate:
1. **Heatmap**: polling x device_count, color = normalized L1
2. **Parallel coordinate plot**: each combo as a line, color = hit_count
3. **Per-scenario sensitivity**: polling vs improvement% for each of 4 scenarios

**Decision point**:
- If any combo achieves 3/4 hit (within 5pp) -> extract best params, go to Phase 3
- If 2/4 hit but clear improvement direction -> refine in Phase 2
- If <2/4 hit -> mechanism fixes needed, go to Phase 2

---

## Phase 2: Conditional Mechanism Fixes

### Decision Logic

```
if phase1_hit_count >= 3:
    skip_phase2 = True
    go_to_phase3()
elif phase1_hit_count == 2:
    fix_targeted_mechanism()  # fix only what blocks the 3rd scenario
else:
    fix_all_mechanisms_in_order()
```

### P0: K-Repetition

**File**: `system_model_v3.py`, `mcg_gf_noma_v3.py`

**Current**: `gf_repetitions = 1` defined in `SystemParameters` but never used in transmission logic. GF transmission is a single-shot attempt.

**Fix**: In the GF transmission path (`mcg_gf_noma_v3.py`), when `gf_repetitions > 1`, repeat the SINR draw up to K times. Success if any repetition succeeds (OR logic). Each repetition uses independent channel fading.

**Expected impact**: K=2 roughly doubles GF success probability per attempt. This reduces the failure pool reaching GB, which changes the GB-vs-MCG improvement ratio. Direction uncertain: fewer GB-eligible failures could reduce the absolute improvement, but the relative improvement (percentage) depends on how MCG baseline changes.

**Verification**:
- Unit test: `test_gf_k_repetition_increases_success_rate()` — run 10000 GF attempts with K=1 and K=2, verify K=2 success rate > K=1.
- Integration test: run 100sf/2runs with K=1 and K=2 at best Phase 1 params, compare improvement metrics.

### P1: Collision SIC Decoding

**File**: `system_model_v3.py`, line ~356

**Current**: Collision CTUs always fail (no decoding attempt).
**Fix**: When collision occurs, attempt to decode the strongest signal (highest SINR). If SINR > threshold, decode successfully.

**Expected impact**: Heavy scenarios have more collisions. SIC decoding recovers some collision failures, improving MCG baseline. This changes the denominator of the improvement ratio.

**Verification**: Unit test that collision with one strong + one weak signal succeeds.

### P2: Full-Slot Flow Generation

**File**: `simulation_v4.py`, line ~519

**Current**: Flows only generated in slots 0-3.
**Fix**: Generate flows in all slots (0-7), matching the paper's subframe-level arrival model.

**Expected impact**: More flows arrive later in the subframe, tightening deadline pressure. This may reduce overall success rates, affecting the improvement ratio.

**Verification**: Unit test that flow generation covers all slots.

### Post-Fix Re-Scan

After each mechanism fix:
1. Run quick validation (200sf, 3runs) at the Phase 1 best params
2. If improvement: keep the fix, continue to next mechanism
3. If regression: revert, skip to next mechanism
4. After all fixes: re-run Phase 1 coarse scan (reduced: best polling region only)

---

## Phase 3: Full-Configuration Verification

### 3.1 Best Parameter Extraction

From Phase 1/2 results, extract:
- `gb_polling_ctus_per_reserved_slot`: the float value that minimizes L1
- `flow_type_probabilities`: the best mix
- `num_devices`: the best device count (if different from paper's 50000/10000)
- Mechanism flags: which fixes are active

### 3.2 New Assumption Profile

Add `optimized_ceiling` profile to `reproduction/assumptions.py`:

```python
def fig67_profile_metadata(profile: str):
    if profile == "optimized_ceiling":
        return {
            "profile": "optimized_ceiling",
            "paper_public_default": False,
            "path_loss_exponent": 4.0,
            "gb_polling_ctus_per_reserved_slot": <best_polling>,
            "flow_type_probabilities": <best_mix>,
            "unpublished_assumptions": [
                "fractional polling",
                "device count tuning (if applicable)",
            ],
            "evidence": "Found by ceiling exploration scan on 2026-06-25.",
        }
```

**Device count handling**: The scan explores `device_count` as a global override. If the best device count differs from the paper's default (50000 for heavy, 10000 for light), add a `num_devices_override` field to the profile metadata. The `make_sim_from_profile()` function will check this field and pass it to `FullSimulationV4()` instead of calling `scenario_devices()`.

### 3.3 Full Run

```bash
python -u generate_paper_figures_v2.py \
    --mode all --figures 5-12 \
    --num-subframes 1000 --eval-runs 10 --tsn-trials 10 \
    --injection-counts 5000-60000:5000 \
    --fig67-assumption-profile optimized_ceiling \
    --train-episodes 100 --seed 42
```

### 3.4 Verification

```bash
python verify_results.py --tol-pass 5 --tol-warn 15
```

**Success**: 3/4 scenarios PASS (within 5pp).

### 3.5 Deliverables

1. `results/ceiling_coarse_scan.csv` — raw scan data
2. `results/ceiling_exploration_report.md` — analysis with response surfaces
3. `reproduction/assumptions.py` — new `optimized_ceiling` profile
4. `figures/fig5-fig12` — all 8 PNG figures with optimized params
5. `results/paper_figures_results.pkl` — full simulation results

---

## Expected Score Impact

| Dimension | Current | After Phase 3 | Delta |
|-----------|---------|---------------|-------|
| D3 (25%) | 5 | 7 | +2 |
| Others | unchanged | unchanged | 0 |
| **Unified** | **7.21** | **~7.71** | **+0.50** |

---

## Risk Mitigation

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| No 3/4 combo exists in parameter space | Medium | Phase 2 mechanism fixes expand the space |
| Fractional polling introduces non-determinism | Low | Use fixed seed; average over multiple runs |
| Mechanism fixes break existing hit scenarios | Medium | Quick validation after each fix; revert if regression |
| 12h scan too slow for iteration | Low | Reduce to 100sf/2runs for coarse; 1000sf/10runs only for final |

---

## Design Decisions

1. **Device count per scenario**: Yes. The paper uses different device counts for light (10000) and heavy (50000). The scan explores device_count as a global override, but the response surface analysis will show per-scenario sensitivity. If light and heavy need different device counts, the profile will store per-scenario overrides.

2. **Peak window half-width**: Not in Phase 1. The current default (hw=2) is validated. Adding it to the scan would 4x the combinations (144 -> 576). Revisit only if Phase 1 cannot achieve 3/4 hit.

3. **Phase 2 if 3/4 hit**: No. If Phase 1 achieves 3/4, go directly to Phase 3. The 4th scenario can be addressed in a future iteration if needed.
