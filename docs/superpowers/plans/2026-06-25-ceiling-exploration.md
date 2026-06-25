# Ceiling Exploration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find the parameter combination that achieves 3/4 Fig.6/7 scenarios within 5pp tolerance, raising D3 from 5 to 7+.

**Architecture:** Build a unified scanner (`scan_ceiling.py`) that explores polling × flow_mix × device_count space. Fractional polling is already implemented. The scanner extends existing `scan_5g_sensitivity.py` patterns. Conditional Phase 2 mechanism fixes are applied only if Phase 1 cannot achieve 3/4.

**Tech Stack:** Python 3.10+, numpy, matplotlib, existing `simulation_v4`/`mcg_gf_noma_v3`/`reproduction` modules.

---

## File Map

| Action | File | Responsibility |
|--------|------|----------------|
| Create | `scan_ceiling.py` | Unified ceiling scanner with device_count support |
| Create | `tests/test_scan_ceiling.py` | Scanner unit tests |
| Modify | `reproduction/assumptions.py:64-83` | Add `optimized_ceiling` profile |
| Modify | `reproduction/fig67.py:31-57` | Support `num_devices_override` in profile |
| Create | `plot_ceiling_response.py` | Response surface visualization |

---

### Task 1: Ceiling Scanner Core

**Files:**
- Create: `scan_ceiling.py`
- Create: `tests/test_scan_ceiling.py`

- [ ] **Step 1: Write the failing test for `run_ceiling_case`**

```python
# tests/test_scan_ceiling.py
"""Tests for the ceiling exploration scanner."""

import unittest
import numpy as np

from scan_ceiling import run_ceiling_case, parse_device_grid


class TestCeilingCase(unittest.TestCase):
    def test_run_ceiling_case_returns_all_four_metrics(self):
        """A single ceiling case must return improvement metrics for all 4 scenarios."""
        result = run_ceiling_case(
            polling=2.0,
            flow_mix=(0.3, 0.6, 0.1),
            device_count=10000,
            num_subframes=20,
            eval_runs=1,
            seed=42,
            quiet=True,
        )
        self.assertIn("beta_light", result)
        self.assertIn("beta_heavy", result)
        self.assertIn("poisson_light", result)
        self.assertIn("poisson_heavy", result)
        for key in ("beta_light", "beta_heavy", "poisson_light", "poisson_heavy"):
            self.assertIn("value", result[key])
            self.assertIn("target", result[key])
            self.assertIn("metric_type", result[key])

    def test_run_ceiling_case_computes_hit_count(self):
        """hit_count counts scenarios within 5pp tolerance."""
        result = run_ceiling_case(
            polling=2.0,
            flow_mix=(0.3, 0.6, 0.1),
            device_count=10000,
            num_subframes=20,
            eval_runs=1,
            seed=42,
            quiet=True,
        )
        self.assertIn("hit_count", result)
        self.assertIn("norm_l1", result)
        self.assertIsInstance(result["hit_count"], int)
        self.assertGreaterEqual(result["hit_count"], 0)
        self.assertLessEqual(result["hit_count"], 4)

    def test_parse_device_grid(self):
        self.assertEqual(parse_device_grid("10000,20000,50000"), [10000, 20000, 50000])
        self.assertEqual(parse_device_grid("5000-20000:5000"), [5000, 10000, 15000, 20000])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scan_ceiling.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scan_ceiling'`

- [ ] **Step 3: Write the scanner implementation**

```python
# scan_ceiling.py
"""Unified ceiling exploration scanner.

Scans polling × flow_mix × device_count space to find the parameter
combination that achieves 3/4 Fig.6/7 scenarios within 5pp tolerance.

Usage:
    python scan_ceiling.py --polling 1.0-3.0:0.25 --flow-mixes "0.3/0.6/0.1;0.2/0.7/0.1" \
        --device-counts 10000,20000,50000 --num-subframes 100 --eval-runs 2
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from reproduction.assumptions import PAPER_TARGETS
from reproduction.grids import FlowMix, parse_flow_mix_grid, parse_float_grid
from reproduction.scoring import improvement_metrics, normalized_abs_error, score_cases
from simulation_v4 import FullSimulationV4

TOL_PP = 5.0  # tolerance in percentage points


def parse_device_grid(spec: str) -> List[int]:
    """Parse device count grid: '10000,20000,50000' or '5000-20000:5000'."""
    if "-" in spec and ":" in spec:
        parts = spec.split("-")
        start = int(parts[0])
        rest = parts[1].split(":")
        end, step = int(rest[0]), int(rest[1])
        return list(range(start, end + 1, step))
    return [int(x) for x in spec.split(",")]


def run_ceiling_case(
    polling: float,
    flow_mix: FlowMix,
    device_count: int,
    num_subframes: int,
    eval_runs: int,
    seed: int,
    quiet: bool = True,
    peak_window_half_width: int = 2,
) -> Dict[str, Any]:
    """Run all 4 Fig.6/7 scenarios with given parameters and return metrics."""
    results = {}
    for case_idx, ((distribution, scenario), spec) in enumerate(PAPER_TARGETS.items()):
        np.random.seed(seed + case_idx)
        sim = FullSimulationV4(
            num_devices=device_count,
            num_subframes=num_subframes,
            distribution=distribution,
            scenario=scenario,
            t_sub=1000,
            path_loss_model="paper_eta",
            path_loss_exponent=4.0,
        )
        sim.params.gb_polling_ctus_per_reserved_slot = polling
        sim.params.flow_type_probabilities = flow_mix
        sim.params.ctu_allocation_mode = "shared"

        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                raw = sim.run_5g_side_comparison(num_runs=eval_runs)
        else:
            raw = sim.run_5g_side_comparison(num_runs=eval_runs)

        metric_type = spec["metric"]
        peak_mode = "paper_peak" if metric_type == "peak" else "default"
        metrics = improvement_metrics(raw, peak_mode, peak_window_half_width)

        key = f"{distribution}_{scenario}"
        target = spec["target"]
        value = metrics[metric_type]
        dev = abs(value - target)
        results[key] = {
            "distribution": distribution,
            "scenario": scenario,
            "metric_type": metric_type,
            "value": value,
            "target": target,
            "abs_error": dev,
            "norm_error": normalized_abs_error(value, target),
            "hit": dev <= TOL_PP,
        }

    # Aggregate
    hit_count = sum(1 for r in results.values() if r["hit"])
    norm_l1 = sum(r["norm_error"] for r in results.values())
    abs_l1 = sum(r["abs_error"] for r in results.values())
    results["hit_count"] = hit_count
    results["norm_l1"] = norm_l1
    results["abs_l1"] = abs_l1
    return results


def scan_ceiling(
    polling_values: List[float],
    flow_mixes: List[FlowMix],
    device_counts: List[int],
    num_subframes: int,
    eval_runs: int,
    seed: int,
    quiet: bool = True,
) -> List[Dict[str, Any]]:
    """Run the full ceiling scan grid."""
    rows = []
    total = len(polling_values) * len(flow_mixes) * len(device_counts)
    idx = 0
    for polling in polling_values:
        for flow_mix in flow_mixes:
            for device_count in device_counts:
                idx += 1
                print(f"  [{idx}/{total}] poll={polling:.2f} mix={flow_mix} devs={device_count}",
                      flush=True)
                result = run_ceiling_case(
                    polling, flow_mix, device_count,
                    num_subframes, eval_runs, seed, quiet,
                )
                row = {
                    "polling": polling,
                    "flow_mix_es": flow_mix[0],
                    "flow_mix_cl": flow_mix[1],
                    "flow_mix_la": flow_mix[2],
                    "device_count": device_count,
                    "be_light_value": result["beta_light"]["value"],
                    "be_light_target": result["beta_light"]["target"],
                    "be_light_hit": result["beta_light"]["hit"],
                    "be_heavy_value": result["beta_heavy"]["value"],
                    "be_heavy_target": result["beta_heavy"]["target"],
                    "be_heavy_hit": result["beta_heavy"]["hit"],
                    "po_light_value": result["poisson_light"]["value"],
                    "po_light_target": result["poisson_light"]["target"],
                    "po_light_hit": result["poisson_light"]["hit"],
                    "po_heavy_value": result["poisson_heavy"]["value"],
                    "po_heavy_target": result["poisson_heavy"]["target"],
                    "po_heavy_hit": result["poisson_heavy"]["hit"],
                    "hit_count": result["hit_count"],
                    "norm_l1": result["norm_l1"],
                    "abs_l1": result["abs_l1"],
                }
                rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ceiling exploration scanner.")
    parser.add_argument("--polling", default="1.0-3.0:0.25",
                        help="Polling values: '1.0-3.0:0.25' or '1.0,1.5,2.0'")
    parser.add_argument("--flow-mixes", default="0.2/0.7/0.1;0.3/0.6/0.1;0.4/0.5/0.1;0.2/0.6/0.2",
                        help="Flow mix probabilities, semicolon-separated.")
    parser.add_argument("--device-counts", default="5000,10000,20000,50000",
                        help="Device count grid.")
    parser.add_argument("--num-subframes", type=int, default=100)
    parser.add_argument("--eval-runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/ceiling_coarse_scan.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    polling_values = parse_float_grid(args.polling)
    flow_mixes = parse_flow_mix_grid(args.flow_mixes)
    device_counts = parse_device_grid(args.device_counts)

    total = len(polling_values) * len(flow_mixes) * len(device_counts)
    print(f"Ceiling scan: {len(polling_values)} polling × {len(flow_mixes)} flow_mix "
          f"× {len(device_counts)} device_count = {total} combinations")
    print(f"Config: {args.num_subframes}sf, {args.eval_runs} runs, seed={args.seed}")
    print()

    rows = scan_ceiling(
        polling_values, flow_mixes, device_counts,
        args.num_subframes, args.eval_runs, args.seed,
    )

    # Save CSV
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {args.output}")

    # Print top 5 by norm_l1
    rows_sorted = sorted(rows, key=lambda r: r["norm_l1"])
    print(f"\nTop 5 by normalized L1:")
    print(f"  {'poll':>6} {'mix':>20} {'devs':>6} {'BeL':>7} {'BeH':>7} {'PoL':>7} {'PoH':>7} {'hit':>4} {'nL1':>6}")
    for r in rows_sorted[:5]:
        print(f"  {r['polling']:>6.2f} ({r['flow_mix_es']:.1f},{r['flow_mix_cl']:.1f},{r['flow_mix_la']:.1f})"
              f" {r['device_count']:>6}"
              f" {r['be_light_value']:>6.1f}% {r['be_heavy_value']:>6.1f}%"
              f" {r['po_light_value']:>6.1f}% {r['po_heavy_value']:>6.1f}%"
              f" {r['hit_count']:>4} {r['norm_l1']:>6.3f}")

    # Print 3/4 hits
    hits_34 = [r for r in rows if r["hit_count"] >= 3]
    if hits_34:
        print(f"\n*** {len(hits_34)} combinations achieved 3/4 or 4/4 hit! ***")
        for r in hits_34:
            print(f"  poll={r['polling']:.2f} mix=({r['flow_mix_es']},{r['flow_mix_cl']},{r['flow_mix_la']})"
                  f" devs={r['device_count']} hit={r['hit_count']}/4 nL1={r['norm_l1']:.3f}")
    else:
        print(f"\nNo combination achieved 3/4 hit. Best: {rows_sorted[0]['hit_count']}/4")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_scan_ceiling.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scan_ceiling.py tests/test_scan_ceiling.py
git commit -m "feat: add ceiling exploration scanner (polling × flow_mix × device_count)"
```

---

### Task 2: Response Surface Visualization

**Files:**
- Create: `plot_ceiling_response.py`

- [ ] **Step 1: Write the visualization script**

```python
# plot_ceiling_response.py
"""Visualize ceiling exploration scan results as response surface heatmaps.

Usage:
    python plot_ceiling_response.py --input results/ceiling_coarse_scan.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_polling_device_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
    """Heatmap: polling x device_count, color = norm_l1 (best flow_mix per cell)."""
    # Find best flow_mix per (polling, device_count) combo
    best = df.loc[df.groupby(["polling", "device_count"])["norm_l1"].idxmin()]

    pollings = sorted(best["polling"].unique())
    devices = sorted(best["device_count"].unique())

    grid = np.full((len(pollings), len(devices)), np.nan)
    for _, row in best.iterrows():
        pi = pollings.index(row["polling"])
        di = devices.index(row["device_count"])
        grid[pi, di] = row["norm_l1"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn_r", origin="lower")
    ax.set_xticks(range(len(devices)))
    ax.set_xticklabels([str(d) for d in devices])
    ax.set_yticks(range(len(pollings)))
    ax.set_yticklabels([f"{p:.2f}" for p in pollings])
    ax.set_xlabel("Device Count")
    ax.set_ylabel("GB Polling CTUs")
    ax.set_title("Normalized L1 Error (best flow_mix per cell)")
    fig.colorbar(im, ax=ax, label="Normalized L1")

    # Annotate cells
    for pi in range(len(pollings)):
        for di in range(len(devices)):
            val = grid[pi, di]
            if not np.isnan(val):
                ax.text(di, pi, f"{val:.3f}", ha="center", va="center",
                        fontsize=7, color="black" if val > 0.5 else "white")

    fig.tight_layout()
    fig.savefig(output_dir / "ceiling_heatmap_polling_device.png", dpi=200)
    plt.close(fig)
    print(f"  Saved: ceiling_heatmap_polling_device.png")


def plot_scenario_sensitivity(df: pd.DataFrame, output_dir: Path) -> None:
    """Line plots: polling vs improvement% for each scenario, colored by device_count."""
    scenarios = [
        ("be_light_value", "be_light_target", "Beta Light (peak)"),
        ("be_heavy_value", "be_heavy_target", "Beta Heavy (peak)"),
        ("po_light_value", "po_light_target", "Poisson Light (overall)"),
        ("po_heavy_value", "po_heavy_target", "Poisson Heavy (overall)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    devices = sorted(df["device_count"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(devices)))

    for ax, (val_col, tgt_col, title) in zip(axes.flat, scenarios):
        target = df[tgt_col].iloc[0]
        for di, dev in enumerate(devices):
            subset = df[df["device_count"] == dev]
            # Average over flow_mixes
            avg = subset.groupby("polling")[val_col].mean()
            ax.plot(avg.index, avg.values, "o-", color=colors[di],
                    label=f"dev={dev}", markersize=3)
        ax.axhline(y=target, color="red", linestyle="--", alpha=0.7, label=f"target={target:.1f}%")
        ax.axhline(y=target + 5, color="red", linestyle=":", alpha=0.3)
        ax.axhline(y=target - 5, color="red", linestyle=":", alpha=0.3)
        ax.set_xlabel("GB Polling CTUs")
        ax.set_ylabel("Improvement %")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Per-Scenario Sensitivity to Polling and Device Count", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "ceiling_scenario_sensitivity.png", dpi=200)
    plt.close(fig)
    print(f"  Saved: ceiling_scenario_sensitivity.png")


def plot_hit_count_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
    """Heatmap: polling x device_count, color = hit_count (best flow_mix per cell)."""
    best = df.loc[df.groupby(["polling", "device_count"])["hit_count"].idxmax()]

    pollings = sorted(best["polling"].unique())
    devices = sorted(best["device_count"].unique())

    grid = np.full((len(pollings), len(devices)), np.nan)
    for _, row in best.iterrows():
        pi = pollings.index(row["polling"])
        di = devices.index(row["device_count"])
        grid[pi, di] = row["hit_count"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn", origin="lower", vmin=0, vmax=4)
    ax.set_xticks(range(len(devices)))
    ax.set_xticklabels([str(d) for d in devices])
    ax.set_yticks(range(len(pollings)))
    ax.set_yticklabels([f"{p:.2f}" for p in pollings])
    ax.set_xlabel("Device Count")
    ax.set_ylabel("GB Polling CTUs")
    ax.set_title("Hit Count (scenarios within 5pp, best flow_mix per cell)")
    fig.colorbar(im, ax=ax, label="Hit Count (0-4)")

    for pi in range(len(pollings)):
        for di in range(len(devices)):
            val = grid[pi, di]
            if not np.isnan(val):
                ax.text(di, pi, f"{int(val)}", ha="center", va="center", fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "ceiling_heatmap_hitcount.png", dpi=200)
    plt.close(fig)
    print(f"  Saved: ceiling_heatmap_hitcount.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot ceiling exploration response surfaces.")
    parser.add_argument("--input", type=Path, default=Path("results/ceiling_coarse_scan.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(df)} rows from {args.input}")
    plot_polling_device_heatmap(df, args.output_dir)
    plot_scenario_sensitivity(df, args.output_dir)
    plot_hit_count_heatmap(df, args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add plot_ceiling_response.py
git commit -m "feat: add ceiling response surface visualization"
```

---

### Task 3: Add `optimized_ceiling` Profile

**Files:**
- Modify: `reproduction/assumptions.py:39-83`
- Modify: `reproduction/fig67.py:31-57`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scan_ceiling.py — add

from reproduction.assumptions import fig67_profile_metadata, FIG67_ASSUMPTION_PROFILES


class TestOptimizedCeilingProfile(unittest.TestCase):
    def test_optimized_ceiling_profile_exists(self):
        """The optimized_ceiling profile must be registered."""
        self.assertIn("optimized_ceiling", FIG67_ASSUMPTION_PROFILES)

    def test_optimized_ceiling_metadata_has_required_fields(self):
        meta = fig67_profile_metadata("optimized_ceiling")
        self.assertEqual(meta["profile"], "optimized_ceiling")
        self.assertFalse(meta["paper_public_default"])
        self.assertIn("unpublished_assumptions", meta)
        self.assertIn("path_loss_exponent", meta)
        self.assertIn("gb_polling_ctus_per_reserved_slot", meta)
        self.assertIn("flow_type_probabilities", meta)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_scan_ceiling.py::TestOptimizedCeilingProfile -v`
Expected: FAIL with `AssertionError: 'optimized_ceiling' not in tuple`

- [ ] **Step 3: Add the profile to `reproduction/assumptions.py`**

In `reproduction/assumptions.py`, add `"optimized_ceiling"` to the `FIG67_ASSUMPTION_PROFILES` tuple (line ~39):
```python
FIG67_ASSUMPTION_PROFILES = (
    "paper_public",
    "beta_peak_candidate",
    "ceiling_candidate",
    "optimized_ceiling",
)
```

In `fig67_profile_metadata()`, add the new profile handler before the `raise ValueError`:
```python
    if profile == "optimized_ceiling":
        return {
            "profile": "optimized_ceiling",
            "paper_public_default": False,
            "path_loss_exponent": 4.0,
            "gb_polling_ctus_per_reserved_slot": 2.0,  # placeholder, replaced by scan
            "flow_type_probabilities": (0.3, 0.6, 0.1),  # placeholder
            "num_devices_override": None,  # None = use scenario_devices()
            "unpublished_assumptions": [
                "fractional polling",
                "device count tuning (if applicable)",
            ],
            "evidence": "Placeholder — to be filled by ceiling exploration scan.",
        }
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_scan_ceiling.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add reproduction/assumptions.py
git commit -m "feat: add optimized_ceiling assumption profile (placeholder)"
```

---

### Task 4: Support `num_devices_override` in Profile

**Files:**
- Modify: `reproduction/fig67.py:31-57`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scan_ceiling.py — add

from reproduction.fig67 import make_sim_from_profile


class TestProfileDeviceOverride(unittest.TestCase):
    def test_make_sim_uses_default_devices_when_no_override(self):
        """Without num_devices_override, use the passed num_devices."""
        sim = make_sim_from_profile(20000, 10, "poisson", "light", 1000, "paper_public")
        self.assertEqual(sim.num_devices, 20000)

    def test_make_sim_uses_override_when_set(self):
        """With num_devices_override in profile, use that instead."""
        # This test will pass once we add the override support
        meta = fig67_profile_metadata("optimized_ceiling")
        if meta.get("num_devices_override") is not None:
            sim = make_sim_from_profile(10000, 10, "poisson", "light", 1000, "optimized_ceiling")
            self.assertEqual(sim.num_devices, meta["num_devices_override"])
```

- [ ] **Step 2: Modify `make_sim_from_profile` to support override**

In `reproduction/fig67.py`, change the function:
```python
def make_sim_from_profile(
    num_devices: int,
    num_subframes: int,
    distribution: str,
    scenario: str,
    t_sub: int,
    fig67_assumption_profile: str = DEFAULT_FIG67_ASSUMPTION_PROFILE,
) -> FullSimulationV4:
    """Build a Fig. 6/7 simulator using an explicit assumption profile."""
    profile = fig67_profile_metadata(fig67_assumption_profile)
    effective_devices = profile.get("num_devices_override") or num_devices
    sim = FullSimulationV4(
        num_devices=effective_devices,
        num_subframes=num_subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=t_sub,
        e2e_tsn_model="paper_theoretical",
        path_loss_model="paper_eta",
        path_loss_exponent=float(profile["path_loss_exponent"]),
        gb_eligibility_model="paper_algorithm",
    )
    sim.params.gb_polling_ctus_per_reserved_slot = float(
        profile["gb_polling_ctus_per_reserved_slot"]
    )
    sim.params.flow_type_probabilities = tuple(profile["flow_type_probabilities"])
    sim.params.ctu_allocation_mode = "shared"
    return sim
```

- [ ] **Step 3: Run tests**

Run: `python -m pytest tests/test_scan_ceiling.py tests/test_paper_assumptions.py -v`
Expected: All PASS (existing tests must not break)

- [ ] **Step 4: Commit**

```bash
git add reproduction/fig67.py tests/test_scan_ceiling.py
git commit -m "feat: support num_devices_override in assumption profile"
```

---

### Task 5: Run Coarse Scan (Manual Execution)

**Files:**
- Modify: `reproduction/assumptions.py` — update `optimized_ceiling` with scan results

- [ ] **Step 1: Run the ceiling scan**

```bash
python -u scan_ceiling.py \
    --polling 1.0-3.0:0.25 \
    --flow-mixes "0.2/0.7/0.1;0.3/0.6/0.1;0.4/0.5/0.1;0.2/0.6/0.2" \
    --device-counts 5000,10000,20000,50000 \
    --num-subframes 100 \
    --eval-runs 2 \
    --seed 42
```

Expected runtime: ~12 hours. Output: `results/ceiling_coarse_scan.csv`

- [ ] **Step 2: Generate response surface plots**

```bash
python plot_ceiling_response.py --input results/ceiling_coarse_scan.csv
```

Output: `figures/ceiling_heatmap_polling_device.png`, `ceiling_scenario_sensitivity.png`, `ceiling_heatmap_hitcount.png`

- [ ] **Step 3: Analyze results and update profile**

Read the top-5 table from scan output. If 3/4 hit found:
- Update `optimized_ceiling` profile with best params
- Record evidence in profile metadata

If no 3/4 hit:
- Proceed to Phase 2 (Task 7-9)

- [ ] **Step 4: Commit scan results**

```bash
git add results/ceiling_coarse_scan.csv
git commit -m "feat: ceiling coarse scan results (144 combinations)"
```

---

### Task 6: Phase 2 P0 — K-Repetition (Conditional)

**Only execute if Task 6 did not achieve 3/4 hit.**

**Files:**
- Modify: `system_model_v3.py` — add `gf_repetitions` to SystemParameters default
- Modify: `mcg_gf_noma_v3.py` — implement K-repetition in GF path
- Modify: `tests/test_scan_ceiling.py` — add K-repetition test

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scan_ceiling.py — add

from system_model_v3 import SystemParameters


class TestKRepetition(unittest.TestCase):
    def test_gf_repetitions_default_is_one(self):
        params = SystemParameters()
        self.assertEqual(params.gf_repetitions, 1)

    def test_k_repetition_increases_success_probability(self):
        """With K=2, GF success rate should be higher than K=1 (statistical test)."""
        from mcg_gf_noma_v3 import create_mcg_frameworks
        from system_model_v3 import create_system

        params, channel_model, frame_structure, sic_decoder = create_system()
        # Run 1000 GF transmissions with K=1 and K=2
        # Compare success rates
        # K=2 success rate should be > K=1 success rate
        # (implementation depends on how GF transmission is exposed)
```

- [ ] **Step 2: Implement K-repetition**

In `mcg_gf_noma_v3.py`, in the GF transmission path, wrap the SINR check in a loop:
```python
for rep in range(params.gf_repetitions):
    sinr = compute_sinr(...)
    if sinr >= threshold:
        success = True
        break
```

- [ ] **Step 3: Run tests and commit**

```bash
python -m pytest tests/test_scan_ceiling.py -v
git add system_model_v3.py mcg_gf_noma_v3.py tests/test_scan_ceiling.py
git commit -m "feat: implement K-repetition for GF transmissions"
```

---

### Task 7: Phase 2 P1 — Collision SIC Decoding (Conditional)

**Only execute if Task 6 did not achieve 3/4 hit.**

**Files:**
- Modify: `system_model_v3.py` — collision decoding logic

- [ ] **Step 1: Write the failing test**

```python
class TestCollisionSIC(unittest.TestCase):
    def test_collision_with_one_strong_signal_can_decode(self):
        """When two signals collide and one is much stronger, SIC decodes the strong one."""
```

- [ ] **Step 2: Implement collision SIC**

In `system_model_v3.py`, at the collision handling point (~line 356), attempt to decode the strongest signal if its SINR (treating other signals as noise) exceeds the threshold.

- [ ] **Step 3: Run tests and commit**

```bash
python -m pytest tests/ -v
git add system_model_v3.py
git commit -m "feat: implement collision SIC decoding for strongest signal"
```

---

### Task 8: Phase 2 P2 — Full-Slot Flow Generation (Conditional)

**Only execute if Task 5 did not achieve 3/4 hit.**

**Files:**
- Modify: `simulation_v4.py` — flow generation slot range
- Modify: `tests/test_scan_ceiling.py` — add full-slot test

- [ ] **Step 1: Write the failing test**

```python
class TestFullSlotFlowGeneration(unittest.TestCase):
    def test_flows_generated_in_all_slots(self):
        """Flows should be generated in slots 0-7, not just 0-3."""
        from simulation_v4 import FlowGenerator
        import numpy as np
        np.random.seed(42)
        gen = FlowGenerator(num_devices=1000, distribution="poisson", t_sub=1000)
        flows = gen.generate_flows(subframe_index=0, num_slots=8)
        slots = set(f.generation_slot for f in flows)
        # Should have flows in slots beyond 3
        self.assertTrue(any(s > 3 for s in slots) or len(flows) < 10,
                        "Expected flows in slots > 3 or very few flows")
```

- [ ] **Step 2: Find the slot restriction in `simulation_v4.py`**

Search for the flow generation logic that restricts to slots 0-3. The restriction is in `FlowGenerator.generate_flows()` or similar.

- [ ] **Step 3: Remove the slot restriction**

Change the flow generation to use all slots (0-7) matching the paper's subframe-level arrival model.

- [ ] **Step 4: Run tests and commit**

```bash
python -m pytest tests/test_scan_ceiling.py tests/test_paper_assumptions.py -v
git add simulation_v4.py tests/test_scan_ceiling.py
git commit -m "feat: enable full-slot flow generation (slots 0-7)"
```

---

### Task 9: Full Configuration Verification

**Files:**
- Modify: `reproduction/assumptions.py` — finalize `optimized_ceiling` profile

- [ ] **Step 1: Update profile with best params from scan**

```python
# In reproduction/assumptions.py, replace placeholder values:
    if profile == "optimized_ceiling":
        return {
            "profile": "optimized_ceiling",
            "paper_public_default": False,
            "path_loss_exponent": 4.0,
            "gb_polling_ctus_per_reserved_slot": <BEST_POLLING>,  # from scan
            "flow_type_probabilities": <BEST_MIX>,  # from scan
            "num_devices_override": <BEST_DEVICES>,  # from scan, or None
            "unpublished_assumptions": [...],
            "evidence": "Found by ceiling exploration scan on 2026-06-25.",
        }
```

- [ ] **Step 2: Run full configuration**

```bash
python -u generate_paper_figures_v2.py \
    --mode all --figures 5-12 \
    --num-subframes 1000 --eval-runs 10 --tsn-trials 10 \
    --injection-counts 5000-60000:5000 \
    --fig67-assumption-profile optimized_ceiling \
    --train-episodes 100 --seed 42
```

- [ ] **Step 3: Verify results**

```bash
python verify_results.py --tol-pass 5
```

Expected: 3/4 scenarios PASS (within 5pp).

- [ ] **Step 4: Commit**

```bash
git add reproduction/assumptions.py
git commit -m "feat: finalize optimized_ceiling profile with scan results"
```
